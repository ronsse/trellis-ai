"""The ``content_tags.lift_noise`` handler (#1456)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.document_write import put_document
from trellis.core.vector_metadata import resolve_vector_store
from trellis.errors import ValidationError
from trellis.mutate.commands import Command
from trellis.mutate.sensitivity_floor import visible_document
from trellis.retrieve.noise import NOISE_SIGNAL_QUALITY, SIGNAL_QUALITY_FACET
from trellis.stores.base.event_log import EventType
from trellis.stores.null.event_log import NullEventLog
from trellis.stores.registry import StoreRegistry

if TYPE_CHECKING:
    from trellis.schemas.classification import Sensitivity

logger = structlog.get_logger(__name__)

#: The value a lift writes. Not the classifier's verdict: the classifier
#: never writes ``noise``, and ``standard`` is what a row it tagged reads
#: unless a structural cue says otherwise, which ``classify backfill`` may
#: still conclude once the stamps below age.
LIFTED_SIGNAL_QUALITY = "standard"

#: The longest ``reason`` the audit event carries.
MAX_LIFT_REASON_CHARS = 2000


def _validate_lift_args(command: Command) -> tuple[str, str]:
    """``doc_id`` and ``reason``, validated for ``content_tags.lift_noise``."""
    doc_id = str(command.args["doc_id"] or "").strip()
    if not doc_id:
        msg = "content_tags.lift_noise requires a non-empty doc_id"
        raise ValidationError(msg, code="lift_noise_id_required")
    reason = str(command.args["reason"] or "").strip()
    if not reason:
        msg = "content_tags.lift_noise requires a non-empty reason for the audit trail"
        raise ValidationError(msg, code="lift_noise_reason_required")
    if len(reason) > MAX_LIFT_REASON_CHARS:
        msg = f"content_tags.lift_noise reason exceeds {MAX_LIFT_REASON_CHARS} chars"
        raise ValidationError(msg, code="lift_noise_reason_too_long")
    return doc_id, reason


def _is_noise(row: dict[str, Any] | None) -> bool:
    tags = ((row or {}).get("metadata") or {}).get("content_tags")
    return isinstance(tags, dict) and (
        tags.get(SIGNAL_QUALITY_FACET) == NOISE_SIGNAL_QUALITY
    )


def _lifted_metadata(row: dict[str, Any], stamp: str) -> dict[str, Any]:
    """The row's whole metadata bag with its demotion lifted.

    The same three keys ``apply_noise_tags`` writes, in the other direction:
    the value, and both freshness stamps, since the change re-ages the tag set
    and the importance it feeds.
    """
    metadata: dict[str, Any] = dict(row.get("metadata") or {})
    metadata["content_tags"] = {
        **metadata["content_tags"],
        SIGNAL_QUALITY_FACET: LIFTED_SIGNAL_QUALITY,
        "classified_at": stamp,
        "importance_scored_at": stamp,
    }
    return metadata


class ContentTagsLiftNoiseHandler:
    """Lift one document's noise demotion, by an operator's decision.

    Wires :data:`Operation.CONTENT_TAGS_LIFT_NOISE` (``trellis curate
    lift-noise``). ``apply_noise_tags`` writes ``content_tags.signal_quality =
    "noise"`` and a corpus re-sync keeps it whatever the note says (#1456), so
    this is the one governed way back: ``signal_quality`` becomes
    :data:`LIFTED_SIGNAL_QUALITY` and both freshness stamps are this write's
    time. Every other key and facet is the row's own.

    A metadata-only write through ``put_document(..., preserve_updated_at=
    True)``, which mirrors ``content_tags`` onto the document's own vector row,
    so the semantic axis stops carrying the demotion too. Naming a parent also
    lifts each of its chunk rows that reads ``noise``: a re-sync rebuilds only
    a chunk whose bytes changed, so a chunk left demoted would stay withheld
    while its parent serves. A chunk id lifts that chunk alone.

    Refused, with nothing written: a document missing or above ``clearance``
    (``lift_noise_not_found``, indistinguishable), one whose stored value is
    not ``noise`` (``lift_noise_not_noise``), and a ``null`` event log, since
    the ``CONTENT_TAGS_NOISE_LIFTED`` event is the only record of who lifted it
    and why.
    """

    def __init__(
        self, registry: StoreRegistry, *, clearance: Sensitivity = "restricted"
    ) -> None:
        self._registry = registry
        self._clearance: Sensitivity = clearance

    def handle(self, command: Command) -> tuple[str | None, str]:
        doc_id, reason = _validate_lift_args(command)
        event_log = self._registry.operational.event_log
        if isinstance(event_log, NullEventLog):
            msg = (
                "content_tags.lift_noise requires a persisting event log: the "
                "CONTENT_TAGS_NOISE_LIFTED event is the only record of the lift, "
                "and this deployment's event_log backend is 'null'"
            )
            raise ValidationError(msg, code="lift_noise_requires_event_log")

        store = self._registry.knowledge.document_store
        row = visible_document(store, doc_id, clearance=self._clearance)
        if row is None:
            msg = f"content_tags.lift_noise: no document {doc_id}"
            raise ValidationError(msg, code="lift_noise_not_found")
        if not _is_noise(row):
            msg = (
                f"content_tags.lift_noise: {doc_id} is not demoted "
                "(its content_tags.signal_quality is not 'noise'); nothing was written"
            )
            raise ValidationError(msg, code="lift_noise_not_noise")

        vector_store = resolve_vector_store(self._registry)
        stamp = datetime.now(UTC).isoformat()
        mirror = put_document(
            store,
            vector_store,
            doc_id,
            str(row.get("content") or ""),
            _lifted_metadata(row, stamp),
            preserve_updated_at=True,
        ).mirror
        lifted_chunks, failed = self._lift_chunks(doc_id, row, vector_store, stamp)
        if mirror == "failed":
            failed.insert(0, doc_id)

        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "reason": reason,
            "command_id": command.command_id,
            "requested_by": command.requested_by,
            "previous_signal_quality": NOISE_SIGNAL_QUALITY,
            "signal_quality": LIFTED_SIGNAL_QUALITY,
            "lifted_chunk_ids": lifted_chunks,
            "vector_mirror": mirror,
            "vector_mirror_failed_ids": failed,
        }
        message = f"Noise lifted: {doc_id} signal_quality noise -> " + (
            LIFTED_SIGNAL_QUALITY
        )
        if lifted_chunks:
            message += f" (and {len(lifted_chunks)} chunk row(s))"
        if failed:
            warning = (
                "content_tags.lift_noise: the vector row of "
                f"{', '.join(failed)} could not be updated, so the semantic axis "
                "may still carry the demotion"
            )
            message += f" (WARNING: {warning})"
            command.metadata.setdefault("handler_warnings", []).append(warning)
        try:
            event_log.emit(
                EventType.CONTENT_TAGS_NOISE_LIFTED,
                source="mutation_executor",
                entity_id=command.command_id,
                entity_type="content_tags_lift",
                payload=payload,
            )
        except Exception:
            logger.warning(
                "lift_noise_audit_emit_failed",
                command_id=command.command_id,
                lift_payload=payload,
                exc_info=True,
            )
            message += " (WARNING: CONTENT_TAGS_NOISE_LIFTED audit emit failed)"
        return doc_id, message

    def _lift_chunks(
        self,
        doc_id: str,
        row: dict[str, Any],
        vector_store: Any,
        stamp: str,
    ) -> tuple[list[str], list[str]]:
        """Lift the parent's chunk rows that read ``noise``.

        Returns the ids lifted and those whose vector row could not be updated.
        """
        # Deferred: ``trellis.ingest_corpus`` pulls the sync stack.
        from trellis.ingest_corpus.models import (  # noqa: PLC0415
            chunk_doc_id,
            is_chunk_doc_id,
        )

        lifted: list[str] = []
        failed: list[str] = []
        if is_chunk_doc_id(doc_id):
            return lifted, failed
        count = (row.get("metadata") or {}).get("chunk_count")
        if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
            return lifted, failed
        store = self._registry.knowledge.document_store
        for index in range(count):
            chunk_id = chunk_doc_id(doc_id, index)
            chunk = visible_document(store, chunk_id, clearance=self._clearance)
            if chunk is None or not _is_noise(chunk):
                continue
            result = put_document(
                store,
                vector_store,
                chunk_id,
                str(chunk.get("content") or ""),
                _lifted_metadata(chunk, stamp),
                preserve_updated_at=True,
            )
            lifted.append(chunk_id)
            if result.mirror == "failed":
                failed.append(chunk_id)
        return lifted, failed
