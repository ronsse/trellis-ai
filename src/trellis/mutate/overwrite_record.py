"""The audit record of an ``evidence.ingest`` that replaced an existing document.

A write at an existing document id replaces the row, content and metadata
alike. That stays allowed: nightly capture, corpus re-sync and ``save_memory``
repair re-put ids they wrote before, and who wrote a row cannot be read from
metadata any caller may set (#1319). What changes is that a replacement which
changes something is visible, as a
:attr:`~trellis.stores.base.event_log.EventType.DOCUMENT_OVERWRITTEN` event the
handler emits beside the executor's ``MUTATION_EXECUTED``.

The record names what changed and never what it changed to: SHA-256 digests
of the old and new content, and the sorted *names* of the metadata keys added,
removed and changed. A re-put that changes nothing yields no record, so an
idempotent re-ingest stays as quiet as it was.

**Volatile values.** The write-time classifier stamps two freshness times into
``content_tags`` (``classified_at``, ``importance_scored_at``) on every write
whose bag arrives without tags, so a byte-identical re-put would otherwise
read as a changed ``content_tags``. Those two stamps, and only those, are
ignored when comparing. Every other value counts, the classifier's verdicts
included: a re-put that changes a tag (``signal_quality`` decides whether a
document is served) is a change worth recording. Values are compared as the
JSON the store keeps, so a value that round-trips to the same JSON is equal.

**Redaction tombstones.** A write over a tombstone is guarded elsewhere
(:func:`~trellis.core.document_write.put_document`); this module only says
so: the record carries ``replaced_redaction_tombstone`` so a deliberate
re-ingest of a redacted id is not read as an ordinary content edit.

:func:`resolve_overwrite_record` is advisory and wrapped whole, on the model of
:func:`~trellis.core.version.resolve_stamp_staleness`: the write has landed
when it runs, so no exception of any class may escape it. A failure to diff a
replaced row still yields a record, marked ``diff_state="unresolved"``, rather
than hiding the overwrite.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

import structlog

from trellis.core.document_write import is_redaction_tombstone

logger = structlog.get_logger(__name__)

#: The ``content_tags`` fields the write-time classifier re-stamps with the
#: current time on every classified write. Ignored when comparing metadata.
VOLATILE_CONTENT_TAG_FIELDS = frozenset({"classified_at", "importance_scored_at"})

#: ``diff_state`` of a record whose content and metadata were compared.
DIFF_RESOLVED = "resolved"
#: ``diff_state`` of a record for a replaced row that could not be compared.
DIFF_UNRESOLVED = "unresolved"


def content_digest(content: str) -> str:
    """The SHA-256 hex digest of ``content`` as UTF-8."""
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _comparable(key: str, value: Any) -> str:
    """``value`` as canonical JSON, with the volatile tag stamps removed."""
    if key == "content_tags" and isinstance(value, Mapping):
        value = {k: v for k, v in value.items() if k not in VOLATILE_CONTENT_TAG_FIELDS}
    return json.dumps(value, sort_keys=True, default=str)


def _overwrite_record(
    prior: Mapping[str, Any],
    content: str,
    metadata: Mapping[str, Any],
) -> dict[str, Any] | None:
    """The record itself; :func:`resolve_overwrite_record` guards it."""
    old_content = prior.get("content")
    old_text = old_content if isinstance(old_content, str) else ""
    held = prior.get("metadata")
    old_meta: Mapping[str, Any] = held if isinstance(held, Mapping) else {}
    old_digest = content_digest(old_text)
    new_digest = content_digest(content)
    added = sorted(str(k) for k in metadata.keys() - old_meta.keys())
    removed = sorted(str(k) for k in old_meta.keys() - metadata.keys())
    changed = sorted(
        str(k)
        for k in metadata.keys() & old_meta.keys()
        if _comparable(k, metadata[k]) != _comparable(k, old_meta[k])
    )
    content_changed = old_digest != new_digest
    if not content_changed and not added and not removed and not changed:
        return None
    return {
        "diff_state": DIFF_RESOLVED,
        "replaced_redaction_tombstone": is_redaction_tombstone(dict(prior)),
        "content_changed": content_changed,
        "old_content_sha256": old_digest,
        "new_content_sha256": new_digest,
        "metadata_keys_added": added,
        "metadata_keys_removed": removed,
        "metadata_keys_changed": changed,
    }


def resolve_overwrite_record(
    prior: Mapping[str, Any] | None,
    content: str,
    metadata: Mapping[str, Any] | None,
    *,
    doc_id: str = "",
) -> dict[str, Any] | None:
    """What a write at ``doc_id`` replaced, or ``None`` when it replaced nothing.

    ``prior`` is the row the write replaced (``None`` for a new document) and
    ``content`` / ``metadata`` are what was written. ``None`` also when the
    write changed neither content nor any metadata value (see the module
    docstring for the volatile stamps). Never raises: a replaced row that
    cannot be compared yields ``{"diff_state": "unresolved"}``.
    """
    if prior is None:
        return None
    try:
        return _overwrite_record(prior, content, metadata or {})
    except Exception as exc:  # advisory; the write has landed, never fail it
        logger.warning(
            "overwrite_record_unresolved",
            doc_id=doc_id,
            error_type=type(exc).__name__,
        )
        return {"diff_state": DIFF_UNRESOLVED}


__all__ = [
    "DIFF_RESOLVED",
    "DIFF_UNRESOLVED",
    "VOLATILE_CONTENT_TAG_FIELDS",
    "content_digest",
    "resolve_overwrite_record",
]
