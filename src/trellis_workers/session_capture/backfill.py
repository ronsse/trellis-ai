"""Backfill the project record onto captures written before it existed.

The capture sweep records, on each new capture, which project its session ran
in (``metadata["domain_resolution"]``, :mod:`.project`). A capture written
before that record existed carries none, and the sweep never revisits an
unchanged memory, so nothing fills it in. Its transcript is usually still on
disk, so :func:`backfill_project_records` computes the record after the fact
with the sweep's own function (:func:`.capture._session_domain_record`) and
writes it. Dry run unless ``apply`` is set.

**The join.** A capture stores the ``session_id`` of the session it was
distilled from, and the sweep derives that id from the transcript's file stem
(:func:`~.transcripts.parse_session`), sub-agent transcripts nested under
their parent session included. So a capture is joined to every transcript
under the root (:func:`~.transcripts.discover_sessions`) whose stem equals its
stored ``session_id``, and to nothing else: never its text, title or tags.
None found: :data:`TRANSCRIPT_MISSING`, and no record is written. More than
one: the record is written only when every one of them yields the same record;
otherwise :data:`AMBIGUOUS` and nothing is written.

**The write** is metadata-only: :func:`~trellis.core.document_write.put_document`
with the row's own content and ``preserve_updated_at=True``, so the id, the
content, its hash and ``updated_at`` stay as they were and one key is added.
The record goes where the sweep puts it: on the parent row only (chunk rows
never carry handler metadata). The record carries ``"backfilled": True``. A
new unchunked capture's vector row is embedded from a bag that holds the
record, so a backfilled unchunked capture's vector row gains it too, by key,
through :func:`~trellis.core.vector_metadata.sync_vector_metadata_outcome`
(the embedding is untouched). A chunked capture's parent has no vector row and
its chunk rows never carry the record, so nothing is mirrored for it.

**Concurrency.** Each row is read again immediately before it is written and
its state checked again, so a record the sweep wrote in the meantime is kept
(:data:`ALREADY_RECORDED`). The write itself is a read-then-write over the
whole metadata bag, not a compare-and-swap: a writer that lands between that
second read and the write (a supersession stamp from a sweep running at that
moment) is overwritten by the bag read before it. Run ``--apply`` while no
sweep runs.

Nothing served changes: the record is stripped at the serving boundary
(:mod:`trellis.retrieve.servable`) and domain scoping reads ``domain`` alone.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.document_write import is_redaction_tombstone, put_document
from trellis.core.vector_metadata import (
    resolve_vector_store,
    sync_vector_metadata_outcome,
)
from trellis.ingest_corpus.models import is_chunk_doc_id
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis_workers.session_capture.capture import (
    _session_domain_record,
    capture_id_prefix,
)
from trellis_workers.session_capture.project import RULE_VERSION
from trellis_workers.session_capture.transcripts import discover_sessions

if TYPE_CHECKING:
    from pathlib import Path

    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

#: The key that tells a record computed later from one computed at capture.
BACKFILLED_KEY = "backfilled"

#: Outcomes. Each capture parent row scanned lands in exactly one.
WOULD_WRITE = "would_write"
WRITTEN = "written"
ALREADY_RECORDED = "already_recorded"
STALE_VERSION = "stale_version"
TRANSCRIPT_MISSING = "transcript_missing"
AMBIGUOUS = "ambiguous"
REDACTED = "redacted"
VANISHED = "vanished"
ERROR = "error"

OUTCOMES = (
    WOULD_WRITE,
    WRITTEN,
    ALREADY_RECORDED,
    STALE_VERSION,
    TRANSCRIPT_MISSING,
    AMBIGUOUS,
    REDACTED,
    VANISHED,
    ERROR,
)

#: Vector outcome for a chunked capture, whose record is never mirrored.
VECTOR_CHUNKED = "chunked"

#: Bucket for a record that resolves to no project name.
NO_PROJECT_KEY = "(none)"

_PAGE = 500


@dataclass
class BackfillReport:
    """What one backfill did, or would do. Counts only: no paths, no text."""

    dry_run: bool
    stale_versions: bool
    limit: int | None
    captures_scanned: int = 0
    outcomes: dict[str, int] = field(default_factory=lambda: dict.fromkeys(OUTCOMES, 0))
    #: Of the would-write / written rows, how many replaced a stale record.
    stale_replaced: int = 0
    by_how: dict[str, int] = field(default_factory=dict)
    by_project_from: dict[str, int] = field(default_factory=dict)
    by_resolved: dict[str, int] = field(default_factory=dict)
    vector_rows: dict[str, int] = field(default_factory=dict)
    limit_reached: bool = False

    def count(self, outcome: str) -> None:
        self.outcomes[outcome] += 1

    def tally(self, record: Mapping[str, Any]) -> None:
        """Count a record that was (or would be) written."""
        _bump(self.by_how, str(record.get("how")))
        project_from = record.get("project_from")
        if isinstance(project_from, str):
            _bump(self.by_project_from, project_from)
        resolved = record.get("resolved")
        _bump(
            self.by_resolved,
            resolved if isinstance(resolved, str) and resolved else NO_PROJECT_KEY,
        )

    @property
    def errored(self) -> int:
        return self.outcomes[ERROR]

    def to_payload(self) -> dict[str, Any]:
        return {
            "dry_run": self.dry_run,
            "stale_versions": self.stale_versions,
            "limit": self.limit,
            "limit_reached": self.limit_reached,
            "rule_version": RULE_VERSION,
            "captures_scanned": self.captures_scanned,
            "outcomes": dict(self.outcomes),
            "stale_replaced": self.stale_replaced,
            "by_how": _sorted_counts(self.by_how),
            "by_project_from": _sorted_counts(self.by_project_from),
            "by_resolved": _sorted_counts(self.by_resolved),
            "vector_rows": _sorted_counts(self.vector_rows),
        }


def _bump(counts: dict[str, int], key: str) -> None:
    counts[key] = counts.get(key, 0) + 1


def _sorted_counts(counts: Mapping[str, int]) -> dict[str, int]:
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _record_state(metadata: Mapping[str, Any]) -> str | None:
    """``None`` with no usable record, else ``"current"`` or ``"stale"``.

    Usable means what ``trellis analyze domains`` counts: a mapping with a
    non-empty ``how``. Stale is a ``v`` below :data:`RULE_VERSION`, or none.
    """
    record = metadata.get(DOMAIN_RESOLUTION_KEY)
    if not isinstance(record, Mapping):
        return None
    how = record.get("how")
    if not isinstance(how, str) or not how:
        return None
    version = record.get("v")
    if isinstance(version, int) and not isinstance(version, bool):
        return "current" if version >= RULE_VERSION else "stale"
    return "stale"


def _metadata(doc: Mapping[str, Any]) -> dict[str, Any]:
    metadata = doc.get("metadata")
    return dict(metadata) if isinstance(metadata, Mapping) else {}


def _transcript_index(root: Path) -> dict[str, list[Path]]:
    """Every transcript under ``root`` by file stem, the sweep's session id."""
    index: dict[str, list[Path]] = defaultdict(list)
    for path in discover_sessions(root):
        index[path.stem].append(path)
    return index


def _capture_ids(registry: StoreRegistry, prefix: str) -> list[str]:
    """Every capture parent row's id, read before any write."""
    doc_store = registry.knowledge.document_store
    ids: list[str] = []
    offset = 0
    while True:
        batch = doc_store.list_documents(
            limit=_PAGE, offset=offset, include_chunks=False
        )
        for doc in batch:
            doc_id = str(doc.get("doc_id") or "")
            if doc_id.startswith(prefix) and not is_chunk_doc_id(doc_id):
                ids.append(doc_id)
        if len(batch) < _PAGE:
            return ids
        offset += _PAGE


def _skip_outcome(
    doc: Mapping[str, Any] | None, *, stale_versions: bool
) -> tuple[str | None, bool]:
    """``(outcome, stale)``: the outcome that leaves this row alone, if any."""
    if doc is None:
        return VANISHED, False
    if is_redaction_tombstone(dict(doc)):
        return REDACTED, False
    state = _record_state(_metadata(doc))
    if state == "current":
        return ALREADY_RECORDED, False
    if state == "stale" and not stale_versions:
        return STALE_VERSION, False
    return None, state == "stale"


def _computed_record(
    registry: StoreRegistry, paths: list[Path], root: Path
) -> tuple[str | None, dict[str, Any] | None]:
    """``(outcome, record)`` from the transcripts that share a session id."""
    if not paths:
        return TRANSCRIPT_MISSING, None
    records = [_session_domain_record(registry, path, root) for path in paths]
    if any(record is None for record in records):
        return ERROR, None
    distinct = {json.dumps(record, sort_keys=True) for record in records}
    if len(distinct) > 1:
        return AMBIGUOUS, None
    record = records[0]
    assert record is not None  # checked above
    return None, {**record, BACKFILLED_KEY: True}


def backfill_project_records(
    registry: StoreRegistry,
    *,
    transcripts_root: Path,
    source_system: str,
    apply: bool = False,
    stale_versions: bool = False,
    limit: int | None = None,
) -> BackfillReport:
    """Write the project record onto captures that lack one (dry run by default).

    ``stale_versions`` also rewrites a record whose rule version ``v`` is below
    :data:`~.project.RULE_VERSION` or missing. ``limit`` caps how many records
    are written (or, in a dry run, would be); the scan stops there.
    """
    if limit is not None and limit < 1:
        msg = f"limit must be at least 1, got {limit}"
        raise ValueError(msg)
    report = BackfillReport(
        dry_run=not apply, stale_versions=stale_versions, limit=limit
    )
    doc_store = registry.knowledge.document_store
    vector_store = resolve_vector_store(registry) if apply else None
    index = _transcript_index(transcripts_root)
    writes = 0
    for doc_id in _capture_ids(registry, capture_id_prefix(source_system)):
        if limit is not None and writes >= limit:
            report.limit_reached = True
            break
        report.captures_scanned += 1
        try:
            outcome = _backfill_one(
                registry,
                doc_id,
                index=index,
                root=transcripts_root,
                report=report,
                apply=apply,
                stale_versions=stale_versions,
                vector_store=vector_store,
                doc_store=doc_store,
            )
        except Exception:  # one row's fault must not end the backfill
            logger.warning("capture_record_backfill_failed", exc_info=True)
            outcome = ERROR
        report.count(outcome)
        if outcome in {WOULD_WRITE, WRITTEN}:
            writes += 1
    logger.info("capture_record_backfill_complete", **report.to_payload())
    return report


def _backfill_one(
    registry: StoreRegistry,
    doc_id: str,
    *,
    index: Mapping[str, list[Path]],
    root: Path,
    report: BackfillReport,
    apply: bool,
    stale_versions: bool,
    vector_store: Any,
    doc_store: Any,
) -> str:
    """Backfill one capture parent row; return its outcome."""
    doc = doc_store.get(doc_id)
    skip, stale = _skip_outcome(doc, stale_versions=stale_versions)
    if skip is not None:
        return skip
    assert doc is not None  # _skip_outcome returns VANISHED for None
    session_id = _metadata(doc).get("session_id")
    if not isinstance(session_id, str) or not session_id:
        return TRANSCRIPT_MISSING
    failed, record = _computed_record(registry, list(index.get(session_id, ())), root)
    if failed is not None:
        return failed
    assert record is not None  # no outcome means a record
    if apply:
        # Read again right before the write: a record the sweep wrote while
        # this one read the transcripts is kept, and the bag written is the
        # row's current one with one key added.
        fresh = doc_store.get(doc_id)
        skip, stale = _skip_outcome(fresh, stale_versions=stale_versions)
        if skip is not None:
            return skip
        assert fresh is not None
        metadata = {**_metadata(fresh), DOMAIN_RESOLUTION_KEY: record}
        put_document(
            doc_store,
            vector_store,
            doc_id,
            fresh["content"],
            metadata,
            preserve_updated_at=True,
        )
        if "chunk_count" in metadata:
            vector = VECTOR_CHUNKED
        else:
            vector = sync_vector_metadata_outcome(
                vector_store, doc_id, metadata, keys=(DOMAIN_RESOLUTION_KEY,)
            )
        _bump(report.vector_rows, vector)
    report.tally(record)
    if stale:
        report.stale_replaced += 1
    return WRITTEN if apply else WOULD_WRITE


__all__ = [
    "ALREADY_RECORDED",
    "AMBIGUOUS",
    "BACKFILLED_KEY",
    "ERROR",
    "OUTCOMES",
    "REDACTED",
    "STALE_VERSION",
    "TRANSCRIPT_MISSING",
    "VANISHED",
    "VECTOR_CHUNKED",
    "WOULD_WRITE",
    "WRITTEN",
    "BackfillReport",
    "backfill_project_records",
]
