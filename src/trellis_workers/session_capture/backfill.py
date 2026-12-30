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

**Only rows the sweep shaped are trusted (#1448).** The join reads two things a
caller could once write, the id prefix and ``metadata["session_id"]``, so a row
planted under ``capture:<source>:`` naming another session's id would have had
that session's project stamped onto it. No caller door may create or rewrite a
``capture:`` row any more
(:data:`~trellis.core.reserved_doc_ids.CAPTURE_DOC_ID_PREFIX`), and before
computing a record the backfill also requires the marks every sweep write
leaves, on the first read and on the re-read
(:func:`~trellis.core.reserved_doc_ids.is_sweep_shaped_capture`:
``source_system`` equal to the id's source, and ``source_path`` naming the
row's own ``session_id``). A row without them is :data:`NOT_A_CAPTURE` and
nothing is written. Those marks were caller-writable before the reservation,
so they are not proof of authorship: a row planted earlier by a caller who
copied the shape passes. ``trellis analyze domains`` counts the rows that fail
(``domain_resolution_audit``).

**Temp-directory sessions.** The sweep never captures a session launched in a
temp directory (:func:`~.transcripts.is_ephemeral_project`), so a capture whose
only matching transcripts sit under such a project directory predates that
rule; it is counted :data:`EPHEMERAL` and nothing is written. A session with
both a temp-directory transcript and another is :data:`AMBIGUOUS`: the capture
may have come from either, and the id cannot say which.

**A stale record is never made worse.** With ``stale_versions``, a capture-time
record (no ``"backfilled": True``) is kept when the newly computed record reads
``project_from: cwd_absent`` (:data:`STALE_KEPT`): the launch directory was gone
at backfill time, so that record is unverified (a removed worktree resolves to
its own directory name), and a record computed while the directory existed is
the better evidence.

**The write changes exactly one key, on both rows.** It goes through
:func:`~trellis.core.derived_metadata.apply_derived_metadata` with no vector
store, which re-reads the row, merges ``domain_resolution`` onto its current
metadata and writes it with ``put_document(..., preserve_updated_at=True)``:
the id, the content, its hash and ``updated_at`` stay as they were. The vector
row is then given that one key, by key, through
:func:`~trellis.core.vector_metadata.sync_vector_metadata_outcome` (the
embedding is untouched). ``put_document``'s own mirror is deliberately not
used: it copies every key in ``MIRRORED_METADATA_KEYS``, so a vector row that
had diverged from its document (an archive or noise tag that reached only the
document) would be repaired as a side effect and the semantic axis would start
serving differently. A divergent vector row keeps its divergence in every key
but ``domain_resolution``. The record goes where the sweep puts it: on the
parent row only (chunk rows never carry handler metadata). A chunked capture's
parent has no vector row and its chunk rows never carry the record, so nothing
is mirrored for it.

**Concurrency: there is no compare-and-swap.** The record's state is checked
on the first read and again on the re-read inside ``apply_derived_metadata``,
so a record the sweep wrote meanwhile is kept (:data:`ALREADY_RECORDED`). But
the re-read and the write are two statements with no transaction (about 4 ms
per row on SQLite): any write to the same row inside that gap is lost, on the
document row and, for the one key mirrored, on the vector row. That is not only
the capture sweep: the API and MCP processes read-then-put capture rows at any
time (supersession stamps, ``apply_noise_tags``, label writes, retention
archive, redaction, corrections). It is the same race class the repo already
accepts for its metadata writers. Run ``--apply`` in a quiet period and never
alongside a bulk writer (a capture sweep, ``analyze apply-noise-tags``, a
retention prune, ``admin resync-vector-metadata``, a classify refresh). A
redaction that lands before the write is refused by the tombstone guard and
reported :data:`REDACTED`, not :data:`ERROR`.

**Side effects every metadata writer shares.** A metadata-only put re-inserts
the row's keyword-index entry, so two documents with tied scores can swap order
in a raw store search. The capture scan pages by offset while other writers
run, so a concurrent run can count a row twice (as :data:`ALREADY_RECORDED` the
second time) or skip one; a second run picks up a skipped row.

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

from trellis.core.derived_metadata import apply_derived_metadata
from trellis.core.document_write import is_redaction_tombstone
from trellis.core.reserved_doc_ids import is_sweep_shaped_capture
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
from trellis_workers.session_capture.project import (
    PROJECT_FROM_CWD_ABSENT,
    RULE_VERSION,
)
from trellis_workers.session_capture.transcripts import (
    discover_sessions,
    is_ephemeral_project,
)

if TYPE_CHECKING:
    from pathlib import Path

    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

#: The key that tells a record computed later from one computed at capture.
BACKFILLED_KEY = "backfilled"

#: Outcomes, a closed set. Each capture parent row scanned lands in exactly one,
#: and only ``written`` changes a row (``would_write`` is its dry-run twin).
#: ``error`` alone sets a non-zero exit code; a row redacted or deleted before
#: the write is ``redacted`` / ``vanished``, not ``error``.
WOULD_WRITE = "would_write"
WRITTEN = "written"
ALREADY_RECORDED = "already_recorded"
STALE_VERSION = "stale_version"
STALE_KEPT = "stale_kept"
EPHEMERAL = "ephemeral"
TRANSCRIPT_MISSING = "transcript_missing"
AMBIGUOUS = "ambiguous"
REDACTED = "redacted"
VANISHED = "vanished"
NOT_A_CAPTURE = "not_a_capture"
ERROR = "error"

OUTCOMES = (
    WOULD_WRITE,
    WRITTEN,
    ALREADY_RECORDED,
    STALE_VERSION,
    STALE_KEPT,
    EPHEMERAL,
    TRANSCRIPT_MISSING,
    AMBIGUOUS,
    REDACTED,
    VANISHED,
    NOT_A_CAPTURE,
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


def _left_alone(
    metadata: Mapping[str, Any],
    *,
    stale_versions: bool,
    record: Mapping[str, Any] | None = None,
) -> str | None:
    """The outcome that leaves a row's record as it is, if any.

    ``record`` is the newly computed one, when known: a capture-time stale
    record is kept over a ``cwd_absent`` one (:data:`STALE_KEPT`).
    """
    state = _record_state(metadata)
    if state == "current":
        return ALREADY_RECORDED
    if state == "stale":
        if not stale_versions:
            return STALE_VERSION
        existing = metadata[DOMAIN_RESOLUTION_KEY]
        if (
            record is not None
            and record.get("project_from") == PROJECT_FROM_CWD_ABSENT
            and existing.get(BACKFILLED_KEY) is not True
        ):
            return STALE_KEPT
    return None


class _LeftAlone(Exception):  # noqa: N818 - a control-flow signal, not an error
    """Raised from inside the re-read: the row's record is to be kept."""

    def __init__(self, outcome: str) -> None:
        super().__init__(outcome)
        self.outcome = outcome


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


def _planned_record(  # noqa: PLR0911 - one return per outcome, in order
    registry: StoreRegistry,
    doc: Mapping[str, Any] | None,
    *,
    index: Mapping[str, list[Path]],
    root: Path,
    stale_versions: bool,
) -> tuple[str | None, dict[str, Any] | None]:
    """``(outcome, record)`` from the first read: an outcome leaves it alone."""
    if doc is None or is_redaction_tombstone(dict(doc)):
        return (VANISHED if doc is None else REDACTED), None
    metadata = _metadata(doc)
    # Before anything else is read off the row: its session_id is trusted only
    # on a row the sweep shaped.
    if not is_sweep_shaped_capture(doc.get("doc_id"), metadata):
        return NOT_A_CAPTURE, None
    skip = _left_alone(metadata, stale_versions=stale_versions)
    if skip is not None:
        return skip, None
    session_id = metadata.get("session_id")
    paths = list(index.get(session_id, ())) if isinstance(session_id, str) else []
    if not paths:
        return TRANSCRIPT_MISSING, None
    # The sweep never reads a temp-directory transcript, so none joins. A
    # session with both kinds is refused: the capture may predate that skip
    # and come from the temp-directory one, and the id cannot say which.
    durable = [path for path in paths if not is_ephemeral_project(path, root)]
    if len(durable) != len(paths):
        return (AMBIGUOUS if durable else EPHEMERAL), None
    failed, record = _computed_record(registry, durable, root)
    if failed is not None:
        return failed, None
    assert record is not None  # no outcome means a record
    skip = _left_alone(metadata, stale_versions=stale_versions, record=record)
    return skip, (None if skip is not None else record)


def _write_record(
    doc_store: Any,
    vector_store: Any,
    doc_id: str,
    record: dict[str, Any],
    *,
    stale_versions: bool,
    report: BackfillReport,
) -> tuple[str | None, bool]:
    """Write ``record`` onto the row and its vector row: ``(outcome, stale)``.

    ``outcome`` is ``None`` when written; ``stale`` says it replaced a stale
    record, as the re-read found it.
    """
    seen: dict[str, bool] = {}

    def updates(current: dict[str, Any]) -> dict[str, Any]:
        # The re-read: a row reshaped since the first read is not trusted.
        if not is_sweep_shaped_capture(doc_id, current):
            raise _LeftAlone(NOT_A_CAPTURE)
        # And a record written since the first read is kept.
        kept = _left_alone(current, stale_versions=stale_versions, record=record)
        if kept is not None:
            raise _LeftAlone(kept)
        seen["stale"] = _record_state(current) == "stale"
        return {DOMAIN_RESOLUTION_KEY: record}

    try:
        # No vector store: put_document's mirror would copy every mirrored
        # key and so repair a divergent vector row.
        write = apply_derived_metadata(doc_store, doc_id, updates, vector_store=None)
    except _LeftAlone as left:
        return left.outcome, False
    if write.vanished:
        return VANISHED, False
    if write.redacted:
        return REDACTED, False
    assert write.metadata is not None  # written
    if "chunk_count" in write.metadata:
        vector = VECTOR_CHUNKED
    else:
        vector = sync_vector_metadata_outcome(
            vector_store, doc_id, write.metadata, keys=(DOMAIN_RESOLUTION_KEY,)
        )
    _bump(report.vector_rows, vector)
    return None, seen["stale"]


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
    skip, record = _planned_record(
        registry, doc, index=index, root=root, stale_versions=stale_versions
    )
    if skip is not None:
        return skip
    assert doc is not None  # no outcome means a row
    assert record is not None  # and a record
    stale = _record_state(_metadata(doc)) == "stale"
    if apply:
        skip, stale = _write_record(
            doc_store,
            vector_store,
            doc_id,
            record,
            stale_versions=stale_versions,
            report=report,
        )
        if skip is not None:
            return skip
    report.tally(record)
    if stale:
        report.stale_replaced += 1
    return WRITTEN if apply else WOULD_WRITE


__all__ = [
    "ALREADY_RECORDED",
    "AMBIGUOUS",
    "BACKFILLED_KEY",
    "EPHEMERAL",
    "ERROR",
    "NOT_A_CAPTURE",
    "OUTCOMES",
    "REDACTED",
    "STALE_KEPT",
    "STALE_VERSION",
    "TRANSCRIPT_MISSING",
    "VANISHED",
    "VECTOR_CHUNKED",
    "WOULD_WRITE",
    "WRITTEN",
    "BackfillReport",
    "backfill_project_records",
]
