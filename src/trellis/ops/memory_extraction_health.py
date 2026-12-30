"""Memory-extraction availability — the health signal behind #987.

``TRELLIS_ENABLE_MEMORY_EXTRACTION=1`` asks ``save_memory`` to mine entity
and edge drafts out of what it stores, through an LLM client. When no
client can be built the MCP server serves the save and extracts nothing, and
the only record used to be an ``info`` log line that no shipped
configuration prints. A deployment with the flag on and extraction dead is
indistinguishable, from the outside, from one that never turned it on.

The signal is one event, :attr:`EventType.MEMORY_EXTRACTION_STATE`, emitted
on a **state change** and never per write (:func:`emit_memory_extraction_state`
is the writer; the state machine that decides *when* lives next to the
extractor cache in :mod:`trellis.mcp.wiring`). Two states are written:

* ``unavailable`` — the flag is on and no extractor could be built.
  ``reason`` is a closed slug (:data:`UNAVAILABLE_REASONS`).
* ``available`` — an extractor was built. Written on the first successful
  build in a process as well as on recovery, so a restart that fixes the
  problem leaves positive evidence and the warning can clear.

A deployment with the flag off writes nothing, and a healthy one writes a
single ``available`` row per process start.

:func:`summarize_memory_extraction` is the reader. It reports the state the
newest event in the window says, and since when. Three limits are deliberate:

* **Newest event wins across processes.** The stdio MCP children and the HTTP
  server each write their own transitions to one log, so the reader sees the
  interleaving and has no way to attribute a row to a process. A deployment
  split between a working and a broken process reads as whichever wrote last.
* **A restart with the flag off does not clear an old ``unavailable``.** Such a
  process writes nothing, so the row ages out of the window instead.
* **A window with no event is ``unobserved``, not healthy.** The writer
  refreshes a persistent ``unavailable`` (either reason) once a day
  (``trellis.mcp.wiring._MEMORY_EXTRACTOR_REFRESH_SECONDS``) so a broken
  process older than the window does not vanish from the report. There is no
  background timer: the refresh is written by a save that arrives after the
  retry interval, so a broken process that stops receiving saves stops
  refreshing and its last row ages out of the window.

``available`` says an extractor was built, not that its calls work. The
second half of the report reads the ``EXTRACTION_FAILED`` rows the extractor
writes per failed call with ``source_hint="save_memory"`` (#1424), so a
deployment whose every reply is truncated or malformed no longer reads as
healthy. A row counts as a memory that lost its entities unless its kind is
one of the few in :data:`NOT_A_LOSS_ALONE_KINDS`, which do not by themselves
mean a loss (a loss on such a pass is reported by its own
``entities_not_written`` row); a row whose kind cannot be read counts as lost
under ``(malformed)``. The rows carry the ``document_id`` that lost its entities.
The count has no denominator: it says how many memories lost their entities,
not what share of the window that is.

**Only the document's own successful extraction clears a loss.** Every pass of
:func:`~trellis.extract.memory_ingest_hook.run_memory_extraction` whose governed
batch had a command succeed writes one ``EXTRACTION_SUCCEEDED`` row naming the
document. A document stops counting as lost once such a row is strictly newer
than its newest loss row; a row at the same instant leaves it lost, and a loss
after a repair counts again. That is how ``trellis admin reextract-memories`` is
seen to have repaired one. An ``ENTITY_CREATED`` row linked to the document
clears nothing: ``save_knowledge`` with the document as evidence, a caller's
``entity.create`` naming it in ``document_ids``, another memory's reply naming
it as an entity id, and an upsert that carries an old link forward all write
one, and none of them is this document's extraction. The success read is capped
like every other read here and keeps the newest rows, so a truncated read can
only leave a repaired document reported as lost, never the reverse;
``repair_scan`` says when it was. :func:`lost_memory_documents` is the one
implementation of the rule, shared by this report and the repair command's
``--lost`` selection; :func:`memory_extraction_outcome` applies the same
comparison to one document without a window.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, Literal

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel
from trellis.stores.base.event_log import (
    DEFAULT_SCAN_LIMIT,
    EventType,
    ScanCoverage,
    _as_utc,
    scan_events,
)

if TYPE_CHECKING:
    from trellis.stores.base.event_log import EventLog

logger = structlog.get_logger(__name__)

__all__ = [
    "MALFORMED_KIND",
    "NOT_A_LOSS_ALONE_KINDS",
    "NOT_LOST_KINDS",
    "EXTRACTOR_RAISED_KIND",
    "PARTIAL_WRITE_KIND",
    "POLICY_DENIED_KIND",
    "REASON_BUILD_FAILED",
    "REASON_NO_LLM_CLIENT",
    "STATE_AVAILABLE",
    "STATE_UNAVAILABLE",
    "MemoryExtractionHealthReport",
    "LostMemoryDocuments",
    "emit_memory_extraction_state",
    "lost_memory_documents",
    "memory_extraction_outcome",
    "memory_extraction_failure_reasons",
    "summarize_memory_extraction",
]

#: Surface label on the event's ``source`` column.
MEMORY_EXTRACTION_SURFACE = "mcp:memory_extraction"

STATE_AVAILABLE: Final = "available"
STATE_UNAVAILABLE: Final = "unavailable"

#: Why an extractor could not be built. Closed, so a group-by is exhaustive.
#: ``no_llm_client`` is the transient-capable one (a route outage, a config
#: read race); ``build_failed`` is a construction error (a client or the
#: extractor raised). The server retries both on the same interval and never
#: raises either at a save.
REASON_NO_LLM_CLIENT: Final = "no_llm_client"
REASON_BUILD_FAILED: Final = "build_failed"
UNAVAILABLE_REASONS: Final = frozenset({REASON_NO_LLM_CLIENT, REASON_BUILD_FAILED})

#: The ``source_hint`` the save_memory extraction path stamps on its
#: ``EXTRACTION_FAILED`` rows (MCP ``save_memory`` and the ingest hook).
SAVE_MEMORY_SOURCE_HINT: Final = "save_memory"

#: Failure kinds on this path that do not by themselves mean a loss: a
#: missing model identity, a judged-op correlation miss. Both are written on
#: a pass whose drafts go on to the graph write, and that write may still
#: succeed, so they are counted by kind and never as lost. When the write
#: does not succeed, the same pass also writes an ``entities_not_written``
#: row (:func:`trellis.extract.memory_ingest_hook.run_memory_extraction`),
#: and that row is the loss. Every other kind counts as a memory that lost
#: its entities, including a kind added after this reader (a new raising
#: kind such as a token-cap truncation): the set is a short list of
#: exemptions rather than an allowlist of losses, so a reader that has not
#: heard of a kind fails toward "lost" and warns, never toward a healthy
#: report over memories stored with nothing extracted.
NOT_A_LOSS_ALONE_KINDS: Final = frozenset(
    {"model_identity_missing", "judged_op_correlation_failed"}
)

#: A batch where some commands succeeded and some did not (#1438). The same
#: pass writes ``extraction.succeeded``, so the memory has entities: counted
#: in ``partial_extractions``, beside the losses, never as one.
PARTIAL_WRITE_KIND: Final = "entities_partially_written"

#: A pass that raised before any draft reached the write, outside the LLM
#: call (ADR §2.7). Lost like ``entities_not_written``: the memory has no
#: entities. ``reextract-memories`` reports it as ``failed_extractor_raised``,
#: the status it already gave a raise that left no row.
EXTRACTOR_RAISED_KIND: Final = "extractor_raised"

#: A batch every command of which a policy gate refused (#1440). A denial is
#: the deployment's decision, not a loss: counted in
#: ``policy_denied_extractions`` and never selected for repair. A batch that
#: mixes a denial with another failure stays ``entities_not_written``.
POLICY_DENIED_KIND: Final = "policy_violation"

#: Kinds that never count as a loss: the exemptions above plus the kinds that
#: report an outcome which is not a lost memory.
NOT_LOST_KINDS: Final = NOT_A_LOSS_ALONE_KINDS | {
    PARTIAL_WRITE_KIND,
    POLICY_DENIED_KIND,
}

#: The bucket for a row whose ``failure_kind`` is missing, not a string, or
#: blank. It counts as lost: a row the reader cannot classify is still a
#: failure the save_memory path wrote.
MALFORMED_KIND: Final = "(malformed)"

#: Most document ids the report lists, newest first. The count is exact.
_FAILED_DOCUMENT_IDS_SHOWN = 20

#: Rows the reader walks. State-change events are rare by construction, so
#: this is a ceiling a healthy log never reaches; ``scan.truncated`` says
#: when it was.
_EVENT_LIMIT = DEFAULT_SCAN_LIMIT


def emit_memory_extraction_state(
    event_log: EventLog,
    *,
    state: str,
    reason: str | None = None,
    error_type: str | None = None,
) -> bool:
    """Emit one ``MEMORY_EXTRACTION_STATE`` row. Returns whether it landed.

    Advisory and wrapped whole: it runs on the ``save_memory`` write path,
    where one escaped exception fails the write, so no exception type is
    singled out. ``False`` tells the caller the row did not land and the
    transition is still unreported. ``error_type`` is a class name only,
    never a message, which can carry a path or a DSN fragment.
    """
    try:
        event_log.emit(
            EventType.MEMORY_EXTRACTION_STATE,
            source=MEMORY_EXTRACTION_SURFACE,
            payload={"state": state, "reason": reason, "error_type": error_type},
        )
    except Exception:
        logger.warning(
            "memory_extraction_state_emit_failed", state=state, exc_info=True
        )
        return False
    return True


class MemoryExtractionHealthReport(TrellisModel):
    """What the event log says about whether memory extraction is running."""

    #: ``unobserved`` when the window holds no state event — a deployment
    #: with the flag off, one that has never saved a memory, or a state
    #: older than the window. Not a claim that extraction works.
    state: Literal["unobserved", "available", "unavailable"] = "unobserved"
    #: Why, for ``unavailable``; ``None`` otherwise.
    reason: str | None = None
    #: When the newest run of identical states began, so "dark since".
    since: datetime | None = None
    #: ``unavailable`` rows in the window, refreshes included. A count of
    #: events, not of failed saves.
    unavailable_events: int = 0
    scan: ScanCoverage = Field(default_factory=ScanCoverage)
    #: ``EXTRACTION_FAILED`` rows from the save_memory path in the window, by
    #: ``failure_kind`` (#1424). Every kind the path wrote, lost or not.
    failures_by_kind: dict[str, int] = Field(default_factory=dict)
    #: Calls that left a memory with no extracted entity: the rows whose kind
    #: is not in :data:`NOT_LOST_KINDS`. A count of calls, not documents.
    lost_extractions: int = 0
    #: Passes whose batch landed some commands and not others
    #: (:data:`PARTIAL_WRITE_KIND` rows, #1438). Not lost: each also wrote
    #: ``extraction.succeeded``. A count of calls, not documents.
    partial_extractions: int = 0
    #: Passes whose every command a policy gate refused
    #: (:data:`POLICY_DENIED_KIND` rows, #1440). A decision, not a loss.
    policy_denied_extractions: int = 0
    #: Distinct documents among the lost rows that named one.
    lost_documents: int = 0
    #: Up to 20 of those document ids, newest first, so they can be found.
    #: Ids only; the event never carries memory text.
    lost_document_ids: list[str] = Field(default_factory=list)
    #: The lost calls by ``failure_kind``: ``failures_by_kind`` less the
    #: exempt kinds and less the rows of repaired documents.
    lost_by_kind: dict[str, int] = Field(default_factory=dict)
    #: Documents with a loss row in the window whose own extraction later
    #: succeeded (an ``EXTRACTION_SUCCEEDED`` row strictly newer than the
    #: newest loss), so they are no longer counted lost.
    repaired_documents: int = 0
    failure_scan: ScanCoverage = Field(default_factory=ScanCoverage)
    #: Coverage of the ``EXTRACTION_SUCCEEDED`` read that clears repaired
    #: documents.
    repair_scan: ScanCoverage = Field(default_factory=ScanCoverage)


def summarize_memory_extraction(
    event_log: EventLog,
    *,
    days: int = 7,
    limit: int = _EVENT_LIMIT,
) -> MemoryExtractionHealthReport:
    """Read the extraction state over the trailing ``days``."""
    since = datetime.now(tz=UTC) - timedelta(days=days)
    scan = scan_events(
        event_log,
        event_type=EventType.MEMORY_EXTRACTION_STATE,
        since=since,
        limit=limit,
    )
    state: str | None = None
    reason: str | None = None
    state_since: datetime | None = None
    unavailable = 0
    for event in scan.events:  # ascending
        payload: dict[str, Any] = event.payload or {}
        row_state = payload.get("state")
        if row_state not in (STATE_AVAILABLE, STATE_UNAVAILABLE):
            continue
        if row_state == STATE_UNAVAILABLE:
            unavailable += 1
        if row_state != state:
            state_since = _as_utc(event.occurred_at)
        state = row_state
        reason = payload.get("reason") if row_state == STATE_UNAVAILABLE else None
    failures = _summarize_failures(event_log, since=since, limit=limit)
    if state is None:
        return MemoryExtractionHealthReport(scan=scan.coverage, **failures)
    return MemoryExtractionHealthReport(
        state=state,  # type: ignore[arg-type]
        reason=reason if isinstance(reason, str) else None,
        since=state_since,
        unavailable_events=unavailable,
        scan=scan.coverage,
        **failures,
    )


class LostMemoryDocuments(TrellisModel):
    """Memories the save_memory path stored without extracted entities.

    The rows behind ``analyze health``'s ``lost_*`` fields, uncapped:
    ``document_ids`` lists every lost document, newest loss first.
    """

    failures_by_kind: dict[str, int] = Field(default_factory=dict)
    lost_by_kind: dict[str, int] = Field(default_factory=dict)
    lost_extractions: int = 0
    partial_extractions: int = 0
    policy_denied_extractions: int = 0
    document_ids: list[str] = Field(default_factory=list)
    repaired_documents: int = 0
    failure_scan: ScanCoverage = Field(default_factory=ScanCoverage)
    repair_scan: ScanCoverage = Field(default_factory=ScanCoverage)


def lost_memory_documents(
    event_log: EventLog,
    *,
    days: int = 7,
    limit: int = _EVENT_LIMIT,
) -> LostMemoryDocuments:
    """The memories ``analyze health`` reports as lost over the trailing ``days``."""
    since = datetime.now(tz=UTC) - timedelta(days=days)
    return _lost_since(event_log, since=since, limit=limit)


def _lost_since(
    event_log: EventLog, *, since: datetime, limit: int
) -> LostMemoryDocuments:
    """Read the loss rows since ``since`` and clear the repaired documents."""
    scan = scan_events(
        event_log,
        event_type=EventType.EXTRACTION_FAILED,
        since=since,
        limit=limit,
    )
    by_kind: dict[str, int] = {}
    # (kind, document id or None) per loss row, ascending.
    loss_rows: list[tuple[str, str | None]] = []
    newest_loss_at: dict[str, datetime] = {}
    for event in scan.events:  # ascending
        payload: dict[str, Any] = event.payload or {}
        if payload.get("source_hint") != SAVE_MEMORY_SOURCE_HINT:
            continue
        raw_kind = payload.get("failure_kind")
        kind = (
            raw_kind
            if isinstance(raw_kind, str) and raw_kind.strip()
            else MALFORMED_KIND
        )
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if kind in NOT_LOST_KINDS:
            continue
        doc_id = payload.get("document_id")
        named = doc_id if isinstance(doc_id, str) and doc_id else None
        loss_rows.append((kind, named))
        if named is not None:
            newest_loss_at[named] = _as_utc(event.occurred_at)

    repaired, repair_coverage = _repaired_documents(
        event_log, newest_loss_at, limit=limit
    )
    lost_by_kind: dict[str, int] = {}
    lost_ids: list[str] = []
    for kind, named in loss_rows:
        if named is not None and named in repaired:
            continue
        lost_by_kind[kind] = lost_by_kind.get(kind, 0) + 1
        if named is not None:
            lost_ids.append(named)
    return LostMemoryDocuments(
        failures_by_kind=by_kind,
        lost_by_kind=lost_by_kind,
        lost_extractions=sum(lost_by_kind.values()),
        partial_extractions=by_kind.get(PARTIAL_WRITE_KIND, 0),
        policy_denied_extractions=by_kind.get(POLICY_DENIED_KIND, 0),
        document_ids=list(dict.fromkeys(reversed(lost_ids))),
        repaired_documents=len(repaired),
        failure_scan=scan.coverage,
        repair_scan=repair_coverage,
    )


def _repaired_documents(
    event_log: EventLog,
    newest_loss_at: dict[str, datetime],
    *,
    limit: int,
) -> tuple[set[str], ScanCoverage]:
    """Lost documents whose own extraction succeeded after their newest loss."""
    if not newest_loss_at:
        # Nothing to clear, so no read: an exact zero, not an unknown total,
        # which would blank the report's merged ``matched``.
        return set(), ScanCoverage(scanned=0, matched=0, dropped=0)
    scan = scan_events(
        event_log,
        event_type=EventType.EXTRACTION_SUCCEEDED,
        since=min(newest_loss_at.values()),
        limit=limit,
    )
    repaired: set[str] = set()
    for event in scan.events:
        doc_id = _success_document(event)
        if doc_id is None:
            continue
        lost_at = newest_loss_at.get(doc_id)
        if lost_at is not None and _clears(_as_utc(event.occurred_at), lost_at):
            repaired.add(doc_id)
    return repaired, scan.coverage


def _clears(success_at: datetime, loss_at: datetime) -> bool:
    """A success clears a loss only when strictly newer; a tie stays lost."""
    return success_at > loss_at


def _success_document(event: Any) -> str | None:
    """The document a save_memory-path ``EXTRACTION_SUCCEEDED`` row names."""
    payload: dict[str, Any] = event.payload or {}
    if payload.get("source_hint") != SAVE_MEMORY_SOURCE_HINT:
        return None
    doc_id = payload.get("document_id")
    return doc_id if isinstance(doc_id, str) and doc_id else None


#: What :func:`memory_extraction_outcome` says about one document.
ExtractionOutcome = Literal["lost", "succeeded", "none"]

#: Rows of each type read for one document by :func:`memory_extraction_outcome`.
_PER_DOCUMENT_LIMIT = 100


def memory_extraction_outcome(event_log: EventLog, doc_id: str) -> ExtractionOutcome:
    """The newest recorded extraction outcome for one document, unwindowed.

    ``lost`` when its newest loss row has no strictly newer success row (the
    rule :func:`lost_memory_documents` applies); ``succeeded`` when a success
    row exists and no loss row is newer than or equal to it; ``none`` when
    neither was ever written, as for a memory saved with extraction off or
    before success rows existed. A row whose ``failure_kind`` is exempt
    (:data:`NOT_LOST_KINDS`) is not a loss; an unreadable kind is.
    """
    loss_at: datetime | None = None
    for event in event_log.get_events(
        event_type=EventType.EXTRACTION_FAILED,
        payload_filters={
            "document_id": doc_id,
            "source_hint": SAVE_MEMORY_SOURCE_HINT,
        },
        order="desc",
        limit=_PER_DOCUMENT_LIMIT,
    ):
        kind = (event.payload or {}).get("failure_kind")
        if isinstance(kind, str) and kind in NOT_LOST_KINDS:
            continue
        loss_at = _as_utc(event.occurred_at)
        break
    success_at: datetime | None = None
    for event in event_log.get_events(
        event_type=EventType.EXTRACTION_SUCCEEDED,
        payload_filters={
            "document_id": doc_id,
            "source_hint": SAVE_MEMORY_SOURCE_HINT,
        },
        order="desc",
        limit=1,
    ):
        success_at = _as_utc(event.occurred_at)
    if loss_at is not None and (success_at is None or not _clears(success_at, loss_at)):
        return "lost"
    if success_at is not None:
        return "succeeded"
    return "none"


def _summarize_failures(
    event_log: EventLog, *, since: datetime, limit: int
) -> dict[str, Any]:
    """Count the save_memory path's ``EXTRACTION_FAILED`` rows since ``since``."""
    lost = _lost_since(event_log, since=since, limit=limit)
    return {
        "failures_by_kind": lost.failures_by_kind,
        "lost_extractions": lost.lost_extractions,
        "partial_extractions": lost.partial_extractions,
        "policy_denied_extractions": lost.policy_denied_extractions,
        "lost_documents": len(lost.document_ids),
        "lost_document_ids": lost.document_ids[:_FAILED_DOCUMENT_IDS_SHOWN],
        "lost_by_kind": lost.lost_by_kind,
        "repaired_documents": lost.repaired_documents,
        "failure_scan": lost.failure_scan,
        "repair_scan": lost.repair_scan,
    }


def memory_extraction_failure_reasons(
    report: MemoryExtractionHealthReport, *, days: int
) -> list[str]:
    """The ``analyze health`` warning for memories that lost their entities.

    An extractor that was built can still fail every call (#1424), and each
    lost row is a memory stored with no entity extracted from it.
    """
    if not report.lost_extractions:
        return []
    kinds = ", ".join(
        f"{kind} {count}" for kind, count in sorted(report.lost_by_kind.items())
    )
    reason = (
        f"memory extraction: {report.lost_extractions} memory extraction "
        f"call(s) failed ({kinds}) across {report.lost_documents} document(s) "
        f"in {days} day(s); those memories are stored without extracted "
        "entities (ids in memory_extraction.lost_document_ids)"
    )
    return [reason]
