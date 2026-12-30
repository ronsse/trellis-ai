"""The capture sweep — orchestrates reader → distiller → gates → writer.

One nightly pass over the Claude Code transcript directory:

#. **Discover** transcript files; **watermark**-skip unchanged ones.
#. **Parse** each new/changed file into a secret-free digest (F8-safe).
#. **Join** each parsed session to the context packs it was served: one
   ``CAPTURE_SESSION_PACKS`` event, carrying the session's outcome too, and
   written again only when the join changes. Ahead of the trigger, so a
   sampled-out session is joined too.
#. **Trigger** deterministically — error/correction sessions are mandatory,
   clean ones sampled.
#. **Distil** triggered sessions with the local model (fail-closed).
#. **Gate** each candidate: secret-scan (hard drop), then the deterministic
   capture-instruction injection guard, then worthiness.
#. **Reconcile** survivors against stored captures (flag-gated, #263 reuse).
#. **Write** through :func:`~trellis.ingest_corpus.sync.sync_records` — the
   sanctioned reader→core seam ``ingest conversations`` already uses. No
   direct store writes; content-hash idempotency; per-source id-prefix
   scoping; ``MEMORY_STORED`` events; embed-on-ingest.
#. Emit a leak-safe ``MEMORY_OP_JUDGED`` distillation training pair per
   **judged** candidate — ``keep`` for each written memory and ``discard``
   for each one the judge itself called unworthy — then advance the
   watermark for judged sessions only.

Each session runs inside one boundary: a session that raises is counted in
``sessions_errored``, skipped, and left un-watermarked for retry, so it cannot
take the rest of the sweep down with it.

The steps from the write to the watermark save run as a **checkpoint** every
:data:`DEFAULT_CHECKPOINT_EVERY` judged sessions and once more at the end, each
over only the sessions since the last. A sweep that dies keeps what its
checkpoints saved, and the next one re-judges the rest. Within a checkpoint the
order is the one a single end-of-sweep pass had: write, supersessions, training
pairs, and only then each session's cursor, so a session is never watermarked
ahead of its memories. A record that fails to write counts its session in
``sessions_errored`` and leaves it un-watermarked; the other records of the
batch still land.

:func:`rejoin_sessions` is the one other entry: it runs only the parse and the
join step over recent transcripts, ignoring the watermark, to back-fill joins
written before a payload key existed.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import structlog

from trellis.classify.dedup.minhash import MinHashIndex
from trellis.core.hashing import content_hash
from trellis.core.reserved_doc_ids import CAPTURE_DOC_ID_PREFIX
from trellis.core.vector_metadata import resolve_vector_store
from trellis.ingest_corpus.models import SyncRecord
from trellis.ingest_corpus.sync import sync_records
from trellis.llm.egress import (
    EgressGate,
    EgressVerdict,
    failed_read_verdict,
    strictest_verdict,
)
from trellis.llm.routing import LLMConsumer
from trellis.mcp.reconcile import (
    RECONCILIATION_KEY,
    SUPERSEDES_DOC_KEY,
    UPDATES_DOC_KEY,
    reconcile_on_write_enabled,
)
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.schemas.classification import (
    DATA_CLASSIFICATION_KEY,
    DataClassification,
    sensitivity_of,
    sensitivity_rank,
)
from trellis.stores.base.event_log import EventType
from trellis_workers.session_capture import (
    distill,
    gating,
    incremental,
    reconcile_pass,
)
from trellis_workers.session_capture.incremental import JudgeMode
from trellis_workers.session_capture.judge_cost import apply_judge_cost
from trellis_workers.session_capture.models import (
    CandidateMemory,
    CaptureReport,
    SessionDigest,
)
from trellis_workers.session_capture.project import (
    project_domain_record,
    session_project,
)
from trellis_workers.session_capture.secret_scan import scan as scan_for_leak_classes
from trellis_workers.session_capture.transcripts import (
    discover_sessions,
    is_ephemeral_project,
    parent_session_id,
    parse_session,
)
from trellis_workers.session_capture.watermark import JudgeProgress, WatermarkStore

if TYPE_CHECKING:
    from collections.abc import Set as AbstractSet
    from datetime import datetime
    from pathlib import Path

    from trellis.ingest_corpus.models import CorpusSyncReport
    from trellis.llm import LLMClient
    from trellis.llm.types import TokenUsage
    from trellis.schemas.classification import Sensitivity
    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

#: Corpus namespace for captured Claude Code memories. Stored as
#: ``metadata.source_system`` and used as the doc-id prefix so a capture run
#: can never touch another source's documents.
DEFAULT_SOURCE_SYSTEM = "claude-code"

#: Default 1-in-N sampling for clean (non-mandatory) sessions.
DEFAULT_SAMPLE_DENOMINATOR = 5

#: Judged sessions between two checkpoints. A sweep that dies loses at most this
#: many sessions of judging, and a checkpoint costs one write pass and one
#: watermark file rewrite, which a judged session's model call dwarfs.
DEFAULT_CHECKPOINT_EVERY = 5

#: Marker for a captured memory not yet adjudicated (reconcile flag off) — a
#: later reconcile sweep can find these by this metadata value.
MARKER_PENDING = "pending"

_REQUESTED_BY = "worker:session-capture"

#: The ``classified_by`` of the label a memory inherits from the documents its
#: session was served. It marks the label as derived, so it reads apart from one a
#: person set.
SESSION_INHERIT_CLASSIFIER = "session-inherit"


@dataclass
class _PendingSession:
    """One completed session's output, held until its checkpoint."""

    path: Path
    stat: os.stat_result | None
    records: list[SyncRecord]
    survivors: list[CandidateMemory]
    discards: list[CandidateMemory]
    #: How far the judge has now read the session; recorded with its cursor.
    progress: JudgeProgress | None = None


@dataclass
class _SweepWrites:
    """What a sweep's checkpoints share, so several act as one write pass."""

    #: Doc id of every record this sweep created at the write seam: no row had
    #: that id when it was first handed over. Reconciliation must not see
    #: these; see :func:`reconcile_pass.adjudicate`.
    created_doc_ids: set[str] = field(default_factory=set)
    #: Doc id of every record this sweep only put again: a row with that id was
    #: stored before the sweep (a parent whose chunks never landed). It existed
    #: when the sweep began, so reconciliation still judges it (#1417).
    reput_doc_ids: set[str] = field(default_factory=set)
    #: Doc id of every target a checkpoint stale-marked. Reconciliation still
    #: judges these, as the current rows they were when the sweep began; see
    #: :func:`reconcile_pass.adjudicate`.
    superseded_doc_ids: set[str] = field(default_factory=set)
    #: Successor id -> target id of each stored claim a checkpoint declined,
    #: counted and withdrew (#1457). A later re-put of that row in this sweep
    #: still reads the claim it was stored with, so withdrawing it changes
    #: what is counted, never what a later checkpoint stamps; see
    #: :func:`reconcile_pass.adjudicate`.
    withdrawn_claims: dict[str, str] = field(default_factory=dict)
    #: Session ids with at least one memory that landed.
    memory_sessions: set[str] = field(default_factory=set)
    #: One near-duplicate index across every write pass, so the warnings are the
    #: ones a single pass would have raised.
    minhash: MinHashIndex = field(default_factory=MinHashIndex)


def _stat_or_none(path: Path) -> os.stat_result | None:
    """A pre-read stat snapshot; ``None`` if the file vanished (retry later)."""
    try:
        return path.stat()
    except OSError:
        return None


def capture_id_prefix(source_system: str) -> str:
    """Doc-id prefix owned by captured memories of one source."""
    return f"{CAPTURE_DOC_ID_PREFIX}{source_system}:"


def capture_doc_id(source_system: str, content: str) -> str:
    """Content-derived doc id — identical memories collapse to one row."""
    return f"capture:{source_system}:{content_hash(content)}"


def render_memory(candidate: CandidateMemory) -> str:
    """Render a candidate into the stored markdown memory document."""
    return (
        f"# {candidate.title}\n\n"
        f"{candidate.memory}\n\n"
        f"**Signal:** {candidate.signal}\n"
        f"**Evidence:** {candidate.evidence}\n"
        f"**Source:** Claude Code session `{candidate.session_id}`\n"
    )


def _candidate_metadata(candidate: CandidateMemory) -> dict[str, object]:
    """Per-document metadata, including the #263 reconciliation markers."""
    metadata: dict[str, object] = {
        "session_id": candidate.session_id,
        "signal": candidate.signal,
        "memory_type": candidate.memory_type,
        "capture_title": candidate.title,
        "distilled": True,
        "subagent": candidate.is_subagent,
        RECONCILIATION_KEY: candidate.reconciliation or MARKER_PENDING,
    }
    if candidate.updates_doc_id:
        metadata[UPDATES_DOC_KEY] = candidate.updates_doc_id
    if candidate.supersedes_doc_id:
        metadata[SUPERSEDES_DOC_KEY] = candidate.supersedes_doc_id
    if candidate.inherited_sensitivity is not None:
        # Only the sensitivity, never ``regulatory_tags``: no gate reads those,
        # so inheriting them would change nothing a caller can observe (see
        # ``trellis_workers.trace_embed.handler``).
        metadata[DATA_CLASSIFICATION_KEY] = DataClassification(
            sensitivity=candidate.inherited_sensitivity,
            classified_by=[SESSION_INHERIT_CLASSIFIER],
        ).model_dump(mode="json")
    return metadata


def _session_domain_record(
    registry: StoreRegistry, path: Path, root: Path
) -> dict[str, Any] | None:
    """The session's ``domain_resolution`` record, or ``None`` on any failure.

    Advisory and wrapped whole, path reading included, so no failure in it can
    fail or skip a capture write (the ``resolve_stamp_staleness`` rule).
    """
    try:
        return project_domain_record(registry, session_project(path, root))
    except Exception:  # advisory; never fail a capture write
        logger.warning("capture_domain_record_failed", exc_info=True)
        return None


def _with_domain_record(
    metadata: dict[str, object], record: dict[str, Any] | None
) -> dict[str, object]:
    """``metadata`` with the record added under ``domain_resolution``, if any.

    Never under ``domain`` and never in ``content_tags``: those are what
    retrieval scopes on, and this record must change nothing served.
    """
    if record is None:
        return metadata
    return {**metadata, DOMAIN_RESOLUTION_KEY: record}


#: :attr:`GateDecision.gate` values, in the order the gates run.
GATE_SECRET_SCAN = "secret_scan"  # noqa: S105 - a gate name, not a secret
GATE_INJECTION = "injection"
GATE_WORTHINESS = "worthiness"
#: :attr:`GateDecision.gate` for a candidate every gate let through.
GATE_ACCEPTED = "accepted"


@dataclass(frozen=True)
class GateDecision:
    """Which candidate gate stopped a candidate, or that none did.

    ``gate`` is the first gate that rejected it (or :data:`GATE_ACCEPTED`).
    ``matched_classes`` carries the secret scan's class labels, never content;
    ``worthiness`` is the worthiness outcome when that gate ran.
    """

    gate: str
    rendered: str
    matched_classes: tuple[str, ...] = ()
    worthiness: gating.WorthinessOutcome | None = None

    @property
    def accepted(self) -> bool:
        """Whether every gate let the candidate through."""
        return self.gate == GATE_ACCEPTED


def gate_candidate(candidate: CandidateMemory) -> GateDecision:
    """Run the secret-scan, injection and worthiness gates on one candidate.

    Pure: no report, no log, no store. :func:`_gate_candidates` is the sweep's
    caller and does the counting; the offline judge eval calls this directly
    so it applies exactly the gates the sweep applies.
    """
    rendered = render_memory(candidate)
    # Class *labels* only — the scan never returns matched content, so
    # nothing downstream of this call can log or store what it caught.
    matched_classes = scan_for_leak_classes(rendered)
    if matched_classes:
        return GateDecision(
            gate=GATE_SECRET_SCAN,
            rendered=rendered,
            matched_classes=tuple(matched_classes),
        )
    if gating.looks_like_injection(candidate):
        return GateDecision(gate=GATE_INJECTION, rendered=rendered)
    outcome = gating.assess_worthiness(candidate)
    if outcome is not gating.WorthinessOutcome.ACCEPT:
        return GateDecision(gate=GATE_WORTHINESS, rendered=rendered, worthiness=outcome)
    return GateDecision(gate=GATE_ACCEPTED, rendered=rendered, worthiness=outcome)


def _gate_candidates(
    candidates: list[CandidateMemory],
    report: CaptureReport,
    discards: list[CandidateMemory],
) -> list[CandidateMemory]:
    """Apply the secret-scan, injection, and worthiness gates in order.

    Appends to *discards* every candidate the **judge** refused — and only
    those. The gates above worthiness are policy, not judgement, and are
    deliberately excluded; see :func:`_emit_training_pairs`. *discards* is an
    accumulator rather than a second return value: ``run_capture`` hands in
    a per-session list and commits it to the sweep's only once the session
    has completed, and the emit happens once, after the write seam.
    """
    survivors: list[CandidateMemory] = []
    for candidate in candidates:
        report.candidates_distilled += 1
        decision = gate_candidate(candidate)
        if decision.gate == GATE_SECRET_SCAN:
            matched_classes = list(decision.matched_classes)
            for label in matched_classes:
                report.scan_hits_by_class[label] = (
                    report.scan_hits_by_class.get(label, 0) + 1
                )
            report.candidates_blocked_scan += 1
            logger.warning(
                "capture_secret_blocked",
                session_id=candidate.session_id,
                matched_classes=matched_classes,
            )
            continue
        if decision.gate == GATE_INJECTION:
            # Counted, never silent — same pattern as the secret gate.
            report.candidates_rejected_injection += 1
            logger.warning("capture_injection_blocked", session_id=candidate.session_id)
            continue
        if decision.gate == GATE_WORTHINESS:
            report.candidates_rejected_worthiness += 1
            if decision.worthiness is gating.WorthinessOutcome.JUDGED_UNWORTHY:
                report.candidates_rejected_judged_unworthy += 1
                discards.append(candidate)
            else:
                report.candidates_rejected_floor += 1
            continue
        candidate.content = decision.rendered
        survivors.append(candidate)
    return survivors


def run_capture(
    registry: StoreRegistry,
    *,
    transcripts_root: Path,
    watermark_path: Path,
    llm_client: LLMClient | None,
    source_system: str = DEFAULT_SOURCE_SYSTEM,
    sample_denominator: int = DEFAULT_SAMPLE_DENOMINATOR,
    distill_model_id: str = distill.DEFAULT_DISTILL_MODEL,
    dry_run: bool = False,
    checkpoint_every: int = DEFAULT_CHECKPOINT_EVERY,
    judge_system_prompt: str | None = None,
    judge_completion_tokens: int | None = None,
    min_new_chars: int = incremental.DEFAULT_MIN_NEW_CHARS,
    prior_context_chars: int = incremental.DEFAULT_PRIOR_CONTEXT_CHARS,
    clock: Callable[[], float] = time.time,
) -> CaptureReport:
    """Run one capture sweep and return its :class:`CaptureReport`.

    ``checkpoint_every`` is the number of judged sessions between checkpoints
    (see the module docstring). ``judge_system_prompt`` and
    ``judge_completion_tokens`` reach every judge call as
    :func:`~trellis_workers.session_capture.distill.distill_session`'s
    ``system_prompt`` / ``max_tokens``; ``None`` is the production prompt and
    the default completion budget. A dry run writes nothing durable, so it has one
    pass at the end whatever this is.

    A session judged on an earlier sweep has only the turns added since judged,
    with at most ``prior_context_chars`` of the earlier text as read-only
    context, and is skipped while it has grown by less than ``min_new_chars``
    and its file was written to within
    :data:`~trellis_workers.session_capture.incremental.IDLE_JUDGE_AFTER_SECONDS`
    of ``clock()`` (see :mod:`~trellis_workers.session_capture.incremental`).
    """
    if checkpoint_every < 1:
        msg = f"checkpoint_every must be at least 1, got {checkpoint_every}"
        raise ValueError(msg)
    # Build the document store before the judge is paid for any session. The
    # registry builds a store on first use, so a backend it refuses would
    # otherwise surface only after every session had been judged, and since the
    # watermark is saved after that point, the next sweep would pay for the
    # same sessions again. Dry runs too: they call the judge.
    _ = registry.knowledge.document_store
    reconcile_enabled = reconcile_on_write_enabled(registry)
    report = CaptureReport(
        transcripts_root=str(transcripts_root),
        dry_run=dry_run,
        reconcile_enabled=reconcile_enabled,
    )
    watermark, id_prefix = (
        WatermarkStore(watermark_path),
        capture_id_prefix(source_system),
    )

    #: Completed sessions whose records, supersessions and training pairs
    #: wait for the next checkpoint. Each carries the candidates the judge
    #: itself called unworthy, the negative half of the #264 training pairs.
    pending: list[_PendingSession] = []
    writes = _SweepWrites()
    for path in discover_sessions(transcripts_root):
        report.sessions_seen += 1
        if is_ephemeral_project(path, transcripts_root):
            # No durable project for the memory to be about. Counted, not
            # watermarked: if the rule is ever narrowed, these become
            # eligible again without a watermark reset.
            report.sessions_skipped_ephemeral += 1
            continue
        if watermark.is_unchanged(path):
            report.sessions_skipped_watermark += 1
            continue

        # One session's fault must not end the sweep. What the checkpoint
        # consumes — this session's records, survivors and judge discards — is
        # buffered and committed only once it has completed, so a raise writes
        # none of its memories and emits none of its training pairs, and the
        # session is not watermarked, so the next sweep retries it. Its
        # report counters, and any reconcile verdict it had already
        # emitted, are not rolled back. ``Exception``, not a list of types:
        # five unrelated error classes from four stages reach this loop
        # (OverflowError and RecursionError from the judge's reply,
        # UnicodeEncodeError hashing it, a pydantic ValidationError building
        # the prompt, UnicodeDecodeError reading the transcript; each
        # reproduced, none yet seen in production), and an enumeration is how
        # the sixth would take the whole night down again.
        session_discards: list[CandidateMemory] = []
        try:
            # Snapshot BEFORE reading: a tail appended between read-EOF and a
            # post-read stat would otherwise be claimed by the cursor and
            # permanently skipped. With the pre-read snapshot, an appended
            # tail makes the file compare as changed and the session
            # re-processes.
            pre_read_stat = _stat_or_none(path)
            digest = parse_session(path)
            report.sessions_parsed += 1
            report.malformed_lines += digest.malformed_lines
            _record_pack_join(
                registry,
                digest,
                report,
                parent=parent_session_id(path, transcripts_root),
                source_system=source_system,
                dry_run=dry_run,
            )

            if not gating.should_distill(digest, sample_denominator):
                # Two different outcomes hide behind one `False`. An empty
                # digest is the reader finding no conversation; sampling is a
                # deliberate cost decision. Counting them together is how
                # #332 stayed invisible — see
                # ``CaptureReport.sessions_skipped_empty``.
                if digest.is_empty:
                    report.sessions_skipped_empty += 1
                else:
                    report.sessions_sampled_out += 1
                if not dry_run and pre_read_stat is not None:
                    watermark.record(path, stat=pre_read_stat)
                continue

            # Judge only what the judge has not read: a session that grew
            # since an earlier sweep is judged from where that sweep stopped.
            plan = _plan_judge(
                digest,
                path,
                watermark,
                report,
                pre_read_stat=pre_read_stat,
                dry_run=dry_run,
                min_new_chars=min_new_chars,
                prior_context_chars=prior_context_chars,
                now=clock(),
            )
            if plan is None:
                continue
            # The malformed count is read before the judge runs (left to right).
            malformed_before, survivors = (
                report.sessions_judge_malformed,
                (
                    _capture_session(
                        registry,
                        incremental.slice_digest(digest, plan.start),
                        report=report,
                        discards=session_discards,
                        llm_client=llm_client,
                        source_system=source_system,
                        id_prefix=id_prefix,
                        reconcile_enabled=reconcile_enabled,
                        dry_run=dry_run,
                        hidden_doc_ids=writes.created_doc_ids,
                        reput_doc_ids=writes.reput_doc_ids,
                        swept_superseded=writes.superseded_doc_ids,
                        withdrawn_claims=writes.withdrawn_claims,
                        judge_system_prompt=judge_system_prompt,
                        judge_completion_tokens=judge_completion_tokens,
                        prior_context=plan.prior_context,
                        retry_malformed=plan.mode is not JudgeMode.FULL,
                    )
                ),
            )
            if survivors is None:
                # Judge unavailable — leave un-watermarked so a later run
                # retries. An unparsed reply is retried too, but each one is
                # a paid call, so only ``MAX_MALFORMED_RETRIES`` times.
                _note_malformed_retry(
                    watermark,
                    path,
                    pre_read_stat,
                    report,
                    live=report.sessions_judge_malformed > malformed_before
                    and not dry_run,
                )
                continue

            # Recording only: which project the session ran in. Read after
            # the judge, from the transcript path and its ``cwd``, so the
            # judge's prompt is unchanged, and never raises.
            domain_record = (
                _session_domain_record(registry, path, transcripts_root)
                if survivors
                else None
            )
            session_records = [
                SyncRecord(
                    doc_id=candidate.doc_id,
                    # Stored as ``metadata.source_path``, but a logical label,
                    # not a path: the transcript is found by ``session_id``.
                    source_key=f"session/{candidate.session_id}#{i}",
                    content=candidate.content,
                    handler_metadata=_with_domain_record(
                        _candidate_metadata(candidate), domain_record
                    ),
                )
                for i, candidate in enumerate(survivors)
            ]
        except Exception as exc:
            _record_session_error(report, path, exc)
            continue

        pending.append(
            _PendingSession(
                path,
                pre_read_stat,
                session_records,
                survivors,
                session_discards,
                _judged_progress(report, digest, plan, malformed_before),
            )
        )
        if not dry_run and len(pending) >= checkpoint_every:
            _checkpoint(
                registry,
                pending,
                writes,
                report,
                watermark,
                source_system=source_system,
                id_prefix=id_prefix,
                distill_model_id=distill_model_id,
                dry_run=dry_run,
            )
            pending = []

    _checkpoint(
        registry,
        pending,
        writes,
        report,
        watermark,
        source_system=source_system,
        id_prefix=id_prefix,
        distill_model_id=distill_model_id,
        dry_run=dry_run,
    )
    _finish_sweep(registry, report, source_system=source_system)
    return report


def _finish_sweep(
    registry: StoreRegistry, report: CaptureReport, *, source_system: str
) -> None:
    """Price the judge calls, then emit and log the finished report."""
    apply_judge_cost(report)
    _emit_sweep_completed(registry, report, source_system=source_system)
    logger.info("capture_sweep_complete", **report.to_payload())


def _plan_judge(
    digest: SessionDigest,
    path: Path,
    watermark: WatermarkStore,
    report: CaptureReport,
    *,
    pre_read_stat: os.stat_result | None,
    dry_run: bool,
    min_new_chars: int,
    prior_context_chars: int,
    now: float,
) -> incremental.JudgePlan | None:
    """What the judge reads of *digest*; ``None`` when it reads nothing now.

    ``None`` is a session judged before that added no turn, or grew too
    little to be worth a call while its file is still active. Its progress
    does not move. With no new turn its cursor moves (there is nothing to
    judge until it changes); with a short new remainder the cursor stays, so
    the next sweep plans it again and judges it once it grows or goes idle.
    """
    idle = (
        pre_read_stat is not None
        and now - pre_read_stat.st_mtime >= incremental.IDLE_JUDGE_AFTER_SECONDS
    )
    plan = incremental.plan_judge(
        digest,
        watermark.progress(path),
        min_new_chars=min_new_chars,
        prior_context_chars=prior_context_chars,
        idle=idle,
    )
    if plan.mode is not JudgeMode.TOO_LITTLE_NEW:
        return plan
    report.sessions_skipped_little_new += 1
    no_new_turn = plan.start >= len(digest.turns)
    if no_new_turn and not dry_run and pre_read_stat is not None:
        watermark.record(path, stat=pre_read_stat)
    return None


def _note_malformed_retry(
    watermark: WatermarkStore,
    path: Path,
    pre_read_stat: os.stat_result | None,
    report: CaptureReport,
    *,
    live: bool,
) -> None:
    """Count an unparsed reply on a session judged before; give up at the limit.

    Giving up moves the cursor and keeps the progress, so the unread turns
    are judged when the file next changes rather than on every sweep. Not
    *live* (the judge was unavailable, or a dry run) counts nothing.
    """
    if not live:
        return
    retries = watermark.note_malformed(path)
    if retries >= incremental.MAX_MALFORMED_RETRIES and pre_read_stat is not None:
        watermark.record(path, stat=pre_read_stat)
        report.sessions_judge_malformed_gave_up += 1
        logger.warning("distill_malformed_retries_exhausted", retries=retries)
    watermark.save()


def _judged_progress(
    report: CaptureReport,
    digest: SessionDigest,
    plan: incremental.JudgePlan,
    malformed_before: int,
) -> JudgeProgress | None:
    """Count a judged session's mode and say how far the judge has now read it.

    ``None`` (progress untouched) when the judge's reply did not parse,
    i.e. ``sessions_judge_malformed`` rose past *malformed_before*: a reply
    that could not be read is not a reading of the turns.

    The progress is recorded with the cursor at the checkpoint, after the
    session's memories are written, so a crash before then re-judges rather
    than loses.
    """
    if report.sessions_judge_malformed > malformed_before:
        return None
    if plan.mode is JudgeMode.INCREMENTAL:
        report.sessions_judged_incremental += 1
    elif plan.mode is JudgeMode.RESET:
        report.sessions_judge_reset += 1
    read = distill.turns_read(
        incremental.slice_digest(digest, plan.start),
        prior_context=plan.prior_context,
    )
    if read.truncated:
        report.turns_truncated += 1
    return incremental.progress_after(digest, plan, read.count)


def _record_pack_join(
    registry: StoreRegistry,
    digest: SessionDigest,
    report: CaptureReport,
    *,
    parent: str | None,
    source_system: str,
    dry_run: bool,
) -> bool:
    """Record which context packs *digest*'s session was served.

    One ``CAPTURE_SESSION_PACKS`` event keyed on the session id, its payload
    the join itself; see :class:`~trellis.stores.base.event_log.EventType`.
    An event rather than a field on the pack: the server that assembles a
    pack is not told which Claude Code session asked (a pack's
    ``session_id`` is whatever the agent passes), and the pack's
    ``PACK_ASSEMBLED`` event cannot be amended once a transcript names it,
    because the event log is append-only. A payload is a plain dict, so no
    ``extra="forbid"`` schema has to grow a field for it.

    The payload's ``outcome`` is the session's
    :class:`~trellis_workers.session_capture.outcome.SessionOutcome`: what
    the session did, read from its transcript and from no pack, so sessions
    that retrieved can be compared with sessions that did not from one row
    each. A sub-agent's transcript has its own join and its own outcome, and
    a parent's outcome holds none of its sub-agents' work.

    The payload's ``retrieval_timing`` is where the first retrieval sat among
    the session's tool calls (``first_retrieval_ordinal`` of
    ``tool_call_count``), and whether a Stop or SubagentStop hook's feedback
    came before it (``hook_feedback_before_first_retrieval``, with the
    ``hook_feedback_messages`` count). The pack holdout reads it to apply its
    ``pre_treatment`` exclusion: a retrieval the hook asked for at the end is
    not a treatment. See :meth:`SessionDigest.retrieval_timing_payload`.

    The payload's ``covariates`` are two pre-treatment facts the holdout's
    secondary analysis adjusts for: ``brief_chars``, the length of the first
    user turn (a sub-agent's brief), and ``agent_type_digest``, a SHA-256
    prefix of the type its sidecar names. A count and a pseudonymous handle
    (a short hash of a small vocabulary can be reversed by trying names, so it
    stays in the join payload and out of every report), never the text or
    the name. See
    :meth:`SessionDigest.covariates_payload`.

    A transcript with no turn and no tool call gets no join: a blank file or
    a workflow journal is not a session, and an empty join there would claim
    one ran without retrieving. Every other parse is compared with the
    session's latest join, outcome included, and writes only on a
    difference, so a judge-outage retry or a watermark reset adds nothing
    while a transcript that grew records its new packs and outcome. A join
    written before the outcome, the timing or the covariates existed differs
    from every new parse, so the session's next parse writes it again with
    them; a session whose file never changes is not parsed again by the sweep,
    and its join keeps reading as ``unknown`` to the holdout until
    :func:`rejoin_sessions` (``trellis-session-capture --rejoin-since``) parses
    it. A watermark reset is not the remedy: it re-runs distillation.

    Not fail-soft, unlike :func:`_emit_sweep_completed`: this runs inside
    the per-session boundary, so a failed write leaves the session
    un-watermarked for the next sweep. Swallowing it would watermark the
    session and lose its join for good. A dry run reads, counts and writes
    nothing.

    Returns ``False`` when the transcript is not a session (no turn and no
    tool call) and so was neither compared nor counted, ``True`` otherwise,
    whether the join was written, would be written (dry run) or was unchanged.
    """
    if digest.is_empty and not digest.tool_calls:
        return False
    report.pack_ids_unparsed += digest.pack_ids_unparsed
    payload: dict[str, object] = {
        "pack_ids": list(digest.pack_ids),
        "retrieval_results": digest.retrieval_results,
        "retrieval_errors": digest.retrieval_errors,
        "pack_ids_unparsed": digest.pack_ids_unparsed,
        "parent_session_id": parent,
        "source_system": source_system,
        "outcome": digest.outcome.to_payload(),
        "retrieval_timing": digest.retrieval_timing_payload(),
        "covariates": digest.covariates_payload(),
    }
    event_log = registry.operational.event_log
    latest = event_log.get_events(
        event_type=EventType.CAPTURE_SESSION_PACKS,
        entity_id=digest.session_id,
        order="desc",
        limit=1,
    )
    if latest and latest[0].payload == payload:
        report.pack_joins_unchanged += 1
        return True
    if not dry_run:
        event_log.emit(
            EventType.CAPTURE_SESSION_PACKS,
            source=_REQUESTED_BY,
            entity_id=digest.session_id,
            entity_type="capture_session",
            payload=payload,
        )
    report.pack_joins_recorded += 1
    return True


@dataclass
class RejoinReport:
    """What one :func:`rejoin_sessions` run did, as the CLI prints it.

    ``sessions_scanned`` is the transcripts at or after the cut-off that were
    parsed: ``pack_joins_recorded + pack_joins_unchanged +
    sessions_skipped_empty + sessions_errored``. An ephemeral-project transcript
    is skipped before any parse, as the sweep skips it, and counted apart in
    ``sessions_skipped_ephemeral`` so the skip is visible rather than absorbed.
    """

    since: datetime
    transcripts_root: str
    source_system: str = DEFAULT_SOURCE_SYSTEM
    dry_run: bool = False
    sessions_scanned: int = 0
    pack_joins_recorded: int = 0
    pack_joins_unchanged: int = 0
    sessions_skipped_empty: int = 0
    sessions_skipped_ephemeral: int = 0
    sessions_errored: int = 0

    def to_payload(self) -> dict[str, object]:
        return {
            "mode": "rejoin",
            "since": self.since.isoformat(),
            "dry_run": self.dry_run,
            "transcripts_root": self.transcripts_root,
            "source_system": self.source_system,
            "sessions_scanned": self.sessions_scanned,
            "pack_joins_recorded": self.pack_joins_recorded,
            "pack_joins_unchanged": self.pack_joins_unchanged,
            "sessions_skipped_empty": self.sessions_skipped_empty,
            "sessions_skipped_ephemeral": self.sessions_skipped_ephemeral,
            "sessions_errored": self.sessions_errored,
        }


def _modified_at_or_after(path: Path, cutoff: datetime) -> bool:
    """Whether the transcript's mtime is at or after *cutoff*.

    A file that vanished since discovery is not selected: there is nothing
    left to rejoin, and the sweep treats the same race as "retry later".
    """
    try:
        return path.stat().st_mtime >= cutoff.timestamp()
    except OSError:
        return False


def rejoin_sessions(
    registry: StoreRegistry,
    *,
    transcripts_root: Path,
    since: datetime,
    source_system: str = DEFAULT_SOURCE_SYSTEM,
    dry_run: bool = False,
) -> RejoinReport:
    """Re-parse recent transcripts and rewrite only the pack joins that differ.

    The one-off back-fill for joins written before a payload key existed (the
    outcome, ``retrieval_timing``, ``covariates``): a session whose file never
    changes is not parsed again by the sweep, so its old join would read as
    ``unknown`` to the pack holdout for good. This selects every transcript
    the sweep would discover whose mtime is at or after *since*, **ignoring the
    watermark**, parses it exactly as the sweep does and hands it to
    :func:`_record_pack_join`, which writes only when the join differs from the
    session's latest one.

    Nothing else runs: no trigger, no judge, no distillation, no memory or
    document write, no ``CAPTURE_SWEEP_COMPLETED``, no training pair, and the
    watermark file is neither read nor written. A session that raises is counted
    in ``sessions_errored`` and logged, and the run goes on.

    The rewritten join is stamped when it is written, never backdated. The
    holdout reads that stamp (settle check, main-session rollup, join scan
    window); see ``docs/agent-guide/operations.md``.
    """
    report = RejoinReport(
        since=since,
        transcripts_root=str(transcripts_root),
        source_system=source_system,
        dry_run=dry_run,
    )
    joins = CaptureReport(transcripts_root=str(transcripts_root), dry_run=dry_run)
    for path in discover_sessions(transcripts_root):
        if not _modified_at_or_after(path, since):
            continue
        if is_ephemeral_project(path, transcripts_root):
            report.sessions_skipped_ephemeral += 1
            continue
        report.sessions_scanned += 1
        # ``Exception``, not a list of types, for the reason ``run_capture``
        # gives at its own per-session boundary.
        try:
            considered = _record_pack_join(
                registry,
                parse_session(path),
                joins,
                parent=parent_session_id(path, transcripts_root),
                source_system=source_system,
                dry_run=dry_run,
            )
        except Exception as exc:
            report.sessions_errored += 1
            logger.warning(
                "capture_rejoin_session_failed",
                session_id=path.stem,
                error_class=type(exc).__name__,
                exc_info=exc,
            )
            continue
        if not considered:
            report.sessions_skipped_empty += 1
    report.pack_joins_recorded = joins.pack_joins_recorded
    report.pack_joins_unchanged = joins.pack_joins_unchanged
    logger.info("capture_rejoin_complete", **report.to_payload())
    return report


def _record_session_error(report: CaptureReport, path: Path, exc: Exception) -> None:
    """Count, warn and log one session that raised mid-sweep.

    The warning names the class only: an exception message can quote the
    transcript or the reply, and warnings ride the sweep payload. The
    traceback goes to the log alone, passed as the exception itself rather
    than ``exc_info=True``, so it does not depend on being called from
    inside the handler.
    """
    error_class = type(exc).__name__
    report.sessions_errored += 1
    report.warnings.append(
        {"kind": "session_error", "session_id": path.stem, "error_class": error_class}
    )
    logger.warning(
        "capture_session_failed",
        session_id=path.stem,
        error_class=error_class,
        exc_info=exc,
    )


def _emit_sweep_completed(
    registry: StoreRegistry,
    report: CaptureReport,
    *,
    source_system: str,
) -> None:
    """Persist the sweep funnel as one ``CAPTURE_SWEEP_COMPLETED`` event.

    **Unconditional**, including a sweep that adjudicated nothing and a dry
    run (flagged, the ``CORPUS_SYNCED`` convention). A conditional emit would
    reproduce the hole this exists to close: ``CORPUS_SYNCED`` fires from the
    write seam and so only when something was written, which makes a sweep
    that judged forty sessions and kept none look identical to a sweep that
    never ran.

    Fail-soft, for the same reason :func:`trellis.ops.write_health.
    record_write_rejection` is: a telemetry outage must not turn a completed
    sweep into a crashed one, and the sweep's real output is already durable
    in the document store by the time this runs.
    """
    payload = report.to_payload()
    # Warning *bodies* carry transcript paths and near-duplicate doc ids;
    # the funnel only needs their shape, and the event log has a different
    # retention profile than the run log.
    warnings = payload.pop("warnings", [])
    payload["warning_kinds"] = dict(
        Counter(str(w.get("kind", "unknown")) for w in warnings)
    )
    payload["source_system"] = source_system
    try:
        registry.operational.event_log.emit(
            EventType.CAPTURE_SWEEP_COMPLETED,
            source=_REQUESTED_BY,
            entity_id=f"capture:{source_system}",
            entity_type="capture_sweep",
            payload=payload,
        )
    except Exception:
        logger.warning("capture_sweep_event_emit_failed", exc_info=True)


def _readable_served_ids(payload: Mapping[str, Any]) -> set[str] | None:
    """The item ids a ``PACK_ASSEMBLED`` payload records, or ``None`` if it has none.

    ``served_item_ids`` answers an empty set both for "served nothing" and for
    "no record of what it served". Here the two must differ: a payload that
    carries none of the three item records, or one whose record is not a
    well-formed list, cannot show the session was not served a labelled
    document, so it is ``None``. A well-formed empty list is a pack that served
    nothing. The three are read and united: ``injected_item_ids`` (flat packs),
    ``injected_items`` (flat, and sectioned packs since they began to emit it)
    and ``sections[].item_ids`` (every sectioned pack ever written, and the
    only record in those written before ``injected_items`` existed).
    """
    ids = payload.get("injected_item_ids")
    rows = payload.get("injected_items")
    sections = payload.get("sections")
    if ids is None and rows is None and sections is None:
        return None
    lists: list[Any] = []
    if ids is not None:
        lists.append(ids)
    if rows is not None:
        if not isinstance(rows, list):
            return None
        lists.extend(
            [r.get("item_id") if isinstance(r, Mapping) else None] for r in rows
        )
    if sections is not None:
        if not isinstance(sections, list):
            return None
        lists.extend(
            s.get("item_ids") if isinstance(s, Mapping) else None for s in sections
        )
    served: set[str] = set()
    for one in lists:
        if not isinstance(one, list) or not all(isinstance(i, str) and i for i in one):
            return None
        served.update(one)
    return served


@dataclass(frozen=True)
class _SessionServing:
    """What the packs a session was served say, for the screen and for the label.

    ``verdict`` keeps the session off its route unless it is ``PERMITTED``.
    ``inherited`` is the label a memory distilled from the session carries: the
    strictest one above ``internal`` among the documents it was served, and
    ``restricted`` when one could not be judged. ``None`` stamps nothing.
    """

    verdict: EgressVerdict
    inherited: Sensitivity | None = None


def _stricter(a: Sensitivity | None, b: Sensitivity | None) -> Sensitivity | None:
    """The stricter of two optional labels; ``None`` is the absence of one."""
    if a is None:
        return b
    if b is None:
        return a
    return b if sensitivity_rank(b) > sensitivity_rank(a) else a


def _on_route(
    egress: EgressGate,
    verdict: EgressVerdict,
    inherited: Sensitivity | None,
    *,
    unreadable: bool,
) -> _SessionServing:
    """The screen's answer for the route the session would be sent to.

    A route that is not local keeps ``verdict`` as judged: a served label above
    ``internal`` is a reason to keep the session off it. A local route admits any
    label, so a label is not a reason to skip, only to stamp: it is
    ``PERMITTED`` with ``inherited`` set, unless a store could not answer
    (``unreadable``). Then it is ``UNREADABLE`` and the session is held, because
    a retry may lower the label and a memory is not written unlabelled on a
    read that failed.
    """
    if not egress.local:
        return _SessionServing(verdict, inherited)
    if unreadable or verdict is EgressVerdict.UNREADABLE:
        return _SessionServing(EgressVerdict.UNREADABLE, inherited)
    return _SessionServing(EgressVerdict.PERMITTED, inherited)


def _session_egress_verdict(
    registry: StoreRegistry, digest: SessionDigest, egress: EgressGate
) -> _SessionServing:
    """Whether the digest may go to the route, and what label its memories inherit.

    A transcript carries no label, but the packs its session was served name
    documents that do, and the memory distilled from it must not be served below
    them. One read of the served documents answers both questions
    (:meth:`~trellis.llm.egress.EgressGate.judge_served`), on every route.

    On a route that is not local, any served document labelled above
    ``internal`` makes the verdict ``WITHHELD``, whatever else failed to read.
    So does a pack event that records no readable item list: events are
    immutable, so that is a permanent fact no retry can clear, and the session
    stays off the route without failing a strict run. Otherwise a store that
    could not answer (the event log, a served document's row) makes it
    ``UNREADABLE``: kept off the route, reported as a fault a later sweep may
    clear.

    On a local route nothing is kept off it for a label: the session is
    distilled and the memory is stamped with ``inherited``. A permanent fact
    (an unparseable row, a chunk whose parent is gone, an event with no readable
    item list) stamps ``restricted``, because content that cannot be judged is
    not judged ``internal``. A store that could not answer holds the session
    instead (``UNREADABLE``), un-watermarked and counted like the fault it is.

    A retrieval result whose pack line did not parse
    (:attr:`~trellis_workers.session_capture.models.SessionDigest.pack_ids_unparsed`)
    is the same permanent fact as an event with no readable item list: the
    session was served something nothing can name, so it is withheld (and
    stamped ``restricted`` on a local route), never read as a session that was
    served no pack.

    A pack whose event the log no longer holds names nothing to read and is
    skipped.
    """
    if digest.pack_ids_unparsed:
        return _on_route(egress, EgressVerdict.WITHHELD, "restricted", unreadable=False)
    verdict = EgressVerdict.PERMITTED
    inherited: Sensitivity | None = None
    unreadable = False
    seen: set[str] = set()
    try:
        for pack_id in digest.pack_ids:
            for event in registry.operational.event_log.get_events(
                event_type=EventType.PACK_ASSEMBLED, entity_id=pack_id, limit=1
            ):
                served = _readable_served_ids(event.payload)
                if served is None:
                    # Nothing says what the pack served, now or on any retry, and
                    # ``restricted`` is the strictest label: nothing read can
                    # lower it.
                    return _on_route(
                        egress, EgressVerdict.WITHHELD, "restricted", unreadable=False
                    )
                judgement = egress.judge_served(sorted(served - seen))
                seen |= served
                verdict = strictest_verdict(verdict, judgement.verdict)
                inherited = _stricter(inherited, judgement.inherited)
                unreadable = unreadable or judgement.unreadable
                if verdict is EgressVerdict.WITHHELD and not egress.local:
                    return _SessionServing(verdict)
    except Exception as exc:
        # GRACEFUL-DEGRADATION: fail closed. A pack that cannot be read must
        # not read as permission to send the transcript off the host, nor as a
        # memory with no label. An event row whose own bytes do not parse never
        # will, so it is withheld (``restricted`` on a local route); an event
        # log that could not answer is counted under
        # ``sessions_skipped_egress_unreadable``, which strict mode fails on.
        fault = failed_read_verdict(exc)
        return _on_route(
            egress,
            strictest_verdict(verdict, fault),
            "restricted" if fault is EgressVerdict.WITHHELD else inherited,
            unreadable=unreadable or fault is EgressVerdict.UNREADABLE,
        )
    return _on_route(egress, verdict, inherited, unreadable=unreadable)


def _label_to_stamp(
    registry: StoreRegistry, doc_id: str, inherited: Sensitivity | None
) -> Sensitivity | None:
    """``inherited``, unless the row stored at ``doc_id`` is labelled as strictly.

    A label is never lowered, and an equal one is not rewritten. The id is
    content-derived, so a row is already there only when the same memory was
    captured before: its label stands if it is at least as strict, and a fresh
    stamp replaces it only if it is stricter (a write merges fresh metadata over
    the stored). A row that cannot be read raises, which leaves the session
    un-watermarked for a retry rather than writing it unlabelled.
    """
    if inherited is None:
        return None
    stored = registry.knowledge.document_store.get(doc_id)
    if stored is not None and sensitivity_rank(
        sensitivity_of(stored.get("metadata"))
    ) >= sensitivity_rank(inherited):
        return None
    return inherited


def _record_egress_skip(
    report: CaptureReport, digest: SessionDigest, verdict: EgressVerdict
) -> None:
    """Count one session kept off the route; an unreadable one also warns.

    ``WITHHELD`` is a label doing its job and only counts. ``UNREADABLE`` is a
    store that could not answer, so it warns (visible on the default CLI, which
    logs at WARNING), rides the sweep payload and fails a strict run.
    """
    if verdict is EgressVerdict.WITHHELD:
        report.sessions_skipped_egress_withheld += 1
        return
    report.sessions_skipped_egress_unreadable += 1
    report.warnings.append(
        {"kind": "egress_unreadable", "session_id": digest.session_id}
    )
    logger.warning("capture_session_egress_unreadable", session_id=digest.session_id)


def _capture_session(
    registry: StoreRegistry,
    digest: SessionDigest,
    *,
    report: CaptureReport,
    discards: list[CandidateMemory],
    llm_client: LLMClient | None,
    source_system: str,
    id_prefix: str,
    reconcile_enabled: bool,
    dry_run: bool,
    hidden_doc_ids: AbstractSet[str] = frozenset(),
    reput_doc_ids: AbstractSet[str] = frozenset(),
    swept_superseded: AbstractSet[str] = frozenset(),
    withdrawn_claims: Mapping[str, str] | None = None,
    judge_system_prompt: str | None = None,
    judge_completion_tokens: int | None = None,
    prior_context: str | None = None,
    retry_malformed: bool = False,
) -> list[CandidateMemory] | None:
    """Distil, gate, and reconcile one session; ``None`` if the judge is down.

    With ``retry_malformed`` (a session judged on an earlier sweep), a reply
    that does not parse also returns ``None``: counted as malformed, nothing
    read, so neither progress nor cursor moves and the next sweep asks again.
    A full judgement (no recorded progress) keeps the long-standing posture:
    watermarked, and
    (see :func:`_judged_progress`) no progress recorded.

    ``dry_run`` reaches ``adjudicate`` so the verdict events are withheld too
    (#408). It is a required keyword the whole way down: the parameter was
    simply absent here, which is how a dry run came to write. The verdicts are
    still computed and reported — the plan a dry run prints has to be the plan
    the live sweep would execute.
    """
    # Nothing is sent with no client, so the no-client path is not gated.
    inherited: Sensitivity | None = None
    if llm_client is not None:
        serving = _session_egress_verdict(
            registry,
            digest,
            EgressGate.for_route(
                registry,
                LLMConsumer.SESSION_CAPTURE,
                registry.knowledge.document_store,
            ),
        )
        if serving.verdict is not EgressVerdict.PERMITTED:
            # Not a judge outage: nothing was asked and nothing failed.
            # Returning ``None`` leaves the session un-watermarked, so a sweep
            # over a route declared local distils it.
            _record_egress_skip(report, digest, serving.verdict)
            return None
        inherited = serving.inherited
    distill_result = distill.distill_session(
        llm_client,
        digest,
        system_prompt=judge_system_prompt,
        max_tokens=judge_completion_tokens,
        prior_context=prior_context,
    )
    _add_judge_usage(report, distill_result.usage)
    if distill_result.outcome is distill.DistillOutcome.UNAVAILABLE:
        report.sessions_judge_unavailable += 1
        reason = distill_result.failure_reason or "other"
        by_reason = report.sessions_judge_unavailable_by_reason
        by_reason[reason] = by_reason.get(reason, 0) + 1
        report.warnings.append(
            {"kind": "distill_unavailable", "session_id": digest.session_id}
        )
        return None
    if distill_result.outcome is distill.DistillOutcome.MALFORMED:
        report.sessions_judge_malformed += 1
        logger.warning(
            "distill_response_malformed",
            session_id=digest.session_id,
            parse_error=distill_result.parse_error,
        )
        if retry_malformed:
            # Not counted in ``sessions_triggered`` below, unlike a full
            # judgement's (no recorded progress) malformed reply, which is.
            report.sessions_judge_malformed_on_rejudge += 1
            return None

    report.sessions_triggered += 1
    candidates = list(distill_result.candidates)
    input_hash = content_hash(digest.salient_text)
    input_length = len(digest.salient_text)
    for candidate in candidates:
        candidate.input_hash = input_hash
        candidate.input_length = input_length
        # Provenance, not a judgement: a sub-agent transcript's "user" turns
        # are an orchestrator's prompt, so a reader (and any later weighting)
        # needs to know which kind of conversation this came from.
        candidate.is_subagent = digest.is_subagent

    survivors = _gate_candidates(candidates, report, discards)
    for candidate in survivors:
        candidate.doc_id = capture_doc_id(source_system, candidate.content)
        candidate.inherited_sensitivity = _label_to_stamp(
            registry, candidate.doc_id, inherited
        )

    if reconcile_enabled:
        return reconcile_pass.adjudicate(
            registry,
            survivors,
            client=llm_client,
            id_prefix=id_prefix,
            report=report,
            dry_run=dry_run,
            hidden_doc_ids=hidden_doc_ids,
            reput_doc_ids=reput_doc_ids,
            swept_superseded=swept_superseded,
            withdrawn_claims=withdrawn_claims,
        )
    for candidate in survivors:
        candidate.reconciliation = MARKER_PENDING
    return survivors


def _add_judge_usage(report: CaptureReport, usage: TokenUsage | None) -> None:
    """Sum one distillation call's reported token usage into the report."""
    if usage is None:
        return
    report.judge_calls_with_usage += 1
    report.judge_input_tokens += usage.prompt_tokens
    report.judge_output_tokens += usage.completion_tokens
    if usage.reasoning_tokens is not None:
        report.judge_reasoning_tokens = (
            report.judge_reasoning_tokens or 0
        ) + usage.reasoning_tokens


def _write_records(
    registry: StoreRegistry,
    records: list[SyncRecord],
    report: CaptureReport,
    source_system: str,
    id_prefix: str,
    dry_run: bool,
    *,
    minhash: MinHashIndex,
    failed: dict[int, Exception],
) -> None:
    """Write survivors through the sanctioned sync_records seam.

    A record that raises is left out of the counts and filed in *failed* under
    its ``id()``, and the rest are still written. Nothing here says which
    session it belonged to; :func:`_checkpoint` does.
    """
    if not records:
        return

    def record_failed(record: SyncRecord, exc: Exception) -> None:
        failed[id(record)] = exc

    sync_report = sync_records(
        registry,
        records,
        source_system=source_system,
        id_prefix=id_prefix,
        root_label=report.transcripts_root,
        requested_by=_REQUESTED_BY,
        dry_run=dry_run,
        detect_moves=False,
        on_record_error=record_failed,
        minhash=minhash,
    )
    counts = sync_report.counts()
    report.memories_written += counts["ingested"] + counts["updated"]
    report.memories_skipped_unchanged += counts["skipped_unchanged"]
    _count_label_inherited(report, records, sync_report)
    report.warnings.extend(sync_report.warnings)


def _stamped_label(record: SyncRecord) -> Sensitivity | None:
    """The label ``record`` was built to be written under, if it inherits one."""
    stamp = record.handler_metadata.get(DATA_CLASSIFICATION_KEY)
    if isinstance(stamp, Mapping) and stamp.get("classified_by") == [
        SESSION_INHERIT_CLASSIFIER
    ]:
        return sensitivity_of(record.handler_metadata)
    return None


def _count_label_inherited(
    report: CaptureReport, records: list[SyncRecord], sync_report: CorpusSyncReport
) -> None:
    """Count the written (or, in a dry run, planned) records that carry a stamp.

    Read off the write seam's own outcomes, so a record that failed or was
    skipped as unchanged is not counted, and a dry run counts what the live
    sweep would write.
    """
    labels = {r.doc_id: _stamped_label(r) for r in records}
    for outcome in sync_report.files:
        level = labels.get(outcome.doc_id)
        if level is None or outcome.action == "skip":
            continue
        report.memories_label_inherited += 1
        report.memories_label_inherited_by_level[level] = (
            report.memories_label_inherited_by_level.get(level, 0) + 1
        )


def _landed_of(
    session: _PendingSession, failed: dict[int, Exception]
) -> list[CandidateMemory]:
    """The candidates of *session* whose records the write seam did not fail."""
    return [
        candidate
        for candidate, record in zip(session.survivors, session.records, strict=True)
        if id(record) not in failed
    ]


def _checkpoint(
    registry: StoreRegistry,
    batch: list[_PendingSession],
    writes: _SweepWrites,
    report: CaptureReport,
    watermark: WatermarkStore,
    *,
    source_system: str,
    id_prefix: str,
    distill_model_id: str,
    dry_run: bool,
) -> None:
    """Write one batch of completed sessions, then advance what rests on it.

    The order is the one the sweep had when it ran this once, at its end:
    the write, then supersessions, then training pairs, then each session's
    cursor and the watermark file. The cursor goes last because a session whose
    cursor is saved is never judged again: losing a memory is worse than
    judging its session twice, so nothing watermarks a session ahead of its
    records, and a crash in between costs a re-judge.

    What each step does with a batch that did not all land:

    * **A record that fails to write** counts its session in
      ``sessions_errored`` and leaves it un-watermarked. The batch's other
      records are written. A record whose chunks fail may already have its
      parent document (:func:`~trellis.ingest_corpus.sync._apply_record` writes
      the parent first), and the retry does not take that for landed: both the
      write's same-hash skip and reconcile's exact-duplicate check read the
      chunk rows (:func:`~trellis.ingest_corpus.sync.record_landed`), find one
      missing or different, and write the record again. Of the failed
      session's own candidates, those that did land still get their
      supersession, because the retry would drop them as exact duplicates. The
      session gets **no training pairs** in this run, ``keep`` and ``discard``
      alike: it has no watermark, the retry judges it afresh and emits its own
      once it completes, and a ``keep`` pair emitted now would be emitted a
      second time then when reconcile is off. With reconcile on the retry
      drops each of its landed candidates as an exact duplicate, which emits no
      pair, so those candidates get a ``keep`` pair from neither run.
    * **A failure outside any one record** (the write seam itself raising)
      errors every session of the batch and skips the batch's supersessions and
      pairs, since which records landed is not known. Nothing is watermarked.
    * **A failure in supersessions** errors, and leaves un-watermarked, every
      completed session holding a candidate that names a target, since the
      raise may have skipped any of them. The batch's pairs are still emitted
      for its completed sessions: the retry drops a landed candidate as an
      exact duplicate, and a duplicate emits no pair, so skipping them now
      would lose them. The retry applies the supersession the raise skipped,
      because an exact duplicate whose target is not yet marked superseded
      repairs it (:func:`~reconcile_pass.adjudicate`).
    * **A failure in pairs** errors the sessions that completed, with or without
      a record, and leaves them un-watermarked. Their memories are already
      stored.

    A session with no record to write (nothing survived the gates) still waits
    for its checkpoint, so its ``discard`` pairs go out before its cursor.
    Sessions the sweep skipped without judging are stamped as they are skipped
    and saved with whichever checkpoint comes next.

    **What a kill still loses.** The process going away between the write and
    the pairs loses that batch's ``keep`` pairs when reconcile is on, because
    the retry finds every landed candidate already stored and drops it as a
    duplicate; the supersessions are not lost, the retry repairs them. The loss
    is bounded by ``checkpoint_every`` sessions and is training data only, so
    nothing is built to recover it. A kill between the pairs and the watermark
    save does the opposite when reconcile is off: the retry emits that batch's
    ``keep`` pairs a second time (reconcile off, as before checkpoints). A kill
    between a chunk's write and its embed leaves that chunk with no vector row,
    and :func:`~trellis.ingest_corpus.sync.record_landed` compares rows, not
    vectors, so the retry reads the record as landed. A retry whose judge words
    the memory differently finds no exact duplicate, so the supersession repair
    (exact-match only) does not run for it; it supersedes the target only if the
    judge says so again.

    A dry run writes nothing durable, so it makes no mid-sweep checkpoint and
    skips the supersessions, the pairs and the watermark here.
    """
    records = [record for session in batch for record in session.records]
    # A created id is hidden from reconciliation from here on, whether or not
    # the write succeeds: a half-written document is as much this sweep's own
    # as a whole. A re-put id stays visible (#1417).
    _sort_written_ids(registry, records, writes)
    failed: dict[int, Exception] = {}
    #: Sessions every one of whose records landed (or that had none to write).
    complete: list[_PendingSession] = []
    #: Every candidate that landed, including a failed session's own.
    landed: list[CandidateMemory] = []
    #: The completed sessions' survivors and discards: the sweep's training pairs.
    paired: list[CandidateMemory] = []
    discards: list[CandidateMemory] = []
    try:
        _write_records(
            registry,
            records,
            report,
            source_system,
            id_prefix,
            dry_run,
            minhash=writes.minhash,
            failed=failed,
        )
    except Exception as exc:
        for session in batch:
            _record_session_error(report, session.path, exc)
    else:
        for session in batch:
            errors = [failed[id(r)] for r in session.records if id(r) in failed]
            if errors:
                _record_session_error(report, session.path, errors[0])
                landed.extend(_landed_of(session, failed))
                continue
            complete.append(session)
            landed.extend(session.survivors)
            paired.extend(session.survivors)
            discards.extend(session.discards)
        writes.memory_sessions.update(c.session_id for c in landed)
        report.sessions_with_memory = len(writes.memory_sessions)

    if dry_run:
        return
    _advance(
        registry,
        report,
        watermark,
        writes,
        complete=complete,
        landed=landed,
        paired=paired,
        discards=discards,
        distill_model_id=distill_model_id,
    )


def _sort_written_ids(
    registry: StoreRegistry, records: list[SyncRecord], writes: _SweepWrites
) -> None:
    """File each record's doc id as created or put again, before it is written.

    Read once per id, the first time the sweep hands it over, so an id this
    sweep created stays created when a later session writes it again. A row
    stored under the id already means the sweep is putting a pre-sweep capture
    again; a single pass would have judged later sessions against it, so it is
    not hidden (#1417). A read that raises files the id as created, which
    hides it, as every handed-over id was before.
    """
    doc_store = registry.knowledge.document_store
    for record in records:
        doc_id = record.doc_id
        if doc_id in writes.created_doc_ids or doc_id in writes.reput_doc_ids:
            continue
        try:
            stored = doc_store.get(doc_id) is not None
        except Exception as exc:
            logger.warning(
                "capture_written_id_unread",
                doc_id=doc_id,
                error_type=type(exc).__name__,
            )
            stored = False
        (writes.reput_doc_ids if stored else writes.created_doc_ids).add(doc_id)


def _advance(
    registry: StoreRegistry,
    report: CaptureReport,
    watermark: WatermarkStore,
    writes: _SweepWrites,
    *,
    complete: list[_PendingSession],
    landed: list[CandidateMemory],
    paired: list[CandidateMemory],
    discards: list[CandidateMemory],
    distill_model_id: str,
) -> None:
    """The steps of a live :func:`_checkpoint` that rest on its write.

    Supersessions, then training pairs, then the cursor of every completed
    session that neither step errored, then the watermark file.
    """
    #: Completed sessions that a later step errored; they are not watermarked.
    errored: set[int] = set()

    def fail(session: _PendingSession, exc: Exception) -> None:
        if id(session) not in errored:
            errored.add(id(session))
            _record_session_error(report, session.path, exc)

    try:
        # After the write seam, never before it: a SUPERSEDE verdict is a
        # claim about two documents, and until the write has run the
        # successor does not exist — nor, for a candidate superseded by a
        # later candidate of the same session, does the target (#407). A
        # candidate's target is a document stored before the sweep or one of
        # its own session's, and a session is never split across batches.
        reconcile_pass.apply_supersessions(
            registry.knowledge.document_store,
            landed,
            report,
            vector_store=resolve_vector_store(registry),
            stamped=writes.superseded_doc_ids,
            withdrawn=writes.withdrawn_claims,
        )
    except Exception as exc:
        for session in complete:
            if any(c.supersedes_doc_id for c in session.survivors):
                fail(session, exc)
    try:
        _emit_training_pairs(registry, paired, discards, distill_model_id)
    except Exception as exc:
        for session in complete:
            fail(session, exc)
    for session in complete:
        if id(session) not in errored and session.stat is not None:
            watermark.record(session.path, stat=session.stat, progress=session.progress)
    watermark.save()


def _emit_training_pairs(
    registry: StoreRegistry,
    written: list[CandidateMemory],
    discarded: list[CandidateMemory],
    model_id: str,
) -> None:
    """Emit the sweep's distillation training pairs — **both** labels.

    A judged memory operation is a training example ``(input context,
    decision, downstream outcome)`` (#264). This emitter used to iterate the
    survivors alone and pass the string ``"keep"``, so its ``decision`` was
    constant *by construction*: 869 of 869 rows on the reference deployment,
    in what is the second-densest event type in the log. A label that can
    only take one value carries no discriminative signal, which made the
    largest judged arm worth nothing to the dataset it exists to accrue —
    the "measurement wired to a constant" shape this repo keeps producing.

    The negative class was never missing, only dropped: the judge's own
    ``durable`` / ``actionable`` verdict, counted at the gate and thrown
    away (15 over the 16 sweeps to 2026-09-12, against 620 writes).

    **Only the model's own rejections are emitted.** The other three ways a
    candidate dies are deliberately silent, because none of them is a
    judgement the model made:

    * the deterministic worthiness floor (:attr:`~trellis_workers.
      session_capture.gating.WorthinessOutcome.FAILED_FLOOR`) — this repo's
      rule about the *form* of the model's output, and a threshold that can
      move would retroactively relabel pairs already written;
    * the secret scan — a guardrail. Labelling it ``discard`` would teach a
      future judge that secret-bearing memories are unworthy, which is a
      policy wearing a verdict's clothes;
    * the injection guard — same shape: it caught adversarial *transcript*
      text, not the model's opinion of a memory.

    Called only from ``run_capture``'s ``if not dry_run:`` block, so a dry
    run stays audit-silent: a ``keep`` pair asserts a document exists, and a
    dry run writes none.
    """
    doc_store = registry.knowledge.document_store
    for candidate in written:
        # Only emit for a memory that actually landed in the store.
        if doc_store.get(candidate.doc_id) is None:
            continue
        distill.emit_distillation_judged(
            registry.operational.event_log,
            candidate=candidate,
            decision=distill.DECISION_KEEP,
            model_id=model_id,
        )
    for candidate in discarded:
        # No store check to make: the judgement is that nothing should be
        # written, and the pair is subject-referenced to the session rather
        # than to a document that by definition does not exist.
        distill.emit_distillation_judged(
            registry.operational.event_log,
            candidate=candidate,
            decision=distill.DECISION_DISCARD,
            model_id=model_id,
        )
