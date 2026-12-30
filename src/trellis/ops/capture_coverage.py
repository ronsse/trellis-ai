"""Capture coverage — what fraction of eligible sessions produced a memory.

#332 fixed a reader rule that was discarding 61% of transcripts. Nothing
measured that, so it was found by reading code rather than by an alarm, and
the next regression of the same family would be equally invisible. #255 is
the cautionary case: session auto-capture shipped in July and did not write a
single memory until August — blocked turn ordering, a context-window coupling
that made the local judge fabricate, and ``non_derivable=False`` on 9 of 9
candidates so the worthiness gate rejected everything. It reported success
throughout, because the only thing anyone could observe was that the sweep
exited zero.

This module is the instrument those two failures needed. Three commitments
shape it.

**A ratio is never reported without the population it came from.** Every
rate carries its ``n``, and a rate below :data:`MIN_ELIGIBLE_SESSIONS` is
``None`` with a ``suppressed_reason`` naming why — the
:mod:`trellis.retrieve.pack_value` posture. A single session producing
nothing is not a 0%-coverage system.

**Absence of data is reported as absence, never as zero.** This is the whole
design. A coverage number that reads 0.0 when the metric has never been
deployed, when the sweep has stopped running, and when the sweep runs but
adjudicates nothing is a metric that cannot do its job — those three call for
completely different fixes (ship it / restart it / debug the pipeline), and
collapsing them into one low number is how a missing deployment gets filed as
a code defect. :class:`CaptureCoverageReport.state` separates them, and it is
earned from evidence in the log rather than asserted:

===============  ===========================================================
``state``        What the log showed
===============  ===========================================================
``unobserved``   No sweep has *ever* reported, inside the window or before
                 it. Either the emitting code is not deployed on whatever
                 writes to this store, or no sweep has run at all. **No
                 ratio is reported.**
``stale``        Sweeps reported before the window but none inside it. The
                 pipeline existed and stopped. ``last_sweep_at`` says when.
``degraded``     Sweeps ran inside the window and adjudicated nothing —
                 every session was skipped, sampled out, or lost to an
                 unreachable judge. ``degraded_reason`` names the stage.
                 Also set when the **most recent** sweep shows a judge
                 outage (``judge_outage``; see :func:`_judge_outage`), even
                 though earlier sweeps in the window judged sessions:
                 the rate is still reported for the window, but it describes
                 a pipeline that is not running any more.
``measured``     Sweeps ran and adjudicated sessions. The ratio means what
                 it says.
===============  ===========================================================

Deliberately **not** keyed on ``write_provenance``. That is the obvious way
to answer "is the current build deployed", and on this deployment it is a
trap: ``hatch-vcs`` stamps at install time, so the host's editable install
brands every write with a specific, confident, *wrong* commit
(`#348 <https://github.com/ronsse/trellis-ai/issues/348>`_), and the capture
sweep is a host-run worker. A liveness signal built on a known-false input
would be worse than none. The evidence used here is the sweep's own report —
a thing that either exists or does not.

**The denominator is the pipeline's own eligibility rule, not a new one.**
Eligible means *triggered*: parsed, passed
:func:`~trellis_workers.session_capture.gating.should_distill`, and handed to
a reachable judge. Inventing a fresh notion of "a session that should have
produced a memory" is precisely how a metric ends up wired to a constant, so
this reuses the deployed deterministic gate and reports the stages it drops
sessions at rather than second-guessing them.

Two populations are deliberately outside the denominator, because neither
ever had a chance to produce anything: sessions **sampled out** (a cost
decision — including them would cap coverage at ``1/sample_denominator`` and
make the metric move when the operator turns a knob) and sessions lost to an
**unreachable judge** (left un-watermarked for retry). Both are still
reported, as counts, in :class:`CaptureFunnel`.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel
from trellis.stores.base.event_log import (
    DEFAULT_SCAN_LIMIT,
    EventLog,
    EventType,
    ScanCoverage,
    merge_coverage,
    scan_events,
)

logger = structlog.get_logger(__name__)

#: Source string the capture worker stamps on everything it emits.
CAPTURE_SOURCE = "worker:session-capture"

#: Below this many eligible sessions the rate is suppressed rather than
#: reported. Matches :data:`trellis.retrieve.pack_value.MIN_ATTRIBUTED_PACKS`
#: and ``write_health._MIN_ATTEMPTS_FOR_RATE`` — one deployment, one idea of
#: what counts as too thin to divide.
MIN_ELIGIBLE_SESSIONS = 5

#: Reason slug when the eligible population is below the minimum.
SUPPRESSED_THIN_SAMPLE = "below_min_eligible_sessions"
#: Reason slug when no sweep has ever reported.
SUPPRESSED_UNOBSERVED = "no_capture_sweep_observed"
#: Reason slug when sweeps exist but none landed in the window.
SUPPRESSED_STALE = "no_capture_sweep_in_window"
#: Reason slug when sweeps ran but adjudicated no sessions at all.
SUPPRESSED_DEGRADED = "no_eligible_sessions_adjudicated"

#: How far back to look for *any* sweep when the window holds none. Only
#: distinguishes "never ran" from "stopped running", so it is generous.
UNOBSERVED_LOOKBACK_DAYS = 365

#: Per-event-type read cap, applied through
#: :func:`~trellis.stores.base.event_log.scan_events` so the newest events
#: survive it and a capped report says so (#374). ``last_sweep_at`` is the
#: field that cared most: under the old ascending default a truncated read
#: made it the newest sweep *of the oldest slice*, which is a plausible
#: timestamp for a pipeline that has since stopped — the exact reading
#: this module exists to distinguish.
_DEFAULT_EVENT_LIMIT = DEFAULT_SCAN_LIMIT


class CaptureFunnel(TrellisModel):
    """Where sessions went, summed over every sweep in the window.

    Sums, not averages: sweeps overlap (a session skipped by the watermark
    today was adjudicated on an earlier one), so only the drop *stages* are
    meaningfully additive. ``sessions_seen`` in particular is dominated by
    watermark skips and is **not** a coverage denominator — read it as sweep
    volume.
    """

    sweeps: int = 0
    sessions_seen: int = 0
    sessions_skipped_watermark: int = 0
    sessions_skipped_ephemeral: int = 0
    sessions_parsed: int = 0
    #: Parsed to zero natural-language turns. The #332 detector: a reader
    #: regression lands here, and used to land in ``sessions_sampled_out``
    #: where it looked like a sampling decision.
    sessions_skipped_empty: int = 0
    sessions_sampled_out: int = 0
    sessions_triggered: int = 0
    sessions_judge_unavailable: int = 0
    #: ``sessions_judge_unavailable`` by failure reason (``billing``,
    #: ``auth``, ``rate_limited``, ...). Sweeps that predate the per-reason
    #: counts add nothing here, so over a mixed window this sums to less than
    #: ``sessions_judge_unavailable``.
    sessions_judge_unavailable_by_reason: dict[str, int] = Field(default_factory=dict)
    sessions_judge_malformed: int = 0
    #: The part of ``sessions_judge_malformed`` from sessions with recorded
    #: progress (an incremental or reset re-judgement): not watermarked, so the
    #: next sweep asks again, until the retry limit moves the cursor. The rest
    #: of a sweep's malformed replies came from full judgements (no recorded
    #: progress), judged empty and watermarked unless the sweep errored the
    #: session. Summed per sweep as ``min(on_rejudge, malformed)``, so a corrupt
    #: payload cannot split more than it counted. Sweeps that predate the
    #: counter add nothing here; their malformed replies are counted in
    #: ``sessions_judge_malformed_unsplit``.
    sessions_judge_malformed_on_rejudge: int = 0
    #: The part of ``sessions_judge_malformed`` from sweeps whose payload
    #: carries no integer ``sessions_judge_malformed_on_rejudge``, so whether
    #: they were full judgements or re-judgements is not recorded.
    sessions_judge_malformed_unsplit: int = 0
    #: Malformed re-judgements that hit the retry limit, so the sweep moved
    #: their cursor and they are not asked again until their file changes.
    #: Clamped per sweep to that sweep's re-judge count (or, for a sweep
    #: without one, its malformed count). Reads 0 for sweeps that predate it.
    sessions_judge_malformed_gave_up: int = 0
    #: Sessions that raised mid-sweep and were left un-watermarked for
    #: retry. Reads 0 for sweeps that predate the counter.
    sessions_errored: int = 0
    #: Sessions kept off the distillation route because a pack they were served
    #: named a document labelled above ``internal`` (``egress_withheld``) and the
    #: route is not declared local, and the sessions kept off it because a store
    #: could not answer (``egress_unreadable``, a fault). Neither is a sampling
    #: decision nor a judge outage, and neither reaches ``sessions_triggered``.
    #: Read 0 for sweeps that predate the counters.
    sessions_skipped_egress_withheld: int = 0
    sessions_skipped_egress_unreadable: int = 0
    sessions_with_memory: int = 0
    memories_written: int = 0
    #: Memories the sweeps reported writing under a label inherited from what
    #: their session was served (#1236), in total and per level. These count
    #: stamped writes in the window (a flow), not rows now in the store. They
    #: read 0 and empty for sweeps written by a build before #1236, so
    #: ``sweeps_reporting_label_inheritance`` counts the live sweeps whose
    #: payload carries the counter: a zero from an older build can then be
    #: told from a true zero.
    memories_label_inherited: int = 0
    memories_label_inherited_by_level: dict[str, int] = Field(default_factory=dict)
    sweeps_reporting_label_inheritance: int = 0
    candidates_distilled: int = 0
    #: Total worthiness-gate rejections, and it stays the total so a window
    #: spanning the 2026-09-12 split still means one thing.
    candidates_rejected_worthiness: int = 0
    #: The judge's own verdict (``durable`` / ``actionable`` False) — the
    #: negative class of the #264 distillation training pairs, which used to
    #: be counted only in aggregate and is now emitted as a ``discard``.
    #:
    #: **Reads 0 for sweeps that predate the split**, because a sweep payload
    #: written before it carries no such key and
    #: :func:`_funnel_from_events` sums what it finds. So over a mixed window
    #: ``candidates_rejected_worthiness`` exceeds the two parts below; do not
    #: read the shortfall as deterministic rejections.
    candidates_rejected_judged_unworthy: int = 0
    #: Trellis's deterministic floor on the model's output form (no evidence,
    #: or under ``MIN_MEMORY_CHARS``). Same pre-split caveat as above.
    candidates_rejected_floor: int = 0
    candidates_rejected_injection: int = 0
    candidates_blocked_scan: int = 0
    #: Supersede claims the sweeps refused because the target was no longer
    #: current (already superseded by another capture, archived, deprecated
    #: or deleted). A claim refused as it is applied is withdrawn under
    #: ``stale_recheck``; a re-put capture's stored claim declined at
    #: adjudication stays on its row and every sweep that re-puts the row
    #: counts it again, so this sums per-sweep refusals, not distinct claims.
    #: An overtaken verdict, not a store fault. Reads 0 for sweeps that
    #: predate the counter (#1437, #1457).
    supersessions_refused: int = 0


class CaptureCoverageReport(TrellisModel):
    """Coverage of session capture over one window, with its provenance."""

    window_days: int
    #: ``unobserved`` | ``stale`` | ``degraded`` | ``measured``. See the
    #: module docstring — these are four different problems, not four
    #: shades of one number.
    state: str = "unobserved"
    #: Sessions the pipeline adjudicated: parsed, past ``should_distill``,
    #: judge reachable. The denominator.
    eligible_sessions: int = 0
    #: Of those, the ones that yielded at least one memory past every gate.
    sessions_with_memory: int = 0
    #: ``sessions_with_memory / eligible_sessions``. ``None`` — never 0.0 —
    #: whenever the population cannot support a rate.
    capture_rate: float | None = None
    #: Why :attr:`capture_rate` is ``None``, when it is.
    suppressed_reason: str = ""
    #: Which funnel stage consumed everything, when ``state="degraded"``.
    degraded_reason: str = ""
    #: The most recent non-dry-run sweep shows a judge outage: it could not
    #: judge at least one session and judged none (none triggered, none
    #: malformed; for a single unjudged session only when the cause is
    #: ``billing`` or ``auth``), or some were judged but the dominant failure cause is
    #: ``billing`` or ``auth``, which retrying does not fix. Sets
    #: ``state="degraded"``. Any other failure does not; it is reported in
    #: ``notes`` and the funnel.
    judge_outage: bool = False
    #: The largest entry of that sweep's per-reason counts (``billing``,
    #: ``auth``, ...); ``None`` when the sweep predates them or no outage.
    judge_outage_cause: str | None = None
    #: Most recent sweep in the window, or the most recent one found at all
    #: when the window holds none.
    last_sweep_at: datetime | None = None
    funnel: CaptureFunnel = Field(default_factory=CaptureFunnel)
    #: Distinct sessions observed writing a memory in the window, derived
    #: independently from ``MEMORY_STORED`` metadata rather than from the
    #: sweep's self-report. A cross-check: the two count different things
    #: (this one sees only sessions whose memory was *newly stored*, and it
    #: keeps working on a deployment whose sweeps predate the funnel event),
    #: so they are reported side by side instead of one overwriting the
    #: other. A large, persistent gap means the sweep's arithmetic and the
    #: write path disagree.
    sessions_with_stored_memory: int = 0
    dry_run_sweeps_excluded: int = 0
    #: Coverage of the EventLog reads behind this report (#374).
    scan: ScanCoverage = Field(default_factory=ScanCoverage)
    notes: list[str] = Field(default_factory=list)


def _funnel_from_events(events: list[Any]) -> tuple[CaptureFunnel, int]:
    """Sum sweep payloads into a funnel; also count dry runs skipped."""
    funnel = CaptureFunnel()
    dry_runs = 0
    # The map and the reporting count are not payload integers; summing them
    # here would add an int to a dict when a payload carries one.
    fields = set(CaptureFunnel.model_fields) - {
        "sweeps",
        "sweeps_reporting_label_inheritance",
        "memories_label_inherited_by_level",
        "sessions_judge_unavailable_by_reason",
        "sessions_judge_malformed_unsplit",
        "sessions_judge_malformed_on_rejudge",
        "sessions_judge_malformed_gave_up",
    }
    for event in events:
        payload = event.payload or {}
        if payload.get("dry_run"):
            # A dry run plans the sweep without writing, so its
            # ``sessions_with_memory`` is structurally zero. Folding it in
            # would drag coverage down in proportion to how often an
            # operator debugs the sweep.
            dry_runs += 1
            continue
        funnel.sweeps += 1
        for name in fields:
            value = payload.get(name)
            if isinstance(value, int) and not isinstance(value, bool):
                setattr(funnel, name, getattr(funnel, name) + value)
        if "memories_label_inherited" in payload:
            funnel.sweeps_reporting_label_inheritance += 1
        by_level = payload.get("memories_label_inherited_by_level")
        if isinstance(by_level, Mapping):
            totals = funnel.memories_label_inherited_by_level
            for level, count in by_level.items():
                if (
                    isinstance(level, str)
                    and isinstance(count, int)
                    and not isinstance(count, bool)
                ):
                    totals[level] = totals.get(level, 0) + count
        _add_counts(
            funnel.sessions_judge_unavailable_by_reason,
            payload.get("sessions_judge_unavailable_by_reason"),
        )
        _add_malformed_split(funnel, payload)
    return funnel, dry_runs


def _add_malformed_split(funnel: CaptureFunnel, payload: Mapping[str, Any]) -> None:
    """Add one sweep's malformed replies to the funnel's per-path parts.

    Each part is clamped to the sweep's own malformed count, so a corrupt
    payload cannot make the note's parts add up to more than its total.
    """
    malformed = max(_payload_int(payload, "sessions_judge_malformed"), 0)
    rejudge = payload.get("sessions_judge_malformed_on_rejudge")
    if isinstance(rejudge, int) and not isinstance(rejudge, bool):
        bound = min(max(rejudge, 0), malformed)
        funnel.sessions_judge_malformed_on_rejudge += bound
    else:
        bound = malformed
        funnel.sessions_judge_malformed_unsplit += malformed
    gave_up = max(_payload_int(payload, "sessions_judge_malformed_gave_up"), 0)
    funnel.sessions_judge_malformed_gave_up += min(gave_up, bound)


def _add_counts(totals: dict[str, int], counts: object) -> None:
    """Add a payload's ``{label: int}`` map into ``totals``, skipping junk."""
    if not isinstance(counts, Mapping):
        return
    for label, count in counts.items():
        if (
            isinstance(label, str)
            and isinstance(count, int)
            and not isinstance(count, bool)
        ):
            totals[label] = totals.get(label, 0) + count


def _payload_int(payload: Mapping[str, Any], key: str) -> int:
    value = payload.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    return 0


def _dominant_cause(payload: Mapping[str, Any]) -> tuple[str, int] | None:
    """The largest per-reason count in one sweep payload.

    A tie goes to a persistent cause (:data:`_PERSISTENT_CAUSES`), so one
    billing failure beside one ``bad_request`` warns exactly as it does beside
    one ``timeout``; the name breaks any remaining tie.
    """
    counts: dict[str, int] = {}
    _add_counts(counts, payload.get("sessions_judge_unavailable_by_reason"))
    counts = {label: n for label, n in counts.items() if n > 0}
    if not counts:
        return None
    return min(
        counts.items(),
        key=lambda kv: (-kv[1], kv[0] not in _PERSISTENT_CAUSES, kv[0]),
    )


def _answered(payload: Mapping[str, Any]) -> tuple[int, bool]:
    """``(sessions the judge answered, whether that count is exact)``.

    A full judgement's (no recorded progress) malformed reply is counted in
    both ``sessions_triggered`` and ``sessions_judge_malformed``; a malformed reply
    on a session judged before is counted only in the latter, and also in
    ``sessions_judge_malformed_on_rejudge``. Answered is triggered plus that
    rejudge count. A sweep from before the rejudge count is exact only when
    one of the two counts is zero; otherwise the larger is a lower bound.
    """
    triggered = _payload_int(payload, "sessions_triggered")
    malformed = _payload_int(payload, "sessions_judge_malformed")
    rejudge = payload.get("sessions_judge_malformed_on_rejudge")
    if isinstance(rejudge, int) and not isinstance(rejudge, bool):
        return triggered + rejudge, True
    if triggered == 0 or malformed == 0:
        return triggered + malformed, True
    return max(triggered, malformed), False


#: What to check first, per dominant judge failure reason.
_OUTAGE_HINTS: dict[str, str] = {
    "billing": "check the judge provider account's credit balance or quota",
    "auth": "check the judge's API key",
    "rate_limited": "the provider is rate-limiting the judge",
    "overloaded": "the provider reported itself overloaded",
    "bad_request": "the provider rejected the request as malformed",
    "server_error": "the provider returned server errors",
    "timeout": "judge calls timed out",
    "connection": "the judge endpoint could not be reached",
    "no_client": "no distillation judge is configured",
    "prompt_too_large": "every prompt exceeded the judge's declared window",
}


#: Judge failure causes that retrying does not fix: a spent balance or quota,
#: and a rejected key. Every other cause (a timeout, a rate limit, an
#: overloaded or unreachable endpoint) can clear by the next sweep.
_PERSISTENT_CAUSES: frozenset[str] = frozenset({"billing", "auth"})


def _judge_outage(events: list[Any]) -> tuple[str, str | None] | None:
    """``(degraded_reason, cause)`` when the newest live sweep shows a judge outage.

    Two shapes count, both read from the newest live sweep alone:

    * **Total**: the sweep could not judge at least one session
      (``sessions_judge_unavailable``, which includes ``no_client`` and
      ``prompt_too_large`` sessions that never reached the judge) and judged
      none (no session triggered or answered malformed). When it could not
      judge exactly one session and judged none, that counts only when the
      cause is persistent (``billing`` / ``auth``): a single timeout clears
      on the next sweep's retry, and the unjudged session stays
      un-watermarked, so a cause that does persist meets a second session as
      soon as one more arrives.
    * **Partial**: some sessions were judged, but the dominant failure cause
      is persistent. Neither fixes itself, so waiting a sweep for the total
      outage only reports it late.

    ``None`` otherwise: a partial outage with a transient dominant cause, a
    sweep with no unjudged session (``sessions_judge_unavailable == 0``), and
    no live sweep in ``events``.
    """
    live = [e for e in events if not (e.payload or {}).get("dry_run")]
    if not live:
        return None
    newest = max(live, key=lambda e: e.occurred_at)
    payload = newest.payload or {}
    unavailable = _payload_int(payload, "sessions_judge_unavailable")
    if unavailable == 0:
        return None
    # Zero exactly when the judge answered nothing; for the counts printed
    # below see :func:`_answered`, since a malformed reply can be in both.
    judged = _payload_int(payload, "sessions_triggered") + _payload_int(
        payload, "sessions_judge_malformed"
    )
    dominant = _dominant_cause(payload)
    persistent = dominant is not None and dominant[0] in _PERSISTENT_CAUSES
    if not persistent and (judged or unavailable == 1):
        return None
    if dominant is None:
        cause = None
        cause_clause = (
            "cause not recorded (the sweep predates per-reason judge failure counts)"
        )
    else:
        cause, count = dominant
        hint = _OUTAGE_HINTS.get(cause)
        cause_clause = f"dominant cause: {cause}, {count} of {unavailable}" + (
            f" — {hint}" if hint else ""
        )
    answered, exact = _answered(payload)
    at_least = "" if exact else "at least "
    # Not "sent": a ``no_client`` or ``prompt_too_large`` session is counted
    # in ``sessions_judge_unavailable`` but never reached the judge.
    when = f"({_as_utc(newest.occurred_at):%Y-%m-%d %H:%M} UTC)"
    if persistent:
        retry_clause = (
            f"A {cause} failure does not clear on retry, so the failed sessions "
            "stay un-watermarked and the next sweep will fail them again until "
            "it is fixed"
        )
    else:
        retry_clause = (
            "The sessions stay un-watermarked and are retried on the next sweep"
        )
    if judged:
        reason = (
            f"judge outage: the most recent capture sweep {when} could not "
            f"judge {unavailable} of {at_least}{unavailable + answered} "
            f"session(s), while {at_least}{answered} were answered; "
            f"{cause_clause}. {retry_clause}"
        )
    else:
        reason = (
            f"judge outage: the most recent capture sweep {when} could not "
            f"judge any of its {unavailable} session(s), so nothing was judged "
            f"or captured; {cause_clause}. {retry_clause}"
        )
    return reason, cause


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _egress_reason(funnel: CaptureFunnel) -> str | None:
    """The reason sessions were kept off the distillation route, if any were."""
    if funnel.sessions_skipped_egress_unreadable > 0:
        return (
            f"{funnel.sessions_skipped_egress_unreadable} of "
            f"{funnel.sessions_parsed} parsed session(s) were kept off the "
            "distillation route because a store could not be asked whether "
            "what they were served may leave the host; nothing was captured "
            "from them, and this is a fault, not a label"
        )
    if funnel.sessions_skipped_egress_withheld > 0:
        return (
            f"{funnel.sessions_skipped_egress_withheld} of "
            f"{funnel.sessions_parsed} parsed session(s) were not distilled "
            "because they were served a document labelled above internal and "
            "the session_capture route is not declared local (egress_withheld); "
            "declare the route local or accept that these sessions are not captured"
        )
    return None


def _degraded_reason(funnel: CaptureFunnel) -> str:
    """Name the stage that consumed every session, worst-first."""
    if funnel.sessions_judge_unavailable > 0:
        return (
            f"{funnel.sessions_judge_unavailable} session(s) left unjudged — "
            "the distillation judge was unreachable, so nothing could be "
            "captured; check the llm: block and the local model endpoint"
        )
    egress = _egress_reason(funnel)
    if egress is not None:
        return egress
    if funnel.sessions_skipped_empty > 0:
        return (
            f"{funnel.sessions_skipped_empty} session(s) parsed to zero "
            "natural-language turns — a reader-side regression looks exactly "
            "like this (#332), and it is not a sampling decision"
        )
    if funnel.sessions_sampled_out > 0:
        return (
            f"all {funnel.sessions_sampled_out} parsed session(s) were "
            "sampled out — raise TRELLIS_CAPTURE_SAMPLE_DENOMINATOR's "
            "selectivity or accept that this window says nothing"
        )
    if funnel.sessions_parsed == 0 and funnel.sessions_seen > 0:
        return (
            f"{funnel.sessions_seen} transcript(s) seen but none parsed — "
            f"{funnel.sessions_skipped_watermark} were watermark-skipped and "
            f"{funnel.sessions_skipped_ephemeral} ran in ephemeral projects"
        )
    return "sweeps ran but adjudicated no sessions"


def _sessions_with_stored_memory(
    event_log: EventLog, *, since: datetime, limit: int
) -> tuple[int, ScanCoverage]:
    """Distinct capture ``session_id``s seen in ``MEMORY_STORED``.

    Derived from the write path rather than the sweep's own report, so it
    remains available on a deployment whose sweeps predate
    ``CAPTURE_SWEEP_COMPLETED`` — and disagrees loudly if the two ever drift.
    """
    session_ids: set[str] = set()
    scan = scan_events(
        event_log, event_type=EventType.MEMORY_STORED, since=since, limit=limit
    )
    for event in scan.events:
        if event.source != CAPTURE_SOURCE:
            continue
        metadata = (event.payload or {}).get("metadata")
        if not isinstance(metadata, dict):
            continue
        session_id = metadata.get("session_id")
        if isinstance(session_id, str) and session_id:
            session_ids.add(session_id)
    return len(session_ids), scan.coverage


def _record_judge_outage(
    report: CaptureCoverageReport, funnel: CaptureFunnel, events: list[Any]
) -> tuple[str, str | None] | None:
    """Flag a current judge outage on *report*, or note a partial one.

    A failure that is not an outage (see :func:`_judge_outage`) stays a
    note: those sessions are retried on the next sweep, and a warn for one
    timed-out call in forty is one nobody reads twice.
    """
    outage = _judge_outage(events)
    if outage is not None:
        report.judge_outage = True
        report.judge_outage_cause = outage[1]
    elif funnel.sessions_judge_unavailable_by_reason:
        by_reason = ", ".join(
            f"{label} {count}"
            for label, count in sorted(
                funnel.sessions_judge_unavailable_by_reason.items(),
                key=lambda kv: (-kv[1], kv[0]),
            )
        )
        report.notes.append(
            f"{funnel.sessions_judge_unavailable} session(s) in the window were "
            f"left unjudged by a failed judge call ({by_reason}); the most "
            "recent sweep is not reported as an outage, because its failures, "
            "if any, were not mostly billing or auth and it either had other "
            "sessions answered or lost only one"
        )
    return outage


def _malformed_note(funnel: CaptureFunnel) -> str:
    """Say what became of the window's malformed judge replies, per path.

    A full judgement's malformed reply (no recorded progress) is judged empty
    and watermarked at the sweep's checkpoint, unless the sweep errored the
    session (``sessions_errored``); a re-judgement's is not watermarked, and
    the next sweep asks again until the retry limit moves the cursor. A sweep
    from before ``sessions_judge_malformed_on_rejudge`` did not record which
    path its replies took, so for those nothing is said about the watermark.
    The parts read full, re-judge, unsplit, then the retry-limit subset.
    """
    rejudge = funnel.sessions_judge_malformed_on_rejudge
    unsplit = funnel.sessions_judge_malformed_unsplit
    full = max(funnel.sessions_judge_malformed - rejudge - unsplit, 0)
    parts: list[str] = []
    if full > 0:
        parts.append(
            f"{full} on a full judgement (no recorded progress) were judged "
            "empty and watermarked, unless the sweep errored the session"
        )
    if rejudge > 0:
        parts.append(
            f"{rejudge} on a re-judgement (recorded progress) were not "
            "watermarked, so the next sweep asks again"
        )
    if unsplit > 0:
        parts.append(
            f"{unsplit} came from sweeps that predate the full/re-judgement split"
        )
    if funnel.sessions_judge_malformed_gave_up > 0:
        parts.append(
            f"{funnel.sessions_judge_malformed_gave_up} of the re-judged (or "
            "pre-split) replies hit the retry limit; their cursor was recorded "
            "and they are not asked again until their file changes"
        )
    return (
        f"{funnel.sessions_judge_malformed} malformed distillation "
        f"response(s): {'; '.join(parts)}; inspect distill_response_malformed "
        "warnings"
    )


def _append_funnel_notes(report: CaptureCoverageReport, funnel: CaptureFunnel) -> None:
    """Notes for funnel stages that lose or defer sessions without degrading."""
    if funnel.sessions_judge_malformed > 0:
        report.notes.append(_malformed_note(funnel))
    if funnel.sessions_errored > 0:
        report.notes.append(
            f"{funnel.sessions_errored} session(s) raised mid-sweep and were "
            "left un-watermarked for retry; inspect capture_session_failed "
            "warnings in the capture run log"
        )

    if funnel.sessions_skipped_egress_withheld > 0:
        report.notes.append(
            f"{funnel.sessions_skipped_egress_withheld} session(s) were not "
            "distilled because they were served a document labelled above "
            "internal and the session_capture route is not declared local "
            "(egress_withheld); they stay un-watermarked and are retried"
        )
    if funnel.sessions_skipped_egress_unreadable > 0:
        report.notes.append(
            f"{funnel.sessions_skipped_egress_unreadable} session(s) were kept "
            "off the distillation route because a store could not be asked "
            "whether what they were served may leave the host "
            "(egress_unreadable); inspect capture_session_egress_unreadable "
            "warnings in the capture run log"
        )


def summarize_capture_coverage(
    event_log: EventLog,
    *,
    days: int = 7,
    limit: int = _DEFAULT_EVENT_LIMIT,
) -> CaptureCoverageReport:
    """Coverage of session capture over the trailing *days*.

    Never raises on an empty or unwired log: absence resolves to
    ``state="unobserved"`` with no rate, which is the honest reading and the
    one that keeps a missing deployment from being filed as a code defect.
    """
    now = datetime.now(tz=UTC)
    since = now - timedelta(days=days)
    report = CaptureCoverageReport(window_days=days)

    sweep_scan = scan_events(
        event_log,
        event_type=EventType.CAPTURE_SWEEP_COMPLETED,
        since=since,
        limit=limit,
    )
    events = sweep_scan.events
    stored_sessions, stored_coverage = _sessions_with_stored_memory(
        event_log, since=since, limit=limit
    )
    report.sessions_with_stored_memory = stored_sessions
    report.scan = merge_coverage(sweep_scan.coverage, stored_coverage)
    if report.scan.truncated and report.scan.note:
        report.notes.append(report.scan.note)

    if not events:
        earlier_scan = scan_events(
            event_log,
            event_type=EventType.CAPTURE_SWEEP_COMPLETED,
            since=now - timedelta(days=UNOBSERVED_LOOKBACK_DAYS),
            limit=limit,
        )
        earlier = earlier_scan.events
        if earlier:
            report.state = "stale"
            report.suppressed_reason = SUPPRESSED_STALE
            report.last_sweep_at = max(e.occurred_at for e in earlier)
            report.notes.append(
                f"no capture sweep reported in the last {days} day(s); the "
                f"most recent was {report.last_sweep_at:%Y-%m-%d %H:%M} UTC — "
                "the pipeline ran and stopped"
            )
        else:
            report.state = "unobserved"
            report.suppressed_reason = SUPPRESSED_UNOBSERVED
            report.notes.append(
                "no capture sweep has ever reported to this event log. Either "
                "session capture is not deployed against this store, or the "
                "build running it predates capture.sweep_completed — this is "
                "not a coverage of zero, it is an absence of measurement"
            )
        if report.sessions_with_stored_memory:
            report.notes.append(
                f"{report.sessions_with_stored_memory} session(s) did store a "
                "captured memory in this window, so capture is running "
                "somewhere — only its funnel is unreported"
            )
        return report

    funnel, dry_runs = _funnel_from_events(events)
    outage = _record_judge_outage(report, funnel, events)
    report.funnel = funnel
    report.dry_run_sweeps_excluded = dry_runs
    report.last_sweep_at = max(e.occurred_at for e in events)
    report.eligible_sessions = funnel.sessions_triggered
    report.sessions_with_memory = funnel.sessions_with_memory
    _append_funnel_notes(report, funnel)

    if funnel.sessions_triggered == 0:
        report.state = "degraded"
        report.suppressed_reason = SUPPRESSED_DEGRADED
        report.degraded_reason = (
            outage[0] if outage is not None else _degraded_reason(funnel)
        )
        return report

    if outage is not None:
        # Earlier sweeps judged sessions, so the window's rate is real and
        # still reported, but the pipeline is down now: degraded, not measured.
        report.state = "degraded"
        report.degraded_reason = outage[0]
    else:
        report.state = "measured"
    if funnel.sessions_triggered < MIN_ELIGIBLE_SESSIONS:
        report.suppressed_reason = SUPPRESSED_THIN_SAMPLE
        report.notes.append(
            f"{funnel.sessions_triggered} eligible session(s) is below the "
            f"{MIN_ELIGIBLE_SESSIONS}-session minimum; counts are reported, "
            "the rate is not"
        )
        return report

    report.capture_rate = round(
        funnel.sessions_with_memory / funnel.sessions_triggered, 4
    )
    if funnel.sessions_skipped_empty > 0:
        report.notes.append(
            f"{funnel.sessions_skipped_empty} session(s) parsed to zero turns "
            "— outside the denominator by construction, and the shape a "
            "reader regression takes (#332). Watch it, not the rate"
        )
    return report


__all__ = [
    "CAPTURE_SOURCE",
    "MIN_ELIGIBLE_SESSIONS",
    "SUPPRESSED_DEGRADED",
    "SUPPRESSED_STALE",
    "SUPPRESSED_THIN_SAMPLE",
    "SUPPRESSED_UNOBSERVED",
    "CaptureCoverageReport",
    "CaptureFunnel",
    "summarize_capture_coverage",
]
