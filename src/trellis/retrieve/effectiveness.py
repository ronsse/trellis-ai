"""Context effectiveness analysis -- measures pack item success correlation.

Provides four entry points:

* :func:`analyze_effectiveness` — read-only analysis producing an
  :class:`EffectivenessReport` with ``noise_candidates``.
* :func:`run_effectiveness_feedback` — full loop: analyse **then** apply
  noise tags via :func:`~trellis.classify.feedback.apply_noise_tags`.
* :func:`analyze_advisory_effectiveness` — read-only analysis measuring
  how advisories correlate with pack outcomes.
* :func:`run_advisory_fitness_loop` — full loop: analyse advisory
  effectiveness **then** adjust confidence and suppress weak advisories.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import Field

from trellis.classify.demotion_gate import (
    DemotionEvidence,
    NoiseDemotionScreen,
    resolve_citation_scope,
    resolve_demotion_thresholds,
    screen_noise_candidates,
)
from trellis.classify.domain_resolution import normalise_domain
from trellis.core.base import TrellisModel
from trellis.core.pack_holdout import drop_holdout
from trellis.feedback.attribution import event_pack_id
from trellis.feedback.models import SUCCESS_RATING_THRESHOLD
from trellis.learning.pack_observations import join_pack_feedback
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.schemas.advisory import DriftPattern
from trellis.schemas.parameters import ParameterScope
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.document import DocumentStore
from trellis.stores.base.event_log import (
    DEFAULT_SCAN_LIMIT,
    EventLog,
    EventType,
    scan_events,
)

if TYPE_CHECKING:
    from trellis.ops.registry import ParameterRegistry
    from trellis.stores.base.vector import VectorStore

logger = structlog.get_logger(__name__)

# Thresholds for classification.  Still the canonical defaults — the
# ``registry`` parameter on each function can override them per scope.
# The success threshold is shared with the write side (feedback surfaces
# derive ``success`` from ``rating`` with the same value) so read and
# write cannot drift apart on what a 0.5 means.
_SUCCESS_RATING_THRESHOLD = SUCCESS_RATING_THRESHOLD
_NOISE_RATE_THRESHOLD = 0.3

# Advisory fitness thresholds
_ADVISORY_MIN_PRESENTATIONS = 3
_ADVISORY_SUPPRESS_CONFIDENCE = 0.1
_CONFIDENCE_BLEND_WEIGHT = 0.3  # how much observed fitness influences confidence
#: Hysteresis margin: a suppressed advisory's confidence must climb
#: above ``suppress_below + _RESTORE_HYSTERESIS`` before auto-restore
#: fires. Prevents flapping around the threshold when sample counts
#: are low.
_RESTORE_HYSTERESIS = 0.05

# --- Drift detection (Gap 2.4) ---------------------------------------
#
# Smoothed confidence updates (``_CONFIDENCE_BLEND_WEIGHT = 0.3``) mask
# regime shifts. These constants parametrise a stateless, windowed
# comparison between the full analysis window and a shorter "recent"
# sub-window — any advisory whose recent outcomes diverge materially
# from its full-window baseline gets flagged via
# ``ADVISORY_DRIFT_DETECTED`` so an operator can review before the
# gradual confidence update absorbs the shift.
#
# The default recent window (7d against a 30d full window) is wide
# enough to suppress single-day noise, narrow enough to catch a task-mix
# regime change.
_DEFAULT_DRIFT_WINDOW_DAYS = 7
#: Minimum presentations inside the recent window before an advisory
#: can be flagged. Gap 2.4 is explicitly NOT about sparse-data noise;
#: this floor prevents 1-sample drift alerts from flooding the signal.
_DRIFT_MIN_RECENT_PRESENTATIONS = 2
#: Absolute drop in success_rate (recent - full) that constitutes a
#: regime-shift decline. 0.25 is a deliberate coarse threshold — finer
#: tuning should wait for a design partner's operational signal.
_DRIFT_REGIME_SHIFT_THRESHOLD = 0.25
#: Minimum |recent_lift| for a sign-flip to count. Stops noise around
#: lift ≈ 0 from tripping the detector.
_DRIFT_LIFT_FLIP_MAGNITUDE = 0.1

# Component IDs used when resolving registry overrides.
_ITEMS_COMPONENT = "retrieve.effectiveness.items"
_ADVISORY_COMPONENT = "retrieve.effectiveness.advisory"


def _resolve_param(
    registry: ParameterRegistry | None,
    component_id: str,
    key: str,
    default: Any,
) -> Any:
    """Read ``key`` from ``registry`` for the given component, else ``default``."""
    if registry is None:
        return default
    return registry.get(ParameterScope(component_id=component_id), key, default)


def lift_vs_baseline(
    successes: int,
    presentations: int,
    total_successes: int,
    total_feedback: int,
) -> tuple[float, float, float]:
    """Compute ``(success_rate, baseline_rate, lift)`` for one advisory.

    ``baseline_rate`` is the success rate of packs *without* this
    advisory. When every pack in the window carried the advisory
    (``packs_without == 0``), we fall back to the overall window rate
    so downstream math still produces a meaningful number instead of
    dividing by zero — this single fallback is the authoritative
    zero-sample policy, and it is deliberately **not** ``0.0``: a
    baseline of zero would make ``lift`` equal ``success_rate``, i.e.
    the window's own success rate wearing a causal claim (#383).
    Falling back to the window rate yields ``lift == 0``, which is the
    honest reading of "no comparison arm was observed".

    Public, not module-private, because
    :class:`~trellis.retrieve.advisory_generator.AdvisoryGenerator` also
    defers to it. It carried a leading underscore while the generator
    duplicated a broken copy of this arithmetic inline; single-sourcing
    it is the fix for #383, so the name now says the audience is the
    package rather than the module.
    """
    rate = successes / presentations if presentations > 0 else 0.0
    packs_without = total_feedback - presentations
    success_without = total_successes - successes
    if packs_without > 0:
        baseline = success_without / packs_without
    elif total_feedback > 0:
        baseline = total_successes / total_feedback
    else:
        baseline = 0.0
    return rate, baseline, rate - baseline


def _score_items(
    *,
    pack_items: dict[str, list[str]],
    pack_feedback: dict[str, bool],
    pack_helpful: dict[str, set[str]],
    min_appearances: int,
    noise_threshold: float,
    pack_unhelpful: dict[str, set[str]] | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Aggregate per-item counts and produce ``(item_scores, noise_candidates)``.

    Extracted from :func:`analyze_effectiveness` so the entry point
    stays under the per-function complexity budget. ``pack_helpful`` is
    keyed only for packs whose feedback explicitly carried a
    ``helpful_item_ids`` payload — its emptiness across the corpus is
    what gates the back-compat fallback.
    """
    item_successes: dict[str, int] = defaultdict(int)
    item_failures: dict[str, int] = defaultdict(int)
    item_appearances: dict[str, int] = defaultdict(int)
    item_referenced: dict[str, int] = defaultdict(int)
    # Explicit negative citations. Not read by the noise *proposal* below —
    # they are the evidence the demotion gate screens the proposal against
    # (#336, ``trellis.classify.demotion_gate``).
    item_unhelpful: dict[str, int] = defaultdict(int)
    unhelpful_by_pack = pack_unhelpful or {}

    for pack_id, items in pack_items.items():
        if pack_id not in pack_feedback:
            continue
        success = pack_feedback[pack_id]
        helpful = pack_helpful.get(pack_id, set())
        unhelpful = unhelpful_by_pack.get(pack_id, set())
        for item_id in items:
            item_appearances[item_id] += 1
            if item_id in helpful:
                item_referenced[item_id] += 1
            if item_id in unhelpful:
                item_unhelpful[item_id] += 1
            if success:
                item_successes[item_id] += 1
            else:
                item_failures[item_id] += 1

    # ``usage_signal_present`` gates the new contrastive noise path.
    # When at least one item across the corpus was referenced, we trust
    # the agent's positive labels (helpful_item_ids) over the pack-level
    # rate. Otherwise — older events with no helpful_item_ids, or
    # corpora where the agent never marks references — fall back to the
    # original success-rate flagging so back-compat consumers still get
    # a noise list.
    usage_signal_present = any(item_referenced.values())

    item_scores: list[dict[str, Any]] = []
    noise_candidates: list[str] = []
    for item_id, count in item_appearances.items():
        if count < min_appearances:
            continue
        successes = item_successes[item_id]
        failures = item_failures[item_id]
        success_rate = successes / count if count > 0 else 0.0
        referenced = item_referenced[item_id]
        usage_rate = referenced / count if count > 0 else 0.0

        item_scores.append(
            {
                "item_id": item_id,
                "appearances": count,
                "successes": successes,
                "failures": failures,
                "success_rate": round(success_rate, 3),
                "referenced_count": referenced,
                "usage_rate": round(usage_rate, 3),
                "unhelpful_count": item_unhelpful[item_id],
            }
        )

        # Flag noise: usage-first when the corpus carries the signal,
        # success-rate fallback otherwise.
        if usage_signal_present:
            if usage_rate < noise_threshold:
                noise_candidates.append(item_id)
        elif success_rate < noise_threshold:
            noise_candidates.append(item_id)

    item_scores.sort(key=lambda x: x["success_rate"], reverse=True)
    return item_scores, noise_candidates


def _project_keys(record: Any) -> frozenset[str] | None:
    """The spellings a record's project answers to, or ``None`` if unknown.

    A record names a project only when ``resolved`` is a non-empty name. The
    resolver does not give a project one fixed spelling over time (a name
    resolves to its normalised form while new and to itself once known), so
    two records are compared on the normalised forms of ``resolved`` and of
    ``raw``: sharing any one makes them the same project. A drift this
    cannot see (an alias approved between the two records, with different
    raw names) reads as foreign.
    """
    if not isinstance(record, Mapping):
        return None
    resolved = record.get("resolved")
    if not isinstance(resolved, str) or not normalise_domain(resolved):
        return None
    keys = {normalise_domain(resolved)}
    raw = record.get("raw")
    if isinstance(raw, str) and normalise_domain(raw):
        keys.add(normalise_domain(raw))
    return frozenset(keys)


def _item_project(
    document_store: DocumentStore | None, item_id: str
) -> tuple[frozenset[str] | None, bool]:
    """The project an item's own ``domain_resolution`` record names, if any.

    Reads the item's own document row only: a chunk id is not resolved to
    its parent (the gate resolves no chunk to a parent anywhere), and a
    trace or other non-document id has no row here, so both read as
    unknown. Advisory: a store failure reads as unknown, never as a
    failed report. The second element is ``True`` only for that failure,
    so the report can count the reads that degraded
    (:attr:`EffectivenessReport.citation_scope_reads_degraded`).
    """
    if document_store is None:
        return None, False
    try:
        doc = document_store.get(item_id)
    except Exception:  # advisory; must never fail the effectiveness pass
        logger.warning("demotion_citation_scope.item_read_failed", exc_info=True)
        return None, True
    if not isinstance(doc, Mapping):
        return None, False
    metadata = doc.get("metadata")
    if not isinstance(metadata, Mapping):
        return None, False
    return _project_keys(metadata.get(DOMAIN_RESOLUTION_KEY)), False


def _split_unhelpful_by_project(
    *,
    pack_items: Mapping[str, list[str]],
    pack_feedback: Mapping[str, bool],
    pack_unhelpful: Mapping[str, set[str]],
    pack_payloads: Mapping[str, Mapping[str, Any]],
    document_store: DocumentStore | None,
    pack_unhelpful_at: Mapping[str, datetime] | None = None,
    lifted_at: Mapping[str, datetime] | None = None,
) -> tuple[dict[str, tuple[int, int, int, int]], int]:
    """``item_id -> (foreign, unknown, predate_lift, predate_lift_foreign)``.

    Walks exactly the citations :func:`_score_items` counts as
    ``unhelpful_count`` (same packs, same per-item iteration), so for every
    item ``foreign + unknown <= unhelpful_count`` and the remainder is
    same-project. A citation is *foreign* only when the citing pack's
    ``domain_resolution`` and the item's own record both name a project and
    share no spelling (:func:`_project_keys`); either side missing is
    *unknown*.

    A citation is also *pre-lift* when the item has a noise lift in
    ``lifted_at`` and the feedback event that carried the citation
    (``pack_unhelpful_at``, dated by :func:`_citation_time`) is dated at or
    before it; the fourth count is the
    pre-lift citations that are also foreign. Neither changes the first two.

    Also returns how many item reads failed (each read once per item, and
    each failure reads as unknown).
    """
    item_projects: dict[str, frozenset[str] | None] = {}
    reads_failed = 0
    split: dict[str, list[int]] = {}
    cited_at = pack_unhelpful_at or {}
    lifts = lifted_at or {}
    for pack_id, items in pack_items.items():
        if pack_id not in pack_feedback:
            continue
        unhelpful = pack_unhelpful.get(pack_id)
        if not unhelpful:
            continue
        pack_project = _project_keys(
            (pack_payloads.get(pack_id) or {}).get(DOMAIN_RESOLUTION_KEY)
        )
        for item_id in items:
            if item_id not in unhelpful:
                continue
            row = split.setdefault(item_id, [0, 0, 0, 0])
            lift = lifts.get(item_id)
            when = cited_at.get(pack_id)
            predates = lift is not None and when is not None and when <= lift
            if predates:
                row[2] += 1
            if pack_project is None:
                row[1] += 1
                continue
            if item_id not in item_projects:
                project, failed = _item_project(document_store, item_id)
                item_projects[item_id] = project
                if failed:
                    reads_failed += 1
            item_project = item_projects[item_id]
            if item_project is None:
                row[1] += 1
            elif item_project.isdisjoint(pack_project):
                row[0] += 1
                if predates:
                    row[3] += 1
    split_out = {
        item_id: (row[0], row[1], row[2], row[3]) for item_id, row in split.items()
    }
    return split_out, reads_failed


def _scoped_evidence(
    item_scores: list[dict[str, Any]],
    split: Mapping[str, tuple[int, int, int, int]],
) -> list[DemotionEvidence]:
    """Gate evidence from ``item_scores`` with each item's citation split."""
    evidence: list[DemotionEvidence] = []
    for row in item_scores:
        record = DemotionEvidence.from_score_row(row)
        foreign, unknown, predate, predate_foreign = split.get(
            record.item_id, (0, 0, 0, 0)
        )
        if foreign or unknown or predate:
            record = record.model_copy(
                update={
                    "unhelpful_foreign_project": foreign,
                    "unhelpful_unknown_side": unknown,
                    "unhelpful_predate_noise_lift": predate,
                    "unhelpful_predate_foreign_project": predate_foreign,
                }
            )
        evidence.append(record)
    return evidence


def _utc(moment: datetime) -> datetime:
    """A stored timestamp as aware UTC (SQLite hands back naive UTC)."""
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _citation_time(event: Any) -> datetime:
    """When a feedback event's citations were made, for the noise-lift cut-off.

    The earlier of the event's ``occurred_at`` and the payload's own
    ``timestamp_utc``. ``reconcile_feedback_log_to_event_log`` re-emits a
    JSONL row the event log lacked with ``occurred_at`` = replay time, so the
    row's own stamp is the record of when the grade was given; without it,
    pre-lift feedback replayed after a lift would read as new evidence. A
    missing or unparseable stamp falls back to ``occurred_at``, and a stamp
    later than ``occurred_at`` never moves the date later (#1456).
    """
    occurred = _utc(event.occurred_at)
    raw = (event.payload or {}).get("timestamp_utc")
    if not isinstance(raw, str) or not raw:
        return occurred
    try:
        stamped = _utc(datetime.fromisoformat(raw))
    except ValueError:
        return occurred
    return min(occurred, stamped)


@dataclass(frozen=True, slots=True)
class NoiseLiftRead:
    """Each item's latest ``CONTENT_TAGS_NOISE_LIFTED`` time in a window."""

    lifted_at: dict[str, datetime]
    events_read: int
    #: The scan came back full, so lifts older than ``covered_since`` may be
    #: missing and their items' pre-lift citations counted.
    truncated: bool
    covered_since: str


#: The cap on the ``CONTENT_TAGS_NOISE_LIFTED`` read (one per operator lift).
NOISE_LIFT_SCAN_LIMIT = DEFAULT_SCAN_LIMIT


def read_noise_lifts(
    event_log: EventLog,
    *,
    since: datetime,
    limit: int | None = None,
) -> NoiseLiftRead:
    """Each lifted item's latest lift time, from ``since`` on.

    A lift before ``since`` predates every citation the window can hold, so
    it cuts nothing and is not read. A parent's event lifts the parent when
    ``doc_lifted`` is not ``False`` and each id in ``lifted_chunk_ids``; a
    chunk-id lift names the chunk as ``doc_id``. ``unfinished_ids`` (a lift
    that failed part-way) were not lifted and are not cut. The read is capped
    and newest-first (:func:`scan_events`): a truncated read is reported, not
    hidden.
    """
    cap = NOISE_LIFT_SCAN_LIMIT if limit is None else limit
    scan = scan_events(
        event_log,
        event_type=EventType.CONTENT_TAGS_NOISE_LIFTED,
        since=since,
        limit=cap,
    )
    lifted_at: dict[str, datetime] = {}
    for event in scan.events:
        payload = event.payload or {}
        ids: list[Any] = []
        if payload.get("doc_lifted") is not False:
            ids.append(payload.get("doc_id"))
        chunks = payload.get("lifted_chunk_ids")
        if isinstance(chunks, list):
            ids.extend(chunks)
        when = _utc(event.occurred_at)
        for item_id in ids:
            if isinstance(item_id, str) and item_id:
                prior = lifted_at.get(item_id)
                if prior is None or when > prior:
                    lifted_at[item_id] = when
    if scan.coverage.truncated:
        logger.warning(
            "effectiveness.noise_lift_scan_truncated",
            limit=cap,
            covered_since=scan.coverage.covered_since,
        )
    return NoiseLiftRead(
        lifted_at=lifted_at,
        events_read=scan.coverage.scanned,
        truncated=scan.coverage.truncated,
        covered_since=scan.coverage.covered_since,
    )


class EffectivenessReport(TrellisModel):
    """Report on context pack effectiveness.

    ``noise_candidates`` is the *proposal* — what the usage-rate rule
    flags. It is not what gets demoted. :attr:`demotion_screen` carries
    the evidence gate's verdict over that proposal, and
    ``demotion_screen.admitted`` is the list
    :func:`run_effectiveness_feedback` *attempts* to write (#336). The two
    are reported separately on purpose: a proposal that shrinks by 60%
    at the gate is a fact about the proposal rule, and collapsing them
    into one number would hide it.

    ``admitted`` is not what was written, either: the gate clears ids on
    citation evidence alone, with no notion of which store an id belongs
    to, so an admitted trace id or other non-document id reaches
    :func:`~trellis.classify.feedback.apply_noise_tags` and nothing gets
    written for it. :attr:`noise_tags_written` and
    :attr:`noise_refused_not_document` carry that split (#833).
    """

    total_packs: int
    total_feedback: int
    success_rate: float
    item_scores: list[dict[str, Any]]
    noise_candidates: list[str]
    #: Packs in the window whose feedback carried any per-item verdict.
    attributed_packs: int = 0
    #: Gate verdict over ``noise_candidates``. ``None`` only when the
    #: report was built by a caller that did not screen.
    demotion_screen: NoiseDemotionScreen | None = None
    #: Document-store writes :func:`apply_noise_tags` actually made for
    #: ``demotion_screen.admitted``. ``None`` when this report was built
    #: by :func:`analyze_effectiveness` alone (a dry run — no write was
    #: attempted); ``0`` or higher once :func:`run_effectiveness_feedback`
    #: has run, even when nothing ended up admitted.
    noise_tags_written: int | None = None
    #: Admitted ids :func:`apply_noise_tags` could not resolve in the
    #: document store — a trace id or other non-document id the demotion
    #: gate still admitted. Always empty when :attr:`noise_tags_written`
    #: is ``None``.
    noise_refused_not_document: list[str] = Field(default_factory=list)
    #: Item-side ``domain_resolution`` reads that failed while splitting
    #: unhelpful citations by project. Each such item read as an unknown
    #: side, so it counted under both citation scopes; a non-zero figure
    #: means ``own_project`` may have discounted fewer citations than the
    #: stored records would have. ``0`` when nothing failed or no document
    #: store was passed.
    citation_scope_reads_degraded: int = 0
    #: ``CONTENT_TAGS_NOISE_LIFTED`` events read for the window (#1456). Each
    #: lifted item's unhelpful citations dated at or before its latest lift
    #: are not counted by the demotion gate.
    noise_lifts_read: int = 0
    #: The lift read hit its cap (:data:`NOISE_LIFT_SCAN_LIMIT`), so a lift older
    #: than :attr:`noise_lift_scan_covered_since` may be missing and its
    #: item's pre-lift citations were counted. ``False`` when nothing capped.
    noise_lift_scan_truncated: bool = False
    #: The oldest lift the read could see, set only when truncated.
    noise_lift_scan_covered_since: str = ""


def analyze_effectiveness(
    event_log: EventLog,
    *,
    days: int = 30,
    min_appearances: int = 2,
    registry: ParameterRegistry | None = None,
    demotion_settings: Mapping[str, Any] | None = None,
    document_store: DocumentStore | None = None,
) -> EffectivenessReport:
    """Analyze which injected context items correlate with task success.

    Joins PACK_ASSEMBLED events with FEEDBACK_RECORDED events to compute
    per-item *usage* rates (and pack-level success rates as fallback).

    **Noise flagging — usage-first, success-rate fallback.**

    The agent's per-item positive signal lives in
    ``FEEDBACK_RECORDED.payload.helpful_item_ids`` (the items the agent
    actually referenced, populated by
    :meth:`PackFeedback.to_event_payload`). When the corpus has any
    helpful-item signal at all, items are flagged as noise via
    ``usage_rate = referenced / appearances``: an item the agent was
    served but rarely used is the strong "noise" signal. When no
    helpful-item signal exists (older corpora that only emitted
    pack-level ``success`` / ``rating``), this function falls back to
    the original ``success_rate`` heuristic so back-compat callers and
    fixture-driven tests still produce a noise list.

    The pack-level ``success_rate`` heuristic was the original Phase 1
    implementation. It misclassified required entities as noise when
    they appeared in low-coverage packs that failed for unrelated
    reasons — see plan-evaluation-strategy.md §5.5.1 row 1 for the
    failure case scenario 5.4 surfaced (weighted-delta -0.136 on the
    2026-04-28 baseline).

    Args:
        event_log: The event log to query.
        days: How many days of history to analyze.
        min_appearances: Minimum times an item must appear to be scored.
        registry: Optional parameter registry. When provided, overrides
            the success-rating and noise-rate thresholds from the active
            parameter snapshot.
        demotion_settings: Optional settings-store mapping resolved by the
            caller (``trellis.stores.settings_store.load_settings_values``).
            Supplies the noise-demotion gate's ``min_attributed_packs`` and
            ``min_unhelpful_citations`` floors; see
            :func:`trellis.classify.demotion_gate.resolve_demotion_thresholds`
            for the env/settings/default resolution order. Also supplies
            ``noise_demotion_citation_scope``
            (:func:`trellis.classify.demotion_gate.resolve_citation_scope`).
        document_store: Where each cited item's own
            ``metadata["domain_resolution"]`` is read, to tell a
            same-project unhelpful citation from a foreign one. Read-only.
            ``None`` makes every item's side unknown, so nothing is
            discounted under either scope; every shipped caller passes one.

    Returns:
        :class:`EffectivenessReport` with per-item ``success_rate``,
        ``usage_rate``, ``referenced_count`` (each item_score row), and
        the resolved ``noise_candidates`` list.
    """
    success_threshold = _resolve_param(
        registry,
        _ITEMS_COMPONENT,
        "success_rating_threshold",
        _SUCCESS_RATING_THRESHOLD,
    )
    noise_threshold = _resolve_param(
        registry, _ITEMS_COMPONENT, "noise_rate_threshold", _NOISE_RATE_THRESHOLD
    )

    since = datetime.now(tz=UTC) - timedelta(days=days)

    # Canonical PACK_ASSEMBLED ⋈ FEEDBACK_RECORDED join (shared with the
    # learning-observation builder, domains report, and metrics
    # timeseries so the join semantics cannot drift between consumers).
    # ``pack_event_count`` is the raw count of served (not withheld)
    # PACK_ASSEMBLED events for ``total_packs`` — distinct from
    # ``len(pack_payloads)``, which dedups by ``entity_id`` and drops
    # falsy ids.
    feedback_events, pack_payloads, pack_event_count = join_pack_feedback(
        event_log, since=since, limit=1000
    )

    # Build pack_id -> injected_item_ids mapping from the joined pack
    # payloads. Identical to reading ``event.payload.get(...)`` per pack
    # event — ``join_pack_feedback`` keys ``pack_payloads`` on the same
    # truthy ``entity_id`` gate.
    pack_items: dict[str, list[str]] = {
        pack_id: payload.get("injected_item_ids", [])
        for pack_id, payload in pack_payloads.items()
    }

    # Build pack_id -> feedback mapping. ``pack_helpful`` is keyed only
    # for packs whose feedback event explicitly carried a
    # ``helpful_item_ids`` payload — that distinction lets us detect the
    # back-compat case where older events used ``rating`` / ``success``
    # alone.
    pack_feedback: dict[str, bool] = {}
    pack_helpful: dict[str, set[str]] = {}
    pack_unhelpful: dict[str, set[str]] = {}
    # When the citations kept in ``pack_unhelpful`` were made, for the
    # noise-lift cut-off (#1456): set only by an event that carries them, so a
    # later re-grade without unhelpful ids does not re-date them.
    pack_unhelpful_at: dict[str, datetime] = {}
    for event in feedback_events:
        pack_id = event_pack_id(event)
        if not pack_id or pack_id not in pack_items:
            continue
        rating = event.payload.get("rating", 0.0)
        pack_feedback[pack_id] = event.payload.get(
            "success", rating >= success_threshold
        )
        helpful_raw = event.payload.get("helpful_item_ids")
        if helpful_raw is not None:
            pack_helpful[pack_id] = set(helpful_raw)
        unhelpful_raw = event.payload.get("unhelpful_item_ids")
        if unhelpful_raw:
            pack_unhelpful[pack_id] = set(unhelpful_raw)
            pack_unhelpful_at[pack_id] = _citation_time(event)

    item_scores, noise_candidates = _score_items(
        pack_items=pack_items,
        pack_feedback=pack_feedback,
        pack_helpful=pack_helpful,
        min_appearances=min_appearances,
        noise_threshold=noise_threshold,
        pack_unhelpful=pack_unhelpful,
    )

    # Packs carrying *any* per-item verdict — the coverage the demotion
    # gate judges a batch on. A pack that was served and graded but cited
    # nothing contributes no evidence and is deliberately not counted.
    attributed_packs = len(
        {p for p in pack_feedback if pack_helpful.get(p) or pack_unhelpful.get(p)}
    )

    # Overall success rate
    total_feedback = len(pack_feedback)
    total_successes = sum(1 for v in pack_feedback.values() if v)
    overall_rate = total_successes / total_feedback if total_feedback > 0 else 0.0

    min_attributed_packs, min_unhelpful_citations = resolve_demotion_thresholds(
        demotion_settings
    )
    citation_scope = resolve_citation_scope(demotion_settings)
    lifts = read_noise_lifts(event_log, since=since)
    split, reads_degraded = _split_unhelpful_by_project(
        pack_items=pack_items,
        pack_feedback=pack_feedback,
        pack_unhelpful=pack_unhelpful,
        pack_payloads=pack_payloads,
        document_store=document_store,
        pack_unhelpful_at=pack_unhelpful_at,
        lifted_at=lifts.lifted_at,
    )

    return EffectivenessReport(
        total_packs=pack_event_count,
        total_feedback=total_feedback,
        success_rate=round(overall_rate, 3),
        item_scores=item_scores,
        noise_candidates=noise_candidates,
        attributed_packs=attributed_packs,
        citation_scope_reads_degraded=reads_degraded,
        noise_lifts_read=lifts.events_read,
        noise_lift_scan_truncated=lifts.truncated,
        noise_lift_scan_covered_since=lifts.covered_since,
        demotion_screen=screen_noise_candidates(
            noise_candidates,
            _scoped_evidence(item_scores, split),
            attributed_packs=attributed_packs,
            min_attributed_packs=min_attributed_packs,
            min_unhelpful_citations=min_unhelpful_citations,
            citation_scope=citation_scope,
        ),
    )


def run_effectiveness_feedback(
    event_log: EventLog,
    document_store: DocumentStore,
    *,
    days: int = 30,
    min_appearances: int = 2,
    registry: ParameterRegistry | None = None,
    vector_store: VectorStore | None = None,
    demotion_settings: Mapping[str, Any] | None = None,
) -> EffectivenessReport:
    """Analyse effectiveness **and** apply noise tags in one call.

    This closes the feedback loop that the ADR (``adr-deferred-cognition.md``)
    identifies as a Tier 1 gap:

    1. Run :func:`analyze_effectiveness` to find noise candidates.
    2. Call :func:`~trellis.classify.feedback.apply_noise_tags` to set
       ``signal_quality="noise"`` on those items in the document store
       **and mirror the demotion onto their vector rows** when
       ``vector_store`` is supplied (#338 — without it the semantic axis
       keeps serving the pre-demotion snapshot).
    3. Log the outcome for operational visibility.

    Returns the :class:`EffectivenessReport` from step 1, with
    :attr:`~EffectivenessReport.noise_tags_written` and
    :attr:`~EffectivenessReport.noise_refused_not_document` filled in from
    step 2 — the write outcome, not the gate's admission (#833).
    """
    from trellis.classify.feedback import apply_noise_tags  # noqa: PLC0415

    report = analyze_effectiveness(
        event_log,
        days=days,
        min_appearances=min_appearances,
        registry=registry,
        demotion_settings=demotion_settings,
        document_store=document_store,
    )

    screen = report.demotion_screen
    admitted = list(screen.admitted) if screen is not None else []
    # This function always attempts a write pass (or determines there is
    # nothing to write), unlike analyze_effectiveness's read-only report —
    # 0 here means "ran, nothing written", never "not attempted".
    report = report.model_copy(update={"noise_tags_written": 0})

    if admitted:
        result = apply_noise_tags(admitted, document_store, vector_store)
        report = report.model_copy(
            update={
                "noise_tags_written": result.updated,
                "noise_refused_not_document": result.refused_not_document,
            }
        )
        logger.info(
            "effectiveness_feedback_applied",
            noise_candidates=len(report.noise_candidates),
            admitted=len(admitted),
            refused=screen.refused_count if screen is not None else 0,
            refused_by_reason=screen.refused_by_reason if screen is not None else {},
            attributed_packs=report.attributed_packs,
            items_updated=result.updated,
            items_refused_not_document=len(result.refused_not_document),
            days=days,
            success_rate=report.success_rate,
        )
    elif report.noise_candidates:
        # The proposal rule fired and the gate refused all of it. This is
        # the #336 posture and it is a *result*, not a no-op — say so.
        logger.info(
            "effectiveness_feedback_withheld",
            noise_candidates=len(report.noise_candidates),
            admitted=0,
            refused_by_reason=screen.refused_by_reason if screen is not None else {},
            attributed_packs=report.attributed_packs,
            suppressed_reason=screen.suppressed_reason if screen is not None else "",
            days=days,
        )
    else:
        logger.debug(
            "effectiveness_feedback_noop",
            message="No noise candidates found",
            days=days,
            success_rate=report.success_rate,
        )

    return report


# --- Advisory effectiveness ---


class AdvisoryScore(TrellisModel):
    """Per-advisory fitness metrics."""

    advisory_id: str
    presentations: int
    successes: int
    failures: int
    success_rate: float
    baseline_rate: float  # success rate of packs *without* this advisory
    lift: float  # success_rate - baseline_rate


class AdvisoryDriftAlert(TrellisModel):
    """Regime-shift alert for an advisory (Gap 2.4).

    Raised when recent outcomes diverge materially from the full-window
    baseline. The smoothed confidence update does not surface these
    shifts — this alert (and the ``ADVISORY_DRIFT_DETECTED`` event it
    backs) is the operator-review signal.

    ``full_*`` fields duplicate values already present on the
    associated ``AdvisoryScore``; this is deliberate so the event
    payload (see ``_emit_drift_event``) is self-contained for audit
    consumers and no cross-join is required.
    """

    advisory_id: str
    pattern: DriftPattern
    full_success_rate: float
    recent_success_rate: float
    full_lift: float
    recent_lift: float
    full_presentations: int
    recent_presentations: int
    window_days: int
    recent_window_days: int


class AdvisoryEffectivenessReport(TrellisModel):
    """Report on advisory-outcome correlation."""

    total_packs_with_advisories: int
    total_feedback: int
    advisory_scores: list[AdvisoryScore]
    advisories_boosted: list[str]
    advisories_suppressed: list[str]
    advisories_restored: list[str] = Field(default_factory=list)
    #: Advisories whose recent fitness has diverged from the full-window
    #: baseline. Populated by the drift detector (Gap 2.4) — consumers
    #: should treat this as an operator-review signal, not an automatic
    #: demotion input.
    advisories_drifting: list[AdvisoryDriftAlert] = Field(default_factory=list)


@dataclass(frozen=True)
class _WindowAggregate:
    """Per-advisory outcomes over one time window.

    Packaged as a single value so the aggregator returns one object,
    the drift detector consumes one object, and the call site doesn't
    juggle five parallel dicts/ints.
    """

    successes: dict[str, int]
    presentations: dict[str, int]
    total_feedback: int
    total_successes: int
    packs_with_any_advisory: int


def _aggregate_advisory_outcomes(
    pack_advisories: dict[str, list[str]],
    pack_feedback: dict[str, bool],
    pack_occurred_at: dict[str, datetime],
    *,
    since: datetime | None = None,
) -> _WindowAggregate:
    """Aggregate per-advisory outcomes over packs assembled at-or-after ``since``.

    Pass ``since=None`` to aggregate over all packs in the input maps.
    """
    successes: dict[str, int] = defaultdict(int)
    presentations: dict[str, int] = defaultdict(int)
    total_feedback = 0
    total_successes = 0
    packs_with_any_advisory = 0

    for pack_id, advisory_ids in pack_advisories.items():
        if pack_id not in pack_feedback:
            continue
        if since is not None:
            occurred = pack_occurred_at.get(pack_id)
            if occurred is None or occurred < since:
                continue
        total_feedback += 1
        success = pack_feedback[pack_id]
        if success:
            total_successes += 1
        if advisory_ids:
            packs_with_any_advisory += 1
        for adv_id in advisory_ids:
            presentations[adv_id] += 1
            if success:
                successes[adv_id] += 1

    return _WindowAggregate(
        successes=successes,
        presentations=presentations,
        total_feedback=total_feedback,
        total_successes=total_successes,
        packs_with_any_advisory=packs_with_any_advisory,
    )


def _detect_drift_alerts(
    advisory_scores: list[AdvisoryScore],
    recent: _WindowAggregate,
    *,
    window_days: int,
    recent_window_days: int,
    min_recent_presentations: int,
) -> list[AdvisoryDriftAlert]:
    """Compare full-window scores to recent-window outcomes and flag drift.

    Two patterns (stateless, threshold-based):

    * ``REGIME_SHIFT_DECLINE`` — recent success_rate has dropped by at
      least :data:`_DRIFT_REGIME_SHIFT_THRESHOLD` vs. the full window.
    * ``LIFT_SIGN_FLIP`` — recent lift and full lift have opposite signs
      and ``|recent_lift|`` clears :data:`_DRIFT_LIFT_FLIP_MAGNITUDE`.

    When both fire, regime shift wins — absolute success drop is a
    stronger operational signal than correlation direction. One alert
    per advisory.
    """
    alerts: list[AdvisoryDriftAlert] = []
    for score in advisory_scores:
        recent_presentations = recent.presentations.get(score.advisory_id, 0)
        if recent_presentations < min_recent_presentations:
            continue

        recent_successes = recent.successes.get(score.advisory_id, 0)
        recent_rate, _, recent_lift = lift_vs_baseline(
            recent_successes,
            recent_presentations,
            recent.total_successes,
            recent.total_feedback,
        )

        rate_drop = score.success_rate - recent_rate
        is_regime_shift = rate_drop >= _DRIFT_REGIME_SHIFT_THRESHOLD
        is_sign_flip = (
            score.lift * recent_lift < 0
            and abs(recent_lift) >= _DRIFT_LIFT_FLIP_MAGNITUDE
        )

        if not (is_regime_shift or is_sign_flip):
            continue

        pattern = (
            DriftPattern.REGIME_SHIFT_DECLINE
            if is_regime_shift
            else DriftPattern.LIFT_SIGN_FLIP
        )

        alerts.append(
            AdvisoryDriftAlert(
                advisory_id=score.advisory_id,
                pattern=pattern,
                full_success_rate=score.success_rate,
                recent_success_rate=round(recent_rate, 3),
                full_lift=score.lift,
                recent_lift=round(recent_lift, 3),
                full_presentations=score.presentations,
                recent_presentations=recent_presentations,
                window_days=window_days,
                recent_window_days=recent_window_days,
            )
        )

    return alerts


def analyze_advisory_effectiveness(
    event_log: EventLog,
    advisory_store: AdvisoryStore,  # noqa: ARG001 — kept for API symmetry with run_advisory_fitness_loop
    *,
    days: int = 30,
    min_presentations: int | None = None,
    drift_window_days: int | None = _DEFAULT_DRIFT_WINDOW_DAYS,
    registry: ParameterRegistry | None = None,
) -> AdvisoryEffectivenessReport:
    """Analyze how advisories correlate with pack outcomes.

    Joins PACK_ASSEMBLED events (which include ``advisory_ids``) with
    FEEDBACK_RECORDED events to compute per-advisory success rates and
    compare against baseline (packs without the advisory).

    When ``drift_window_days`` is set and smaller than ``days``, the
    analyser also computes outcomes over that sub-window and flags
    advisories whose recent behaviour diverges materially from the full
    window (Gap 2.4). Drift alerts are returned on
    ``AdvisoryEffectivenessReport.advisories_drifting``; this function
    itself does NOT emit events — the fitness loop does.

    Args:
        event_log: The event log to query.
        advisory_store: Advisory store for looking up advisory metadata.
        days: How many days of history to analyze.
        min_presentations: Minimum times an advisory must be presented
            before it is scored.
        drift_window_days: Width of the "recent" sub-window for drift
            detection. Set to ``None`` or a value ``>= days`` to skip
            drift analysis entirely.

    Returns:
        AdvisoryEffectivenessReport with per-advisory fitness scores
        and (optionally) drift alerts.
    """
    success_threshold = _resolve_param(
        registry,
        _ADVISORY_COMPONENT,
        "success_rating_threshold",
        _SUCCESS_RATING_THRESHOLD,
    )
    if min_presentations is None:
        min_presentations = _resolve_param(
            registry,
            _ADVISORY_COMPONENT,
            "min_presentations",
            _ADVISORY_MIN_PRESENTATIONS,
        )

    since = datetime.now(tz=UTC) - timedelta(days=days)

    # Capped reads go through scan_events so the cap drops the *oldest*
    # events rather than the newest (#374). Same defect, same fix as the
    # generator's two reads.
    pack_events = scan_events(
        event_log,
        event_type=EventType.PACK_ASSEMBLED,
        since=since,
        limit=DEFAULT_SCAN_LIMIT,
    ).events
    feedback_events = scan_events(
        event_log,
        event_type=EventType.FEEDBACK_RECORDED,
        since=since,
        limit=DEFAULT_SCAN_LIMIT,
    ).events
    # A withheld pack carries no advisories by design: kept, it and its
    # feedback would land in every advisory's "without" arm.
    pack_events, feedback_events = drop_holdout(pack_events, feedback_events)

    pack_advisories: dict[str, list[str]] = {}
    pack_occurred_at: dict[str, datetime] = {}
    for event in pack_events:
        pack_id = event.entity_id
        if pack_id:
            pack_advisories[pack_id] = event.payload.get("advisory_ids", [])
            pack_occurred_at[pack_id] = event.occurred_at

    pack_feedback: dict[str, bool] = {}
    for event in feedback_events:
        pack_id = event_pack_id(event)
        if pack_id and pack_id in pack_advisories:
            rating = event.payload.get("rating", 0.0)
            pack_feedback[pack_id] = event.payload.get(
                "success", rating >= success_threshold
            )

    full = _aggregate_advisory_outcomes(
        pack_advisories, pack_feedback, pack_occurred_at, since=None
    )

    advisory_scores: list[AdvisoryScore] = []
    for adv_id, presentations in full.presentations.items():
        if presentations < min_presentations:
            continue
        s = full.successes.get(adv_id, 0)
        rate, baseline, lift = lift_vs_baseline(
            s, presentations, full.total_successes, full.total_feedback
        )
        advisory_scores.append(
            AdvisoryScore(
                advisory_id=adv_id,
                presentations=presentations,
                successes=s,
                failures=presentations - s,
                success_rate=round(rate, 3),
                baseline_rate=round(baseline, 3),
                lift=round(lift, 3),
            )
        )

    advisory_scores.sort(key=lambda x: x.lift, reverse=True)

    drift_alerts: list[AdvisoryDriftAlert] = []
    if (
        drift_window_days is not None
        and 0 < drift_window_days < days
        and advisory_scores
    ):
        recent_since = datetime.now(tz=UTC) - timedelta(days=drift_window_days)
        recent = _aggregate_advisory_outcomes(
            pack_advisories, pack_feedback, pack_occurred_at, since=recent_since
        )
        drift_alerts = _detect_drift_alerts(
            advisory_scores,
            recent,
            window_days=days,
            recent_window_days=drift_window_days,
            min_recent_presentations=_DRIFT_MIN_RECENT_PRESENTATIONS,
        )

    return AdvisoryEffectivenessReport(
        total_packs_with_advisories=full.packs_with_any_advisory,
        total_feedback=full.total_feedback,
        advisory_scores=advisory_scores,
        advisories_boosted=[],
        advisories_suppressed=[],
        advisories_drifting=drift_alerts,
    )


def run_advisory_fitness_loop(
    event_log: EventLog,
    advisory_store: AdvisoryStore,
    *,
    days: int = 30,
    min_presentations: int | None = None,
    suppress_below: float | None = None,
    blend_weight: float | None = None,
    drift_window_days: int | None = _DEFAULT_DRIFT_WINDOW_DAYS,
    registry: ParameterRegistry | None = None,
) -> AdvisoryEffectivenessReport:
    """Analyze advisory effectiveness and adjust confidence accordingly.

    This is the advisory-level analogue of :func:`run_effectiveness_feedback`:

    1. Run :func:`analyze_advisory_effectiveness` to score each advisory.
    2. Adjust confidence: blend original confidence with observed fitness.
    3. Suppress advisories whose adjusted confidence falls below threshold.
    4. Persist changes to the advisory store.

    The confidence update formula is::

        new_confidence = (1 - blend_weight) * old_confidence
                       + blend_weight * observed_success_rate

    This ensures that advisories which consistently correlate with failure
    lose confidence and are eventually suppressed, while those that
    correlate with success gain confidence.

    Args:
        event_log: The event log to query.
        advisory_store: Store to read and update advisories.
        days: Time window for analysis.
        min_presentations: Minimum advisory presentations to score.
        suppress_below: Confidence threshold below which advisories
            are removed from the store.
        blend_weight: How much the observed success rate influences
            the confidence (0.0 = keep original, 1.0 = fully replace).

    Returns:
        AdvisoryEffectivenessReport including lists of boosted and
        suppressed advisory IDs.

    Raises:
        DegradedStoreWriteError: the advisory store could not read its file
            in full. Steps 2-4 all write, so the loop would score a set
            missing whatever failed to parse and then be refused mid-pass.
            The check is here rather than only in the two callers because
            this is public API: a third caller would otherwise take the
            raise from somewhere in the middle of the pass, and on the REST
            surface the message never reaches the operator at all
            (``unhandled_exception_handler`` deliberately hides it), taking
            the ``mv`` recovery command with it (#393).
        StaleStoreWriteError: another process wrote the advisory file after
            this store read it. There is no pre-check for this one — the
            store was healthy when the loop started — so it surfaces from
            whichever ``put`` / ``suppress`` / ``restore`` first reaches a
            write, and any adjustment made before that point has landed.
            Transient, unlike the above: re-read and re-run (#438).
    """
    advisory_store.refuse_if_degraded()

    if min_presentations is None:
        min_presentations = _resolve_param(
            registry,
            _ADVISORY_COMPONENT,
            "min_presentations",
            _ADVISORY_MIN_PRESENTATIONS,
        )
    if suppress_below is None:
        suppress_below = _resolve_param(
            registry,
            _ADVISORY_COMPONENT,
            "suppress_confidence",
            _ADVISORY_SUPPRESS_CONFIDENCE,
        )
    if blend_weight is None:
        blend_weight = _resolve_param(
            registry,
            _ADVISORY_COMPONENT,
            "blend_weight",
            _CONFIDENCE_BLEND_WEIGHT,
        )

    report = analyze_advisory_effectiveness(
        event_log,
        advisory_store,
        days=days,
        min_presentations=min_presentations,
        drift_window_days=drift_window_days,
        registry=registry,
    )

    # Emit drift events before confidence updates so operators see the
    # regime-shift signal distinct from the smoothed blend that follows.
    for alert in report.advisories_drifting:
        _emit_drift_event(event_log, alert)
        logger.info(
            "advisory_drift_detected",
            advisory_id=alert.advisory_id,
            pattern=alert.pattern,
            full_success_rate=alert.full_success_rate,
            recent_success_rate=alert.recent_success_rate,
            full_lift=alert.full_lift,
            recent_lift=alert.recent_lift,
        )

    boosted: list[str] = []
    suppressed: list[str] = []
    restored: list[str] = []
    restore_above = suppress_below + _RESTORE_HYSTERESIS

    for score in report.advisory_scores:
        # Score suppressed advisories too so they can be restored when
        # new evidence shifts their fitness back above the threshold.
        advisory = advisory_store.get(score.advisory_id)
        # A row retired by rule is skipped outright, never scored: the
        # generator withdrew its keyword (a function word, one in too many
        # intents), and the blend below would lift its still-healthy
        # confidence over the restore bar and revive it in the same nightly
        # cycle. The generator un-retires it if its own rule stops holding.
        if advisory is None or advisory.retired_by:
            continue

        from trellis.schemas.advisory import AdvisoryStatus  # noqa: PLC0415

        old_confidence = advisory.confidence
        is_suppressed = advisory.status == AdvisoryStatus.SUPPRESSED
        # Blend original confidence with observed fitness
        new_confidence = round(
            (1 - blend_weight) * old_confidence + blend_weight * score.success_rate,
            3,
        )

        if is_suppressed:
            # Suppressed branch: only two outcomes — restore (with margin)
            # or remain suppressed. Confidence is still updated either way
            # so the store reflects the latest evidence.
            updated = advisory.model_copy(
                update={
                    "confidence": new_confidence,
                    # Records the ownership handoff: from here on the
                    # generator must not overwrite this field, or the blend
                    # can never compound down to suppress_below (#383).
                    "fitness_scored_at": datetime.now(tz=UTC),
                }
            )
            advisory_store.put(updated)
            if new_confidence >= restore_above:
                advisory_store.restore(score.advisory_id)
                restored.append(score.advisory_id)
                _emit_advisory_event(
                    event_log,
                    EventType.ADVISORY_RESTORED,
                    advisory_id=score.advisory_id,
                    old_confidence=old_confidence,
                    new_confidence=new_confidence,
                    lift=score.lift,
                )
                logger.info(
                    "advisory_restored",
                    advisory_id=score.advisory_id,
                    old_confidence=old_confidence,
                    new_confidence=new_confidence,
                    success_rate=score.success_rate,
                )
            else:
                logger.debug(
                    "advisory_remains_suppressed",
                    advisory_id=score.advisory_id,
                    new_confidence=new_confidence,
                    restore_threshold=restore_above,
                )
        elif new_confidence < suppress_below:
            reason = (
                f"confidence {new_confidence:.3f} < suppress_below "
                f"{suppress_below:.3f} (success_rate={score.success_rate:.3f}, "
                f"presentations={score.presentations})"
            )
            # Soft-suppress: flip status, keep the record for potential
            # restoration. Persist new confidence first so scoring remains
            # consistent with evidence on subsequent passes.
            updated = advisory.model_copy(
                update={
                    "confidence": new_confidence,
                    # Records the ownership handoff: from here on the
                    # generator must not overwrite this field, or the blend
                    # can never compound down to suppress_below (#383).
                    "fitness_scored_at": datetime.now(tz=UTC),
                }
            )
            advisory_store.put(updated)
            advisory_store.suppress(score.advisory_id, reason=reason)
            suppressed.append(score.advisory_id)
            _emit_advisory_event(
                event_log,
                EventType.ADVISORY_SUPPRESSED,
                advisory_id=score.advisory_id,
                old_confidence=old_confidence,
                new_confidence=new_confidence,
                lift=score.lift,
                reason=reason,
            )
            logger.info(
                "advisory_suppressed",
                advisory_id=score.advisory_id,
                old_confidence=old_confidence,
                new_confidence=new_confidence,
                success_rate=score.success_rate,
                presentations=score.presentations,
            )
        else:
            # Active branch: adjust confidence, record boost if applicable.
            updated = advisory.model_copy(
                update={
                    "confidence": new_confidence,
                    # Records the ownership handoff: from here on the
                    # generator must not overwrite this field, or the blend
                    # can never compound down to suppress_below (#383).
                    "fitness_scored_at": datetime.now(tz=UTC),
                }
            )
            advisory_store.put(updated)
            if new_confidence > old_confidence:
                boosted.append(score.advisory_id)
            logger.info(
                "advisory_confidence_adjusted",
                advisory_id=score.advisory_id,
                old_confidence=old_confidence,
                new_confidence=new_confidence,
                lift=score.lift,
            )

    # Return report with boosted/suppressed/restored lists filled in
    return report.model_copy(
        update={
            "advisories_boosted": boosted,
            "advisories_suppressed": suppressed,
            "advisories_restored": restored,
        }
    )


_FITNESS_EVENT_SOURCE = "retrieve.effectiveness.fitness_loop"


def _emit_fitness_event(
    event_log: EventLog,
    event_type: EventType,
    *,
    advisory_id: str,
    payload: dict[str, Any],
) -> None:
    """Emit a fitness-loop advisory event, fail-soft.

    Store writes in the fitness loop are the source of truth
    (suppression status, confidence). Event emission is an audit
    side-effect that must never block the underlying update.
    """
    try:
        event_log.emit(
            event_type,
            source=_FITNESS_EVENT_SOURCE,
            entity_id=advisory_id,
            entity_type="advisory",
            payload=payload,
        )
    # GRACEFUL-DEGRADATION: store writes are the source of truth;
    # the event emit is an audit side-effect and must not block the
    # underlying advisory update (see docstring).
    except Exception:
        logger.exception(
            "advisory_fitness_event_emit_failed",
            event_type=event_type.value,
            advisory_id=advisory_id,
        )


def _emit_drift_event(event_log: EventLog, alert: AdvisoryDriftAlert) -> None:
    _emit_fitness_event(
        event_log,
        EventType.ADVISORY_DRIFT_DETECTED,
        advisory_id=alert.advisory_id,
        payload=alert.model_dump(mode="json"),
    )


def _emit_advisory_event(
    event_log: EventLog,
    event_type: EventType,
    *,
    advisory_id: str,
    old_confidence: float,
    new_confidence: float,
    lift: float,
    reason: str | None = None,
) -> None:
    payload: dict[str, Any] = {
        "advisory_id": advisory_id,
        "old_confidence": old_confidence,
        "new_confidence": new_confidence,
        "lift": lift,
    }
    if reason is not None:
        payload["reason"] = reason
    _emit_fitness_event(event_log, event_type, advisory_id=advisory_id, payload=payload)
