"""Value density of served context — what share of injected tokens got cited.

The thesis of this system is that injected memory returns more than it
costs. Nothing computed that ratio, so the thesis was an assumption. This
module makes it a number, from telemetry that already existed on both
sides of the join:

* **Cost per item** — what the pack actually charged for it. That is
  ``PACK_ASSEMBLED.budget_trace[].item_tokens`` where the event records
  one, falling back to ``injected_items[].estimated_tokens``. The two are
  byte-identical for an ordinary pack (both are the excerpt's token
  count), and they diverge exactly where an item was served as something
  other than its excerpt: an index-mode pack (#305) charges an index line
  while ``estimated_tokens`` deliberately keeps carrying the excerpt
  *read* cost, and a graduated pack
  (:mod:`trellis.retrieve.disclosure`) serves a pointer. Reading the
  read cost there would price a body the prompt never carried.
* **Citation per item** — ``FEEDBACK_RECORDED.helpful_item_ids`` /
  ``unhelpful_item_ids``, the caller's verdict on what it used.

The headline is :attr:`PackValueReport.useful_token_fraction`: of the
tokens a pack injected, the share carried by items the caller later named
helpful.

**What this is not.** It measures the *precision of what was served* — a
value-density proxy. It is **not benefit**. Benefit is counterfactual
(does an agent with memory outperform the same agent without it?) and
answering it needs a withhold arm this system does not have. A low
fraction says the pack was wide, not that memory was worthless; a high
one says the pack was tight, not that it caused the outcome. Nothing in
this module, its CLI surface, or its output may describe the number as
benefit, value delivered, or ROI.

Three honesty rules, each earned by a failure this repo has already had:

1. **Every ratio carries its ``n``.** ``attributed_packs`` is the sample
   the fraction is computed over, and it is small — 16 packs all-time on
   the reference deployment at time of writing. A ratio published without
   its sample size is how a two-pack accident becomes a roadmap input.
2. **A ratio from too thin a sample is refused, not rounded.** Below
   :data:`MIN_ATTRIBUTED_PACKS` the fraction is ``None`` and
   ``suppressed_reason`` names why. The raw token counts are still
   reported — the operator sees the evidence, just not a number dressed
   as a finding. Per-axis cells are held to the same bar independently:
   on the reference corpus this suppresses 6 of 7 intent families, which
   is the correct answer, not a defect.
3. **Uncited is not unhelpful.** An item nobody mentioned got no verdict.
   ``unjudged_tokens`` is reported as its own bucket rather than folded
   into the denominator's "not helpful" residue, because the two license
   different conclusions. ``useful_token_fraction`` is therefore a
   *lower bound* on usefulness, and its docstring says so wherever it is
   rendered.
4. **A bound is stated as an interval, not as a number with a caveat**
   (#364). On the reference deployment 42.0% of injected tokens got no
   verdict at all, so the headline 0.0884 described 58% of what it was
   named after and a footnote was carrying the other 42%. Three numbers
   now travel together and the reader picks the reading:

   * ``useful_token_fraction`` — ``helpful / injected``. **Unchanged**,
     denominator and all. Every ungraded token counted as not-useful:
     the pessimistic end.
   * ``useful_token_fraction_upper_bound`` — ``(helpful + unjudged) /
     injected``. Every ungraded token counted as useful: the optimistic
     end. Its only job is to make the interval visible, and the interval
     is the honest epistemic state. **Its width is exactly
     ``unjudged_token_fraction``** — an identity, pinned by test — so
     "how much of this is guesswork" is readable off the JSON without
     arithmetic.
   * ``useful_token_fraction_judged`` — ``helpful / judged``, over the
     tokens that actually got a verdict, with ``judged_tokens`` and
     ``judged_token_coverage`` beside it. A *conditional* reading, not a
     third estimate of the whole: extending it to the ungraded tokens
     assumes they are missing at random, and #364 argues at length that
     they are not (graders cite what helped, not what they ignored).

   What is deliberately **not** done: widen ``useful_token_fraction``'s
   denominator to the judged tokens. That would triple the headline
   (0.0884 → 0.1524) by discarding the population that makes it
   uncertain, which is the ``attribution_rate`` failure mode
   (``write_health.ServeAttributionReport``) run backwards. The new
   numbers are additive; the old one is load-bearing and untouched.

The unjudged share is **not uniform across axes**, which is why every
per-axis cell carries it too. Measured over the 30 days to 2026-08-28
(n=17 attributed packs), ``unjudged_token_fraction`` by strategy runs
graph 0.548 / semantic 0.431 / keyword 0.362 — so the axis with the best
citation rate is also the least graded, and reads 0.174 pessimistic
against 0.386 conditional. The *ranking* of the three axes happens to be
identical under both readings on this corpus; the *levels* differ by more
than 2x. A trimming decision that only needs the ranking survives the
ambiguity, and one that needs the level does not.

Two structural exclusions, both stated rather than silent:

* **Sectioned packs without rows.** Since #958 ``build_sectioned`` emits
  ``injected_items[]`` (each row names its ``section``), and those packs
  count like any other. A sectioned pack assembled before that, or one
  withheld as a holdout, has none, so it contributes zero per-item rows
  however carefully an agent cites it. Those are counted in
  :attr:`PackValueReport.sectioned_packs_excluded` and excluded from
  every ratio.
* **Pack-targeted feedback that cites nothing.** Zero cited items is an
  absence of signal, not evidence of a useless pack. Folding it in would
  drive the fraction toward zero on grader laziness alone. Counted as
  :attr:`PackValueReport.pack_targeted_uncited`.

The join itself is delegated to
:func:`trellis.learning.pack_observations.join_pack_feedback` rather than
re-implemented, so this analyzer and the learning loop cannot drift on
what "joins to a pack" means.

**Two additive blocks, report-only.** :attr:`PackValueReport.implicit` reads
two signals that cost the agent nothing and that nothing read before: a
``PACK_ITEMS_FETCHED`` event (the agent opened an item's full body) and a
second ``PACK_ASSEMBLED`` in the same ``session_id`` soon after the first.
:attr:`PackValueReport.by_tier` splits the headline's own population by how
each item was served, body or pointer. Neither feeds anything: they sit
beside ``useful_token_fraction``, which stays the pessimistic explicit-only
metric, and no caller in ``learning/``, ``classify/`` or the promotion and
demotion paths may read them (``tests/unit/retrieve/test_pack_value_implicit.py``
pins it). A missing fetch is an absence of evidence, and "demotion requires
evidence of unhelpfulness, never absence of evidence of helpfulness".

**The ignored verdict, report-only.** Feedback can also name a served item in
``ignored_item_ids``: read and not used, which is not a claim that it was
noise. Nothing above counted it, so an ignored item sat in ``unjudged_tokens``
with the items nobody mentioned. It is now counted as its own number,
*inside* the unjudged bucket rather than beside it, so no existing field
moves: :attr:`PackValueReport.ignored_tokens` (and ``ignored_tokens`` /
``ignored_items`` / ``ignored_servings`` on each axis cell) is the part of
``unjudged_tokens`` some grader named ignored.

* **Precedence** is the rule the report already applies to helpful against
  unhelpful, extended by one rank: verdicts are unioned over every row that
  names the pack, and a serving is helpful if any row named it helpful, else
  unhelpful if any named it unhelpful, else ignored if any named it ignored,
  else unjudged. An explicit verdict always outranks "not used".
* **Population.** The headline's own: attributed packs (those with at least
  one helpful or unhelpful citation). A pack graded only with ignored ids is
  not attributed, exactly as before; it is counted in
  :attr:`PackValueReport.pack_targeted_ignored_only` instead.
* **Rates.** ``useful_token_fraction_judged`` keeps its denominator
  (helpful + unhelpful). ``useful_token_fraction_judged_with_ignored`` is
  ``helpful / (helpful + unhelpful + ignored)``: the conditional reading over
  every token a grader said anything about.
* **Old rows.** A payload carries ``ignored_item_ids`` only when the writer
  had ids to record (and no row from before the field existed carries it), so
  a missing key reads as zero ignored and the row is otherwise read as ever.
  :attr:`PackValueReport.feedback_rows_with_ignored_field` says how many rows
  carried the key at all, so "none ignored" can be told from "not recorded".
* The ignored ids are collected by a private reader of this module, never by
  :func:`collect_pack_verdicts`, which the replay, learning and trend
  readers share: what they read is unchanged, and nothing that acts on
  feedback sees the new count
  (``tests/unit/analyze/test_yield_reports_ignored.py`` pins it).
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import pairwise
from typing import TYPE_CHECKING, Any, get_args

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel
from trellis.feedback.attribution import (
    NO_NAMESPACE,
    STRAY_PREFIX_ADDED,
    STRAY_PREFIX_DROPPED,
    is_sectioned_payload,
    item_namespace,
    served_item_ids,
    stray_shape,
)
from trellis.feedback.pack_rows import (
    ServedRow,
    has_served_rows,
    iter_feedback_rows,
    served_rows_from_payload,
)
from trellis.learning.pack_observations import join_pack_events_with_coverage
from trellis.retrieve.disclosure import POINTER_SELECTION_REASON, DisclosureMode
from trellis.retrieve.lessons_pack import GET_LESSONS_SURFACE
from trellis.retrieve.strategies import (
    DEFAULT_SEED_NAMESPACES,
    GRAPH_SEED_NAMESPACE_KEY,
    GRAPH_SELECTION_CALLER_SEEDED,
    GRAPH_SELECTION_RECENCY_WINDOW,
    GRAPH_SELECTION_SEEDED,
    GRAPH_STRATEGY_NAME,
    SEED_PATH_ALIAS,
    SEED_PATH_BARE_ID,
    SEED_PATH_CALLER,
    SEED_PATH_SEED_IDS,
    SEED_PATH_UNATTRIBUTED,
)
from trellis.retrieve.token_pricing import estimate_dollars, resolve_pricing
from trellis.stores.base.event_log import (
    DEFAULT_SCAN_LIMIT,
    EventType,
    ScanCoverage,
    merge_coverage,
    resolve_scan_window,
    scan_events,
)
from trellis.stores.base.trace import as_utc

if TYPE_CHECKING:
    from trellis.stores.base.event_log import Event, EventLog

logger = structlog.get_logger(__name__)

#: Minimum attributed packs before a ratio is stated rather than
#: suppressed. Matches ``write_health._MIN_ATTEMPTS_FOR_RATE`` — the
#: house precedent for "below this a rate is not a measurement" — so the
#: two coverage surfaces apply one standard.
MIN_ATTRIBUTED_PACKS = 5

#: Reason slug attached when a cell is below :data:`MIN_ATTRIBUTED_PACKS`.
SUPPRESSED_THIN_SAMPLE = "below_min_attributed_packs"

#: Reason slug for a conditional fraction whose denominator is empty —
#: nothing in the cell got a verdict at all, so ``helpful / judged`` is
#: undefined rather than zero.
SUPPRESSED_NO_JUDGED_TOKENS = "no_judged_tokens"

#: Reason slug for an ``implicit`` ratio computed over fewer than
#: :data:`MIN_ATTRIBUTED_PACKS` packs. Named for what it counts: the
#: ``implicit`` population is every attributable pack, graded or not.
SUPPRESSED_THIN_PACK_SAMPLE = "below_min_packs"

#: Fetched-and-graded servings below which ``P(helpful | fetched)`` and the
#: base rate it is read against are withheld. Thirty is the usual floor under
#: which a proportion is a few anecdotes; the counts are reported either way.
MIN_FETCH_OVERLAP = 30

#: Reason slug for an agreement pair withheld under :data:`MIN_FETCH_OVERLAP`.
SUPPRESSED_THIN_FETCH_OVERLAP = "below_min_fetch_overlap"

#: A pack counts as re-retrieved when another pack in the same ``session_id``
#: was assembled within this many minutes after it (inclusive). Stated in the
#: report as ``re_retrieval_window_minutes`` so the figure is never read
#: without it. Chosen, not measured: a long session runs several tasks, and a
#: wider window folds a new task's first retrieval in as a failure of the last.
RE_RETRIEVAL_WINDOW_MINUTES = 30

#: ``by_tier`` buckets. A served row records its tier in exactly three ways
#: (see :func:`served_tier`); a row none of them covers is ``unknown``, and
#: the tier is never inferred from rank.
TIER_BODY = "body"
TIER_POINTER = "pointer"
TIER_UNKNOWN = "unknown"
_TIERS = (TIER_BODY, TIER_POINTER, TIER_UNKNOWN)

_DEFAULT_EVENT_LIMIT = DEFAULT_SCAN_LIMIT


# ``NO_NAMESPACE`` and ``item_namespace`` moved to
# :mod:`trellis.feedback.attribution` (#574) so the learning join and the
# health surface can partition stray citations with the same vocabulary;
# both sit below ``retrieve`` in the import graph. They are re-exported
# from here, where the ``by_item_namespace`` axis introduced them, and
# ``__all__`` at the foot of this module still names both.


#: ``by_graph_selection`` bucket for a graph-axis serving whose row carries no
#: ``graph_selection`` stamp — a pack assembled before the stamp existed.
#: Named rather than folded into ``recency_window``: the stamp's absence says
#: nothing about which way the axis chose.
GRAPH_SELECTION_UNSTAMPED = "(graph, no stamp)"

#: ``PACK_ASSEMBLED.graph_seed_namespaces_state`` on a pack built with the
#: default namespace list because the configured one was unusable. Spelled
#: here, not imported, because ``trellis.retrieve.builder_factory`` imports
#: this module through ``feedback_prior``; a test pins it to
#: ``builder_factory.GRAPH_SEED_NAMESPACES_INVALID``.
GRAPH_SEED_NAMESPACES_FALLBACK_STATE = "invalid_fallback_default"

#: ``by_graph_selection`` bucket for every serving that did not come from the
#: graph axis. Its only job is to make the buckets sum to the total, so a
#: reader can see the graph axis's share rather than assume it.
GRAPH_SELECTION_NOT_GRAPH = "(not graph axis)"

#: Bucket order, fixed so the JSON has one shape and an empty bucket reads as
#: "no servings" rather than as a missing key. A stamp outside this list
#: (a value a later build adds) gets its own bucket after them.
_GRAPH_SELECTION_BUCKETS = (
    GRAPH_SELECTION_RECENCY_WINDOW,
    GRAPH_SELECTION_SEEDED,
    GRAPH_SELECTION_CALLER_SEEDED,
    GRAPH_SELECTION_UNSTAMPED,
    GRAPH_SELECTION_NOT_GRAPH,
)


def graph_selection_bucket(row: Mapping[str, Any]) -> str:
    """The ``by_graph_selection`` bucket for one ``injected_items[]`` row.

    The stamp decides when there is one: only graph items carry it, so it is
    the sharper signal than ``strategy_source`` (an id retrieved by two axes
    is attributed to whichever won dedup). Without a stamp, a
    ``strategy_source`` of the graph axis is :data:`GRAPH_SELECTION_UNSTAMPED`
    and anything else is :data:`GRAPH_SELECTION_NOT_GRAPH`.
    """
    stamp = row.get("graph_selection")
    if isinstance(stamp, str) and stamp.strip():
        return stamp.strip()
    if row.get("strategy_source") == GRAPH_STRATEGY_NAME:
        return GRAPH_SELECTION_UNSTAMPED
    return GRAPH_SELECTION_NOT_GRAPH


#: ``by_graph_seed_namespace`` bucket for a graph serving whose row records no
#: seed path: a pack assembled before
#: :data:`~trellis.retrieve.strategies.GRAPH_SEED_NAMESPACE_KEY` existed.
#: Counted, never dropped, so the buckets still sum to the total.
GRAPH_SEED_NAMESPACE_UNRECORDED = "unrecorded"

#: ``by_graph_seed_namespace`` bucket for a recency-window serving: no seed
#: reached it, so it has no seed path by design rather than by age.
GRAPH_SEED_NAMESPACE_UNSEEDED = "(recency window)"

#: Bucket order for ``by_graph_seed_namespace``, fixed for the reason
#: :data:`_GRAPH_SELECTION_BUCKETS` is. The five namespaces are
#: :data:`~trellis.retrieve.strategies.DEFAULT_SEED_NAMESPACES`; a recorded
#: path outside this list gets its own bucket after them.
_GRAPH_SEED_NAMESPACE_BUCKETS = (
    *DEFAULT_SEED_NAMESPACES,
    SEED_PATH_ALIAS,
    SEED_PATH_CALLER,
    SEED_PATH_SEED_IDS,
    SEED_PATH_BARE_ID,
    SEED_PATH_UNATTRIBUTED,
    GRAPH_SEED_NAMESPACE_UNRECORDED,
    GRAPH_SEED_NAMESPACE_UNSEEDED,
    GRAPH_SELECTION_NOT_GRAPH,
)


def graph_seed_namespace_bucket(row: Mapping[str, Any]) -> str:
    """The ``by_graph_seed_namespace`` bucket for one ``injected_items[]`` row.

    A row that is not from the graph axis is
    :data:`GRAPH_SELECTION_NOT_GRAPH`, as in :func:`graph_selection_bucket`,
    whatever it carries, and a recency-window row is
    :data:`GRAPH_SEED_NAMESPACE_UNSEEDED`, since no seed reached it. For any
    other graph row the recorded seed path decides when there is one, and a
    row without one is :data:`GRAPH_SEED_NAMESPACE_UNRECORDED`.
    """
    selection = graph_selection_bucket(row)
    # A row not from the graph axis has no seed path, whatever it carries.
    if selection == GRAPH_SELECTION_NOT_GRAPH:
        return GRAPH_SELECTION_NOT_GRAPH
    # No seed reached a recency-window item, so nothing it carries is a path.
    if selection == GRAPH_SELECTION_RECENCY_WINDOW:
        return GRAPH_SEED_NAMESPACE_UNSEEDED
    recorded = row.get(GRAPH_SEED_NAMESPACE_KEY)
    if isinstance(recorded, str) and recorded.strip():
        return recorded.strip()
    return GRAPH_SEED_NAMESPACE_UNRECORDED


class GraphSelectionBreakdown(TrellisModel):
    """Citations per serving for one ``graph_selection`` bucket (#961), or
    one recorded seed-namespace bucket (``by_graph_seed_namespace``).

    Counted per ``(pack_id, item_id)`` **serving**, the unit
    :mod:`trellis.retrieve.pack_replay` counts in, not per token: the
    question is whether the unseeded recency window draws unhelpful verdicts,
    and a token weighting would let one long excerpt outvote ten short ones.
    Every serving in an attributed pack is exactly one of helpful, unhelpful
    or unjudged (helpful wins a contradictory pair), so the three counts sum
    to :attr:`servings` and the three rates to 1.

    Rates are refused below :data:`MIN_ATTRIBUTED_PACKS` attributed packs, as
    every other cell is; the counts are never refused.
    """

    key: str
    #: Attributed packs contributing at least one serving to this bucket.
    attributed_packs: int = 0
    #: **The ``n``.** ``(pack, item)`` servings in attributed packs.
    servings: int = 0
    helpful_servings: int = 0
    unhelpful_servings: int = 0
    #: Servings no grader named. No verdict, not an unhelpful one.
    unjudged_servings: int = 0
    #: ``helpful_servings / servings``, ``None`` when suppressed or empty.
    helpful_per_serving: float | None = None
    unhelpful_per_serving: float | None = None
    unjudged_per_serving: float | None = None
    suppressed: bool = False
    suppressed_reason: str = ""
    #: Of :attr:`unjudged_servings`, those a grader named ignored. Report-only.
    ignored_servings: int = 0
    #: ``ignored_servings / servings``, refused when the other rates are.
    ignored_per_serving: float | None = None


class ValueBreakdown(TrellisModel):
    """One axis cell — a strategy, item type, or intent family.

    Suppression is per-cell and independent of the headline: a corpus can
    have enough attributed packs overall to state a global fraction while
    every intent family in it is too thin to state its own.
    """

    key: str
    #: Attributed packs contributing at least one item to this cell. The
    #: ``n`` for this cell's fraction, and the value the suppression
    #: threshold is applied to.
    attributed_packs: int = 0
    injected_tokens: int = 0
    helpful_tokens: int = 0
    unhelpful_tokens: int = 0
    unjudged_tokens: int = 0
    #: ``helpful_tokens + unhelpful_tokens`` — the tokens that got a
    #: verdict, and the denominator of the conditional reading.
    judged_tokens: int = 0
    #: ``helpful_tokens / injected_tokens``, or ``None`` when suppressed.
    #: The pessimistic end: every ungraded token counted as not-useful.
    useful_token_fraction: float | None = None
    #: ``(helpful_tokens + unjudged_tokens) / injected_tokens`` — the
    #: optimistic end. ``useful_token_fraction`` and this bracket the
    #: truth, and the gap between them is :attr:`unjudged_token_fraction`.
    useful_token_fraction_upper_bound: float | None = None
    #: ``helpful_tokens / judged_tokens``. ``None`` when suppressed **or**
    #: when nothing in this cell was graded — an undefined ratio, not a
    #: zero. Judgement coverage varies by more than 1.5x across strategies
    #: on the reference corpus, which is what this per-cell field exists
    #: to expose.
    useful_token_fraction_judged: float | None = None
    #: ``unjudged_tokens / injected_tokens`` — this cell's share of the
    #: bucket nobody graded.
    unjudged_token_fraction: float | None = None
    #: ``judged_tokens / injected_tokens`` — how much of this cell the
    #: conditional reading rests on.
    judged_token_coverage: float | None = None
    suppressed: bool = False
    suppressed_reason: str = ""
    #: Of :attr:`unjudged_tokens`, those on servings a grader named ignored.
    #: Report-only; see the module docstring.
    ignored_tokens: int = 0


class TierBreakdown(TrellisModel):
    """The headline's own population, split by how an item was served.

    Same population, same token charge and same verdict rule as
    ``useful_token_fraction``, so the three tiers sum to the headline's
    ``injected_tokens`` / ``helpful_tokens`` / ``unhelpful_tokens`` /
    ``unjudged_tokens`` (pinned by test). A pointer still counts as a served
    token, at the cost the pack charged for it; this split exists to show how
    much of the unjudged tail is pointers.

    ``unknown`` is a row whose tier the payload does not record (see
    :func:`served_tier`). It is never filled in from rank.

    Fractions are refused, as the headline's are, below
    :data:`MIN_ATTRIBUTED_PACKS`; the counts are not.
    """

    tier: str
    #: ``(pack, item)`` servings in attributed packs.
    items: int = 0
    helpful_items: int = 0
    unhelpful_items: int = 0
    unjudged_items: int = 0
    injected_tokens: int = 0
    helpful_tokens: int = 0
    unhelpful_tokens: int = 0
    unjudged_tokens: int = 0
    #: ``unjudged_tokens / injected_tokens`` within this tier.
    unjudged_token_fraction: float | None = None
    #: This tier's ``unjudged_tokens`` over the report's: which tier the
    #: unjudged tail is made of.
    share_of_unjudged_tokens: float | None = None
    suppressed: bool = False
    suppressed_reason: str = ""
    #: Of :attr:`unjudged_items` / :attr:`unjudged_tokens`, the servings a
    #: grader named ignored. Report-only.
    ignored_items: int = 0
    ignored_tokens: int = 0


class ImplicitSignals(TrellisModel):
    """What the agent did that it was never asked to grade, beside the grades.

    **Report-only, and never merged into** ``useful_token_fraction``. A fetch
    is a positive hint about one item and a re-retrieval is a weak hint about
    one pack. Neither is a verdict, and *no fetch* says nothing: an item
    nobody opened is not an unhelpful one, so nothing here may be read as
    demotion evidence (AGENTS.md: "Demotion requires evidence of
    unhelpfulness, never absence of evidence of helpfulness").

    **Population.** Every attributable pack in the window, graded or not,
    because the point is the tail the explicit metric cannot see. That is
    wider than the headline's (attributed packs only), so :attr:`packs`,
    :attr:`injected_tokens` and :attr:`unjudged_tokens` here are this block's
    own and are not the report's fields of the same name.

    **Fetch.** ``PACK_ITEMS_FETCHED.served_item_ids`` joined to a served row
    by ``(pack_id, item_id)``; the ids the call asked for but did not get
    (omitted, not found) are not fetches. A ``(pack, item)`` fetched twice
    counts once. One that cannot join is counted in :attr:`fetch_unjoined`,
    by reason, and never dropped. A fetch naming a held-out pack cannot be
    told from one naming a pack outside the window (the join drops withheld
    packs before this module sees them), so it lands in
    ``fetch_unjoined_pack_not_in_window``; nothing here is split by arm.

    **Agreement.** For servings both fetched and graded, ``P(helpful |
    fetched)`` beside the base ``P(helpful)`` over every graded serving,
    each with its counts. The base includes the fetched servings. Both
    ratios are withheld together below :data:`MIN_FETCH_OVERLAP`.

    **Re-retrieval.** Pack-level and weak: the same ``session_id`` assembled
    another pack within :data:`RE_RETRIEVAL_WINDOW_MINUTES`. It may mean the
    first pack was not enough or that the task changed. Packs with no
    ``session_id`` cannot be tested and are counted apart.
    """

    # -- Population ----------------------------------------------------
    packs: int = 0
    injected_tokens: int = 0
    #: Tokens on servings nobody graded, over :attr:`packs`.
    unjudged_tokens: int = 0

    # -- Fetch -----------------------------------------------------------
    fetch_events: int = 0
    fetched_items: int = 0
    #: Tokens the packs charged for the fetched servings (the same unit as
    #: :attr:`injected_tokens`), not the size of the bodies fetched.
    fetched_tokens: int = 0
    #: ``fetched_tokens / injected_tokens``; ``None`` when refused.
    fetched_token_fraction: float | None = None
    #: Fetched tokens nobody graded: how far the signal reaches into the
    #: unjudged tail.
    fetched_unjudged_tokens: int = 0
    #: ``fetched_unjudged_tokens / unjudged_tokens``; ``None`` when refused.
    fetched_unjudged_token_share: float | None = None
    #: Distinct ``(pack, item)`` fetches that joined to no served row. The sum
    #: of the three reasons below.
    fetch_unjoined: int = 0
    fetch_unjoined_no_pack: int = 0
    fetch_unjoined_pack_not_in_window: int = 0
    fetch_unjoined_item_not_served: int = 0
    #: Distinct ``(pack, item)`` fetches of an item the pack did not serve
    #: but listed in its ``nearby`` section (:mod:`trellis.retrieve.nearby`).
    #: Joined, so not in :attr:`fetch_unjoined`, and not in
    #: :attr:`fetched_items` either: no served row, so no tokens to charge.
    #: Every pack surface returns the section, but a caller may not print it
    #: (a REST client reading only ``items``), so a joined fetch does not
    #: prove the agent saw the section.
    fetch_joined_nearby: int = 0
    fetch_suppressed: bool = False
    fetch_suppressed_reason: str = ""
    #: Coverage of the ``PACK_ITEMS_FETCHED`` read. Its own field: merging it
    #: into the report's ``scan`` would change a field that must not move.
    fetch_scan: ScanCoverage = Field(default_factory=ScanCoverage)

    # -- Agreement on the overlap ----------------------------------------
    #: Servings with a helpful or unhelpful verdict, over :attr:`packs`.
    graded_servings: int = 0
    graded_helpful_servings: int = 0
    #: Servings both fetched and graded: the overlap the floor applies to.
    fetched_graded_servings: int = 0
    fetched_graded_helpful_servings: int = 0
    min_fetch_overlap: int = MIN_FETCH_OVERLAP
    #: ``graded_helpful_servings / graded_servings``; ``None`` when withheld.
    p_helpful: float | None = None
    #: ``fetched_graded_helpful_servings / fetched_graded_servings``.
    p_helpful_given_fetched: float | None = None
    agreement_suppressed: bool = False
    agreement_suppressed_reason: str = ""

    # -- Re-retrieval ----------------------------------------------------
    re_retrieval_window_minutes: int = RE_RETRIEVAL_WINDOW_MINUTES
    #: Packs followed by another pack in the same session within the window.
    #: A weak signal, pack-level only.
    re_retrieved_packs: int = 0
    packs_with_session: int = 0
    packs_without_session: int = 0

    #: Caveats that travel with the block. Separate from the report's
    #: ``notes``, which must not change.
    notes: list[str] = Field(default_factory=list)


class PackValueReport(TrellisModel):
    """Value density of served context over a window, with its coverage.

    Read :attr:`useful_token_fraction` only together with
    :attr:`attributed_packs`. The fraction is a lower bound on usefulness
    (see :attr:`unjudged_tokens`) and a measure of serving precision, not
    of benefit.
    """

    window_days: int

    # -- Coverage: what the ratio was computed over --------------------
    #: All ``PACK_ASSEMBLED`` events in the window.
    packs: int = 0
    #: Packs emitting ``sections`` and no ``injected_items[]`` (assembled
    #: before #958, or withheld). Excluded from every ratio — they carry no
    #: per-item rows to attribute.
    sectioned_packs_excluded: int = 0
    #: Packs carrying ``injected_items[]`` — the attributable population,
    #: flat and (since #958) sectioned alike. The name is historical.
    flat_packs: int = 0
    feedback_events: int = 0
    #: Feedback naming a ``pack_id`` — where citation is possible at all.
    pack_targeted_feedback: int = 0
    #: Of those, events citing at least one item.
    pack_targeted_attributed: int = 0
    #: Pack-targeted feedback citing nothing. Absence of signal, not
    #: evidence of a useless pack; excluded from the ratios.
    pack_targeted_uncited: int = 0
    #: Pack-targeted feedback whose ``pack_id`` matched no pack in the
    #: window — usually a pack assembled before it starts.
    pack_targeted_unjoined: int = 0
    #: **The ``n`` for every ratio below.** Distinct flat packs that both
    #: joined and were cited.
    attributed_packs: int = 0
    #: The threshold below which ratios are refused, stated so a reader
    #: never has to guess what "too few" meant.
    min_attributed_packs: int = MIN_ATTRIBUTED_PACKS

    # -- Item-level: the headline --------------------------------------
    injected_tokens: int = 0
    helpful_tokens: int = 0
    unhelpful_tokens: int = 0
    #: Tokens on items the caller never mentioned. Not "unhelpful" —
    #: no verdict was given. This bucket is why the headline is a lower
    #: bound rather than a point estimate.
    unjudged_tokens: int = 0
    #: ``helpful_tokens + unhelpful_tokens`` — tokens that got a verdict.
    judged_tokens: int = 0
    #: ``helpful_tokens / injected_tokens``. ``None`` when suppressed.
    #: **The headline, and deliberately unchanged by #364**: the
    #: pessimistic end of the interval, with every ungraded token counted
    #: as not-useful. Read it together with
    #: :attr:`useful_token_fraction_upper_bound`.
    useful_token_fraction: float | None = None
    unhelpful_token_fraction: float | None = None
    unjudged_token_fraction: float | None = None
    #: ``(helpful_tokens + unjudged_tokens) / injected_tokens``. The
    #: optimistic end: every ungraded token counted as useful. Nothing
    #: this analyzer can see distinguishes the two ends, so the pair is
    #: the measurement and either one alone is an assertion.
    useful_token_fraction_upper_bound: float | None = None
    #: ``helpful_tokens / judged_tokens`` — the conditional reading, over
    #: the tokens that actually got a verdict. ``None`` when suppressed or
    #: when ``judged_tokens`` is zero. **Not a substitute for the
    #: headline**: applying it to the ungraded tokens assumes they are
    #: missing at random, and they are not (#364).
    useful_token_fraction_judged: float | None = None
    #: ``judged_tokens / injected_tokens`` — the share of the population
    #: :attr:`useful_token_fraction_judged` actually rests on. Publish the
    #: conditional without this and a 3%-coverage ratio reads like a
    #: 90%-coverage one.
    judged_token_coverage: float | None = None
    #: Why :attr:`useful_token_fraction_judged` is ``None``, when it is:
    #: :data:`SUPPRESSED_THIN_SAMPLE` or
    #: :data:`SUPPRESSED_NO_JUDGED_TOKENS`.
    judged_suppressed_reason: str = ""
    suppressed: bool = False
    suppressed_reason: str = ""

    # -- Scan coverage: what the event-log cap did to this report -------
    #: Whether the underlying EventLog reads hit their cap, and what that
    #: excluded (#374). A truncated report is computed over a shorter
    #: window than :attr:`window_days` claims; ``scan.covered_since`` names
    #: where its evidence actually begins.
    scan: ScanCoverage = Field(default_factory=ScanCoverage)

    # -- Citation hygiene ----------------------------------------------
    #: Ids a caller cited that the pack did not serve — verdicts the
    #: learning join has nowhere to put, so they are surfaced rather
    #: than dropped. Counted per **(pack, distinct cited id)** after
    #: unioning a pack's graders, which is what makes it a property of
    #: the delivery; ``analyze health`` counts the same strays per
    #: *(feedback event, cited id)*, so on a pack graded twice the two
    #: surfaces can differ. They do not today (14 and 14 on the
    #: reference corpus, measured 2026-09-16): the one double-graded
    #: pack carries no stray.
    #:
    #: Mechanism, re-measured 2026-09-16 over all 699 citations: **13 of
    #: 14 name an id the same pack DID serve**, under a different
    #: namespace prefix — 9 with one added (``entity:trace:X`` for a
    #: served ``trace:X``) and 4 with one dropped (``af366b3f2378948d``
    #: for a served ``capture:claude-code:af366b3f2378948d``). Only the
    #: remaining 1 named something the pack never carried. The earlier
    #: wording here described the first 9 and missed the mirror case.
    #: See :func:`trellis.feedback.attribution.stray_shape`; the shapes
    #: are counted, never joined on.
    cited_ids_not_served: int = 0

    # -- Dollars --------------------------------------------------------
    model: str = ""
    price_per_mtok: float = 0.0
    price_source: str = ""
    #: Priced :attr:`injected_tokens` across attributed packs.
    injected_dollars: float = 0.0
    #: Distinct items cited helpful across attributed packs.
    distinct_helpful_items: int = 0
    #: ``injected_dollars / distinct_helpful_items``: what one useful item
    #: cost, counting everything served alongside it. ``None`` when
    #: suppressed or when nothing was cited helpful.
    dollars_per_cited_item: float | None = None

    # -- Call-level: response cost, joined on the new ``pack_id`` -------
    #: ``TOKEN_TRACKED`` events in the window.
    response_events: int = 0
    #: Of those, events carrying a ``pack_id``. Zero for any event
    #: written before that field existed, which is why the coverage is
    #: reported rather than assumed.
    response_events_with_pack_id: int = 0
    response_pack_id_coverage: float = 0.0
    #: Attributed packs for which a response-token measurement exists.
    attributed_packs_with_response_tokens: int = 0
    #: Rendered response tokens across those packs — the true injected
    #: cost, including markdown scaffolding ``estimated_tokens`` omits.
    response_tokens_attributed: int = 0
    response_dollars_attributed: float = 0.0
    #: ``response_dollars_attributed / distinct_helpful_items``, over the
    #: covered subset only. ``None`` until response coverage exists.
    response_dollars_per_cited_item: float | None = None

    # -- Axes ------------------------------------------------------------
    by_strategy: list[ValueBreakdown] = Field(default_factory=list)
    by_item_type: list[ValueBreakdown] = Field(default_factory=list)
    #: Keyed by :func:`item_namespace` — the ``<namespace>:`` prefix on the
    #: item id. Separates the populations :attr:`by_item_type` collapses:
    #: every graph-strategy row is ``item_type="entity"``, so a name-only
    #: ``artifact:`` stub and a curated entity share a cell there and are
    #: reported as their average (#298).
    by_item_namespace: list[ValueBreakdown] = Field(default_factory=list)
    by_intent_family: list[ValueBreakdown] = Field(default_factory=list)
    #: Servings split by ``injected_items[].graph_selection`` (#961), in the
    #: fixed order of :data:`_GRAPH_SELECTION_BUCKETS`, so the graph axis's
    #: recency window can be read against its seeded alternatives. Counts
    #: servings, not tokens; see :class:`GraphSelectionBreakdown`.
    by_graph_selection: list[GraphSelectionBreakdown] = Field(default_factory=list)
    #: The same servings split by ``injected_items[].graph_seed_namespace``,
    #: the seed path that reached a seeded graph item, in the fixed order of
    #: :data:`_GRAPH_SEED_NAMESPACE_BUCKETS`. A graph row with no recorded
    #: path (packs from before it existed) is counted under
    #: :data:`GRAPH_SEED_NAMESPACE_UNRECORDED`, never dropped, so the buckets
    #: sum to :attr:`attributed_servings` as well.
    by_graph_seed_namespace: list[GraphSelectionBreakdown] = Field(default_factory=list)
    #: ``(pack, item)`` servings in attributed packs — the total every
    #: :attr:`by_graph_selection` bucket sums to.
    attributed_servings: int = 0

    #: Machine-readable caveats a renderer must not drop.
    notes: list[str] = Field(default_factory=list)

    #: Fetch and re-retrieval signals, beside the explicit grades and never
    #: merged into them. Report-only: see :class:`ImplicitSignals`.
    implicit: ImplicitSignals = Field(default_factory=ImplicitSignals)
    #: The headline's population split by ``body`` / ``pointer`` /
    #: ``unknown``, in that order. Empty only on a report built by hand.
    by_tier: list[TierBreakdown] = Field(default_factory=list)

    #: What produced the token counts, for auditability — the same ~4
    #: chars/token heuristic ``trellis analyze cost`` prices.
    estimator: str = "estimate_4_chars_per_token"

    # -- The ignored verdict (report-only; see the module docstring) -----
    #: Of :attr:`unjudged_tokens`, the tokens on servings a grader named in
    #: ``ignored_item_ids`` and no grader named helpful or unhelpful.
    ignored_tokens: int = 0
    #: ``ignored_tokens / injected_tokens``. ``None`` when suppressed.
    ignored_token_fraction: float | None = None
    #: ``helpful_tokens / (judged_tokens + ignored_tokens)``: the conditional
    #: reading over every token a grader said anything about. ``None`` when
    #: suppressed or when that denominator is zero.
    #: :attr:`useful_token_fraction_judged` keeps its own denominator.
    useful_token_fraction_judged_with_ignored: float | None = None
    #: Feedback events whose payload carries an ``ignored_item_ids`` list at
    #: all (an empty one included). Zero means "not recorded", not "none
    #: ignored": the writer omits the key when it has no ids.
    feedback_rows_with_ignored_field: int = 0
    #: Pack-targeted feedback citing ignored ids and no helpful or unhelpful
    #: one: a subset of :attr:`pack_targeted_uncited`, whose packs are not
    #: attributed and so are in no token count above.
    pack_targeted_ignored_only: int = 0

    #: Packs in the window whose ``PACK_ASSEMBLED`` carries
    #: ``graph_seed_namespaces_state`` = ``invalid_fallback_default``: the
    #: configured ``TRELLIS_GRAPH_SEED_NAMESPACES`` was unusable, so the pack
    #: was built with the default list. Every pack in the window counts, held
    #: out ones excepted, attributed or not. Report-only.
    graph_seed_namespaces_fallback_packs: int = 0


def _fraction(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def _finalize(cell: ValueBreakdown) -> ValueBreakdown:
    """Apply the suppression rule and both bound readings to one axis cell."""
    cell.judged_tokens = cell.helpful_tokens + cell.unhelpful_tokens
    if cell.attributed_packs < MIN_ATTRIBUTED_PACKS:
        cell.suppressed = True
        cell.suppressed_reason = SUPPRESSED_THIN_SAMPLE
        cell.useful_token_fraction = None
        cell.useful_token_fraction_upper_bound = None
        cell.useful_token_fraction_judged = None
        cell.unjudged_token_fraction = None
        cell.judged_token_coverage = None
        return cell
    cell.useful_token_fraction = _fraction(cell.helpful_tokens, cell.injected_tokens)
    cell.useful_token_fraction_upper_bound = _fraction(
        cell.helpful_tokens + cell.unjudged_tokens, cell.injected_tokens
    )
    # ``_fraction`` already returns None on a zero denominator, which is
    # exactly the "nothing here was graded" case: undefined, not zero.
    cell.useful_token_fraction_judged = _fraction(
        cell.helpful_tokens, cell.judged_tokens
    )
    cell.unjudged_token_fraction = _fraction(cell.unjudged_tokens, cell.injected_tokens)
    cell.judged_token_coverage = _fraction(cell.judged_tokens, cell.injected_tokens)
    return cell


def _sorted_cells(cells: dict[str, ValueBreakdown]) -> list[ValueBreakdown]:
    """Largest denominator first — the axis worth trimming leads."""
    return [
        _finalize(cell)
        for cell in sorted(cells.values(), key=lambda c: -c.injected_tokens)
    ]


def summarize_pack_value(
    event_log: EventLog,
    *,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    model: str | None = None,
    price_per_mtok: float | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
) -> PackValueReport:
    """Compute serving precision and cost-per-cited-item over a window.

    Args:
        event_log: Operational event log holding ``PACK_ASSEMBLED``,
            ``FEEDBACK_RECORDED`` and ``TOKEN_TRACKED``.
        days: Look-back window. Defaults to 30 — attributed packs are
            rare enough that a 7-day window is almost always suppressed.
        limit: Per-event-type scan limit.
        model: Consuming model for pricing (else ``TRELLIS_COST_MODEL``).
        price_per_mtok: Explicit input price override, USD/Mtok.
        since: Explicit window start; overrides ``days``. Default ``None``.
        until: Window end (exclusive). Default ``None``: open-ended, as ever.

    Returns:
        A :class:`PackValueReport`. Ratios are ``None`` — never ``0.0``
        — when the sample is too thin to state one, so a reader cannot
        mistake "refused" for "measured zero".
    """
    since, until = resolve_scan_window(days, since=since, until=until)
    # The event-keeping form of the join ``join_pack_feedback_with_coverage``
    # projects, so the pack payloads below are exactly what that function
    # returns and the re-retrieval signal can read ``occurred_at``. One scan
    # either way: the held-out packs, and the feedback naming them, are
    # dropped inside it.
    feedback_events, pack_events, pack_event_count, join_coverage = (
        join_pack_events_with_coverage(event_log, since=since, limit=limit, until=until)
    )
    pack_payloads = {
        pack_id: event.payload or {} for pack_id, event in pack_events.items()
    }

    # A pack with no per-item rows (a sectioned pack from before #958, or a
    # withheld one) is separated before any ratio touches it; say how many.
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload)
    }
    sectioned = sum(
        1
        for payload in pack_payloads.values()
        if is_sectioned_payload(payload) and not has_served_rows(payload)
    )

    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    families_by_pack = verdicts["families"]
    pack_targeted = verdicts["targeted"]
    pack_targeted_attributed = verdicts["targeted_attributed"]
    pack_targeted_unjoined = verdicts["targeted_unjoined"]

    attributed_ids = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))
    ignored = _collect_ignored(feedback_events, flat_packs)

    tally = _accumulate(
        attributed_ids,
        flat_packs=flat_packs,
        helpful_by_pack=helpful_by_pack,
        unhelpful_by_pack=unhelpful_by_pack,
        families_by_pack=families_by_pack,
        ignored_by_pack=ignored.by_pack,
    )
    totals = tally["totals"]
    by_strategy = tally["by_strategy"]
    by_item_type = tally["by_item_type"]
    by_namespace = tally["by_item_namespace"]
    by_graph_selection = tally["by_graph_selection"]
    by_tier = tally["by_tier"]
    by_family = tally["by_family"]
    distinct_helpful = tally["distinct_helpful"]
    cited_not_served = tally["cited_not_served"]
    cited_not_served_shapes = tally["cited_not_served_shapes"]

    attributed_packs = len(attributed_ids)
    injected = totals["injected"]
    judged = totals["helpful"] + totals["unhelpful"]
    unjudged = injected - judged
    thin = attributed_packs < MIN_ATTRIBUTED_PACKS
    judged_reason = ""
    if thin:
        judged_reason = SUPPRESSED_THIN_SAMPLE
    elif not judged:
        judged_reason = SUPPRESSED_NO_JUDGED_TOKENS

    implicit = _implicit_signals(
        event_log,
        pack_events=pack_events,
        pack_payloads=pack_payloads,
        flat_packs=flat_packs,
        helpful_by_pack=helpful_by_pack,
        unhelpful_by_pack=unhelpful_by_pack,
        since=since,
        until=until,
        limit=limit,
    )

    resolved_model, price, price_source = resolve_pricing(model, price_per_mtok)
    injected_dollars = estimate_dollars(injected, price)

    response = _response_token_join(
        event_log,
        since=since,
        until=until,
        limit=limit,
        attributed_ids=set(attributed_ids),
    )
    response_dollars = estimate_dollars(response["tokens"], price)
    scan = merge_coverage(join_coverage, response["coverage_scan"])

    report = PackValueReport(
        window_days=days,
        packs=pack_event_count,
        sectioned_packs_excluded=sectioned,
        flat_packs=len(flat_packs),
        feedback_events=len(feedback_events),
        pack_targeted_feedback=pack_targeted,
        pack_targeted_attributed=pack_targeted_attributed,
        pack_targeted_uncited=pack_targeted - pack_targeted_attributed,
        pack_targeted_unjoined=pack_targeted_unjoined,
        attributed_packs=attributed_packs,
        injected_tokens=injected,
        helpful_tokens=totals["helpful"],
        unhelpful_tokens=totals["unhelpful"],
        unjudged_tokens=unjudged,
        judged_tokens=judged,
        useful_token_fraction=(
            None if thin else _fraction(totals["helpful"], injected)
        ),
        unhelpful_token_fraction=(
            None if thin else _fraction(totals["unhelpful"], injected)
        ),
        unjudged_token_fraction=None if thin else _fraction(unjudged, injected),
        useful_token_fraction_upper_bound=(
            None if thin else _fraction(totals["helpful"] + unjudged, injected)
        ),
        useful_token_fraction_judged=(
            None if judged_reason else _fraction(totals["helpful"], judged)
        ),
        judged_token_coverage=None if thin else _fraction(judged, injected),
        judged_suppressed_reason=judged_reason,
        suppressed=thin,
        suppressed_reason=SUPPRESSED_THIN_SAMPLE if thin else "",
        scan=scan,
        cited_ids_not_served=cited_not_served,
        model=resolved_model,
        price_per_mtok=price,
        price_source=price_source,
        injected_dollars=round(injected_dollars, 6),
        distinct_helpful_items=len(distinct_helpful),
        dollars_per_cited_item=(
            None
            if thin or not distinct_helpful
            else round(injected_dollars / len(distinct_helpful), 6)
        ),
        response_events=response["events"],
        response_events_with_pack_id=response["with_pack_id"],
        response_pack_id_coverage=response["coverage"],
        attributed_packs_with_response_tokens=response["packs_covered"],
        response_tokens_attributed=response["tokens"],
        response_dollars_attributed=round(response_dollars, 6),
        response_dollars_per_cited_item=(
            None
            if thin or not distinct_helpful or not response["packs_covered"]
            else round(response_dollars / len(distinct_helpful), 6)
        ),
        by_strategy=_sorted_cells(by_strategy),
        by_item_type=_sorted_cells(by_item_type),
        by_item_namespace=_sorted_cells(by_namespace),
        by_intent_family=_sorted_cells(by_family),
        by_graph_selection=by_graph_selection,
        by_graph_seed_namespace=tally["by_graph_seed_namespace"],
        attributed_servings=sum(cell.servings for cell in by_graph_selection),
        implicit=implicit,
        by_tier=_finalize_tiers(by_tier, thin=thin, unjudged=unjudged),
        ignored_tokens=totals["ignored"],
        ignored_token_fraction=(
            None if thin else _fraction(totals["ignored"], injected)
        ),
        useful_token_fraction_judged_with_ignored=(
            None if thin else _fraction(totals["helpful"], judged + totals["ignored"])
        ),
        feedback_rows_with_ignored_field=ignored.rows_with_field,
        pack_targeted_ignored_only=ignored.targeted_only,
        graph_seed_namespaces_fallback_packs=sum(
            1
            for payload in pack_payloads.values()
            if payload.get("graph_seed_namespaces_state")
            == GRAPH_SEED_NAMESPACES_FALLBACK_STATE
        ),
        notes=_build_notes(
            attributed_packs=attributed_packs,
            sectioned=sectioned,
            cited_not_served=cited_not_served,
            cited_not_served_shapes=cited_not_served_shapes,
            unjudged=unjudged,
            injected=injected,
            judged=judged,
            helpful=totals["helpful"],
            scan=scan,
            response=response,
            unstamped_graph_servings=next(
                (
                    cell.servings
                    for cell in by_graph_selection
                    if cell.key == GRAPH_SELECTION_UNSTAMPED
                ),
                0,
            ),
        ),
    )
    logger.debug(
        "pack_value_summarized",
        window_days=days,
        attributed_packs=attributed_packs,
        useful_token_fraction=report.useful_token_fraction,
        suppressed=thin,
    )
    return report


def collect_pack_verdicts(
    feedback_events: list[Any],
    flat_packs: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Fold every pack-targeted feedback event into per-pack verdict sets.

    Verdicts are unioned per pack: two graders on one pack are two
    witnesses to the same delivery, not two deliveries, so the pack's
    tokens must not be counted twice.
    """
    helpful_by_pack: dict[str, set[str]] = defaultdict(set)
    unhelpful_by_pack: dict[str, set[str]] = defaultdict(set)
    families_by_pack: dict[str, str] = {}
    targeted = targeted_attributed = targeted_unjoined = 0

    for feedback in iter_feedback_rows(feedback_events):
        pack_id = feedback.pack_id
        if not pack_id:
            continue
        targeted += 1
        helpful = set(feedback.helpful_item_ids)
        unhelpful = set(feedback.unhelpful_item_ids)
        if helpful or unhelpful:
            targeted_attributed += 1
        if pack_id not in flat_packs:
            # Either unknown in this window, or a pack with no per-item
            # rows. Both are unattributable; neither is the grader's fault.
            targeted_unjoined += 1
            continue
        if not (helpful or unhelpful):
            continue
        helpful_by_pack[pack_id] |= helpful
        unhelpful_by_pack[pack_id] |= unhelpful
        family = (
            feedback.intent_family
            or flat_packs[pack_id].get("intent_family")
            or "(none)"
        )
        families_by_pack.setdefault(pack_id, str(family))

    return {
        "helpful": helpful_by_pack,
        "unhelpful": unhelpful_by_pack,
        "families": families_by_pack,
        "targeted": targeted,
        "targeted_attributed": targeted_attributed,
        "targeted_unjoined": targeted_unjoined,
    }


@dataclass
class _Ignored:
    """The ``ignored_item_ids`` claims, unioned per pack."""

    by_pack: dict[str, set[str]]
    rows_with_field: int
    targeted_only: int


def _collect_ignored(
    feedback_events: list[Any], flat_packs: Mapping[str, Mapping[str, Any]]
) -> _Ignored:
    """Union every row's ``ignored_item_ids`` per joined pack.

    Deliberately apart from :func:`collect_pack_verdicts`, which the replay,
    learning and trend readers share: they must keep reading exactly what
    they read before the ignored count existed. Every row naming a joined
    pack contributes, an ignored-only row included, as every row contributes
    its helpful and unhelpful ids to a pack that is attributed.
    """
    by_pack: dict[str, set[str]] = defaultdict(set)
    rows_with_field = targeted_only = 0
    for feedback in iter_feedback_rows(feedback_events):
        if feedback.ignored_item_ids is None:
            continue
        rows_with_field += 1
        pack_id = feedback.pack_id
        if not pack_id or not feedback.ignored_item_ids:
            continue
        if not (feedback.helpful_item_ids or feedback.unhelpful_item_ids):
            targeted_only += 1
        if pack_id in flat_packs:
            by_pack[pack_id] |= set(feedback.ignored_item_ids)
    return _Ignored(
        by_pack=by_pack, rows_with_field=rows_with_field, targeted_only=targeted_only
    )


class _Axis:
    """One breakdown axis: its cells, and the packs that reached each cell.

    A cell's ``n`` is the number of attributed packs that contributed at
    least one item to it — not the window's pack count — so a namespace
    seen in one pack is suppressed while the headline states a ratio. The
    two are tracked together here because keeping them in parallel dicts
    is how they drift apart.
    """

    __slots__ = ("cells", "seen")

    def __init__(self) -> None:
        self.cells: dict[str, ValueBreakdown] = {}
        self.seen: dict[str, set[str]] = defaultdict(set)

    def cell(self, key: str, pack_id: str) -> ValueBreakdown:
        self.seen[key].add(pack_id)
        return self.cells.setdefault(key, ValueBreakdown(key=key))

    def finalize(self) -> dict[str, ValueBreakdown]:
        for key, packs_seen in self.seen.items():
            self.cells[key].attributed_packs = len(packs_seen)
        return self.cells


class _GraphSelectionAxis:
    """A per-**serving** graph axis: one tally per bucket.

    ``graph_selection`` by default; ``by_graph_seed_namespace`` passes its own
    bucket function and order. Kept apart from :class:`_Axis` because its
    unit is different — a serving counts once whatever it weighs — and
    because every bucket in ``buckets`` exists from the start, so an empty
    one is reported as zero servings instead of going missing.
    """

    __slots__ = ("_bucket", "_buckets", "_cells", "_packs", "_seen")

    def __init__(
        self,
        bucket: Callable[[Mapping[str, Any]], str] = graph_selection_bucket,
        buckets: tuple[str, ...] = _GRAPH_SELECTION_BUCKETS,
    ) -> None:
        self._bucket = bucket
        self._buckets = buckets
        self._cells = {key: GraphSelectionBreakdown(key=key) for key in buckets}
        self._packs: dict[str, set[str]] = defaultdict(set)
        self._seen: set[tuple[str, str]] = set()

    def charge(
        self,
        pack_id: str,
        item_id: str,
        row: Mapping[str, Any],
        verdict: str,
        *,
        ignored: bool = False,
    ) -> None:
        # ``(pack, item)`` is the serving. A pack dedups by id, so a repeat
        # is not expected; skipping it keeps the unit true if one appears.
        # The token axes (``_Axis``) still charge such a repeat, so the two
        # would diverge on one; builder dedup makes that unreachable today.
        if (pack_id, item_id) in self._seen:
            return
        self._seen.add((pack_id, item_id))
        key = self._bucket(row)
        cell = self._cells.setdefault(key, GraphSelectionBreakdown(key=key))
        self._packs[key].add(pack_id)
        cell.servings += 1
        if verdict == "helpful":
            cell.helpful_servings += 1
        elif verdict == "unhelpful":
            cell.unhelpful_servings += 1
        else:
            cell.unjudged_servings += 1
            cell.ignored_servings += int(ignored)

    def finalize(self) -> list[GraphSelectionBreakdown]:
        known = [self._cells[key] for key in self._buckets]
        extra = sorted(
            (c for k, c in self._cells.items() if k not in self._buckets),
            key=lambda c: c.key,
        )
        for cell in (*known, *extra):
            cell.attributed_packs = len(self._packs.get(cell.key, ()))
            if not cell.servings:
                continue
            if cell.attributed_packs < MIN_ATTRIBUTED_PACKS:
                cell.suppressed = True
                cell.suppressed_reason = SUPPRESSED_THIN_SAMPLE
                continue
            cell.helpful_per_serving = _fraction(cell.helpful_servings, cell.servings)
            cell.unhelpful_per_serving = _fraction(
                cell.unhelpful_servings, cell.servings
            )
            cell.unjudged_per_serving = _fraction(cell.unjudged_servings, cell.servings)
            cell.ignored_per_serving = _fraction(cell.ignored_servings, cell.servings)
        return [*known, *extra]


def _charge_cells(
    cells: tuple[ValueBreakdown, ...],
    tokens: int,
    verdict: str,
    *,
    ignored: bool = False,
) -> None:
    """Add one item's tokens to every axis cell it belongs to."""
    for cell in cells:
        cell.injected_tokens += tokens
        if verdict == "helpful":
            cell.helpful_tokens += tokens
        elif verdict == "unhelpful":
            cell.unhelpful_tokens += tokens
        else:
            cell.unjudged_tokens += tokens
            if ignored:
                cell.ignored_tokens += tokens


def _accumulate(
    attributed_ids: list[str],
    *,
    flat_packs: Mapping[str, Mapping[str, Any]],
    helpful_by_pack: Mapping[str, set[str]],
    unhelpful_by_pack: Mapping[str, set[str]],
    families_by_pack: Mapping[str, str],
    ignored_by_pack: Mapping[str, set[str]] | None = None,
) -> dict[str, Any]:
    """Sum injected tokens into helpful / unhelpful / unjudged, per axis.

    ``ignored`` is a sub-count of unjudged: a serving no grader named helpful
    or unhelpful and some grader named in ``ignored_item_ids``.
    """
    totals = {"injected": 0, "helpful": 0, "unhelpful": 0, "ignored": 0}
    strategy_axis, type_axis, namespace_axis = _Axis(), _Axis(), _Axis()
    graph_axis = _GraphSelectionAxis()
    seed_namespace_axis = _GraphSelectionAxis(
        graph_seed_namespace_bucket, _GRAPH_SEED_NAMESPACE_BUCKETS
    )
    tier_cells = {tier: TierBreakdown(tier=tier) for tier in _TIERS}
    by_family: dict[str, ValueBreakdown] = {}
    distinct_helpful: set[str] = set()
    cited_not_served = 0
    stray_shapes: dict[str, int] = {}

    for pack_id in attributed_ids:
        helpful = helpful_by_pack.get(pack_id, set())
        unhelpful = unhelpful_by_pack.get(pack_id, set())
        ignored_ids = (ignored_by_pack or {}).get(pack_id, set())
        family = families_by_pack.get(pack_id, "(none)")
        family_cell = by_family.setdefault(family, ValueBreakdown(key=family))
        family_cell.attributed_packs += 1

        # The canonical reader, not the token loop's own population:
        # ``injected_item_ids`` is the membership list the learning join
        # reads, and a pack where the two disagree must not be scored as
        # though it served the smaller of them. They have never disagreed
        # on this deployment (219 of 219 flat packs, measured 2026-09-16)
        # — this is a guard against drift, not a live fix.
        served = served_item_ids(flat_packs[pack_id])
        for served_row, item_id, tokens in _iter_servings(pack_id, flat_packs[pack_id]):
            raw = served_row.row

            # An item cannot be both; helpful wins, so a contradictory
            # pair can never inflate the denominator's judged share.
            if item_id in helpful:
                verdict = "helpful"
            elif item_id in unhelpful:
                verdict = "unhelpful"
            else:
                verdict = "unjudged"
            # The lowest rank: only a serving with no explicit verdict.
            ignored = verdict == "unjudged" and item_id in ignored_ids

            _charge_cells(
                (
                    strategy_axis.cell(
                        str(raw.get("strategy_source") or "(none)"), pack_id
                    ),
                    type_axis.cell(str(raw.get("item_type") or "(none)"), pack_id),
                    namespace_axis.cell(item_namespace(item_id), pack_id),
                    family_cell,
                ),
                tokens,
                verdict,
                ignored=ignored,
            )
            graph_axis.charge(pack_id, item_id, raw, verdict, ignored=ignored)
            seed_namespace_axis.charge(pack_id, item_id, raw, verdict, ignored=ignored)
            _charge_tier(
                tier_cells[served_tier(raw, flat_packs[pack_id])],
                tokens,
                verdict,
                ignored=ignored,
            )

            totals["injected"] += tokens
            if verdict == "helpful":
                totals["helpful"] += tokens
                distinct_helpful.add(item_id)
            elif verdict == "unhelpful":
                totals["unhelpful"] += tokens
            elif ignored:
                totals["ignored"] += tokens

        strays = (helpful | unhelpful) - served
        cited_not_served += len(strays)
        for stray in strays:
            shape = stray_shape(stray, served)
            stray_shapes[shape] = stray_shapes.get(shape, 0) + 1

    return {
        "totals": totals,
        "by_strategy": strategy_axis.finalize(),
        "by_item_type": type_axis.finalize(),
        "by_item_namespace": namespace_axis.finalize(),
        "by_graph_selection": graph_axis.finalize(),
        "by_graph_seed_namespace": seed_namespace_axis.finalize(),
        "by_tier": [tier_cells[tier] for tier in _TIERS],
        "by_family": by_family,
        "distinct_helpful": distinct_helpful,
        "cited_not_served": cited_not_served,
        "cited_not_served_shapes": stray_shapes,
    }


def _iter_servings(
    pack_id: str, payload: Mapping[str, Any]
) -> Iterator[tuple[ServedRow, str, int]]:
    """``(row, item_id, tokens)`` for every nameable serving in one pack.

    The one place a serving's cost is resolved: what the budget walk charged
    where it recorded a charge, else the row's ``estimated_tokens``. A row
    naming no usable ``item_id`` is skipped.

    ``payload`` is a pack the join already admitted (every attributable pack,
    sectioned ones included, since their rows carry the same ``(pack, item)``
    identity), and the join drops withheld packs, so no holdout policy here.
    """
    charged = _charged_tokens(payload)
    for served_row in served_rows_from_payload(
        pack_id, payload, include_sectioned=True, include_holdout=True
    ):
        item_id = served_row.item_id
        if not item_id:
            continue
        raw_tokens = served_row.estimated_tokens
        fallback = int(raw_tokens) if raw_tokens is not None else 0
        yield served_row, item_id, charged.get(item_id, fallback)


def served_tier(row: Mapping[str, Any], payload: Mapping[str, Any]) -> str:
    """How one ``injected_items[]`` row was served: body, pointer or unknown.

    Read off what the payload records, never inferred from rank:

    1. The row's ``selection_reason`` is
       :data:`~trellis.retrieve.disclosure.POINTER_SELECTION_REASON`:
       graduated disclosure demoted this item to a pointer. Stamped per row.
    2. The pack's ``index_mode`` is ``True``: every row is an index line.
    3. The pack recorded that graduation ran (``disclosure.mode`` is one of
       its modes) and that it was no index pack (``index_mode`` is ``False``),
       and the row is not a pointer: the item kept its excerpt. That covers
       an item inside ``body_items`` and one too short to be worth a pointer,
       which ``apply_disclosure`` leaves whole.

    Anything else is ``unknown``: a pack from before ``disclosure`` was
    recorded, or a sectioned pack, whose payload carries neither
    ``index_mode`` nor ``disclosure``, so a row without the pointer stamp
    cannot be called a body.
    """
    if row.get("selection_reason") == POINTER_SELECTION_REASON:
        return TIER_POINTER
    index_mode = payload.get("index_mode")
    if index_mode is True:
        return TIER_POINTER
    disclosure = payload.get("disclosure")
    mode = disclosure.get("mode") if isinstance(disclosure, Mapping) else None
    if index_mode is False and mode in get_args(DisclosureMode):
        return TIER_BODY
    return TIER_UNKNOWN


def _charge_tier(
    cell: TierBreakdown, tokens: int, verdict: str, *, ignored: bool = False
) -> None:
    """Add one serving to its tier, by the rule ``_charge_cells`` applies."""
    cell.items += 1
    cell.injected_tokens += tokens
    if verdict == "helpful":
        cell.helpful_items += 1
        cell.helpful_tokens += tokens
    elif verdict == "unhelpful":
        cell.unhelpful_items += 1
        cell.unhelpful_tokens += tokens
    else:
        cell.unjudged_items += 1
        cell.unjudged_tokens += tokens
        if ignored:
            cell.ignored_items += 1
            cell.ignored_tokens += tokens


def _finalize_tiers(
    cells: list[TierBreakdown], *, thin: bool, unjudged: int
) -> list[TierBreakdown]:
    """Apply the thin-sample refusal to the tier fractions."""
    for cell in cells:
        if thin:
            cell.suppressed = True
            cell.suppressed_reason = SUPPRESSED_THIN_SAMPLE
            continue
        cell.unjudged_token_fraction = _fraction(
            cell.unjudged_tokens, cell.injected_tokens
        )
        cell.share_of_unjudged_tokens = _fraction(cell.unjudged_tokens, unjudged)
    return cells


@dataclass(frozen=True, slots=True)
class _Fetch:
    """One ``PACK_ITEMS_FETCHED`` event: the pack it names and what it served."""

    pack_id: str | None
    served_item_ids: tuple[str, ...]


def _fetch_row(event: Event) -> _Fetch:
    """Read one fetch event; never raises on a payload shape.

    ``served_item_ids`` only: ``requested_item_ids`` also holds what was
    omitted for budget or not found, and neither was fetched. The pack is the
    payload's ``pack_id``, else the event's ``entity_id`` (the emitter writes
    both).
    """
    payload = event.payload or {}
    raw_pack = payload.get("pack_id")
    pack_id = raw_pack.strip() if isinstance(raw_pack, str) else ""
    ids = payload.get("served_item_ids")
    served = (
        tuple(i.strip() for i in ids if isinstance(i, str) and i.strip())
        if isinstance(ids, list)
        else ()
    )
    return _Fetch(pack_id=pack_id or event.entity_id or None, served_item_ids=served)


#: Public name for the one ``PACK_ITEMS_FETCHED`` reader, shared with
#: :mod:`trellis.retrieve.feedback_prior`.
fetch_row = _fetch_row


def _count_re_retrieved(pack_events: Iterable[Event]) -> tuple[int, int, int]:
    """``(re_retrieved, with_session, without_session)`` over served packs.

    A pack is re-retrieved when the next pack in its ``session_id``, by
    ``occurred_at``, follows within :data:`RE_RETRIEVAL_WINDOW_MINUTES`
    (inclusive). A pack with no usable ``session_id`` cannot be tested.
    ``get_lessons`` rows are not context retrievals and are left out, as
    neither a pack nor a "next" pack. A stored stamp can be naive or aware,
    so each is read as UTC before it is sorted or subtracted.
    """
    window = timedelta(minutes=RE_RETRIEVAL_WINDOW_MINUTES)
    by_session: dict[str, list[tuple[datetime, str]]] = defaultdict(list)
    without = 0
    for event in pack_events:
        payload = event.payload or {}
        if payload.get("surface") == GET_LESSONS_SURFACE:
            continue
        session = payload.get("session_id")
        if isinstance(session, str) and session.strip():
            by_session[session.strip()].append(
                (as_utc(event.occurred_at), event.event_id)
            )
        else:
            without += 1
    re_retrieved = 0
    for stamps in by_session.values():
        stamps.sort()
        re_retrieved += sum(1 for (a, _), (b, _) in pairwise(stamps) if b - a <= window)
    return re_retrieved, sum(len(v) for v in by_session.values()), without


def _fetch_join(
    key: tuple[str, str],
    *,
    has_pack: bool,
    pack_ids: Mapping[str, Any],
    servings: Mapping[tuple[str, str], Any],
    listed: set[tuple[str, str]],
) -> str:
    """How one fetched ``(pack, item)`` joins: ``joined``, ``nearby`` or why not.

    ``nearby``: the pack did not serve the item but listed it in its nearby
    section (:mod:`trellis.retrieve.nearby`).
    """
    if not has_pack:
        return "no_pack"
    if key[0] not in pack_ids:
        return "pack_not_in_window"
    if key in servings:
        return "joined"
    return "nearby" if key in listed else "item_not_served"


def _implicit_signals(
    event_log: EventLog,
    *,
    pack_events: Mapping[str, Event],
    pack_payloads: Mapping[str, Mapping[str, Any]],
    flat_packs: Mapping[str, Mapping[str, Any]],
    helpful_by_pack: Mapping[str, set[str]],
    unhelpful_by_pack: Mapping[str, set[str]],
    since: datetime,
    until: datetime | None,
    limit: int,
) -> ImplicitSignals:
    """Fetch, agreement and re-retrieval over the window's served packs.

    Every ``PACK_ASSEMBLED`` read here came through the join that dropped
    held-out packs, so the held-out arm is not in any count. Nothing reads a
    session outcome.
    """
    servings: dict[tuple[str, str], tuple[int, str]] = {}
    for pack_id, payload in flat_packs.items():
        helpful = helpful_by_pack.get(pack_id, set())
        unhelpful = unhelpful_by_pack.get(pack_id, set())
        for _row, item_id, tokens in _iter_servings(pack_id, payload):
            if item_id in helpful:
                verdict = "helpful"
            elif item_id in unhelpful:
                verdict = "unhelpful"
            else:
                verdict = "unjudged"
            servings.setdefault((pack_id, item_id), (tokens, verdict))

    injected = sum(tokens for tokens, _ in servings.values())
    unjudged = sum(t for t, verdict in servings.values() if verdict == "unjudged")
    graded = [key for key, (_, verdict) in servings.items() if verdict != "unjudged"]
    graded_helpful = sum(1 for key in graded if servings[key][1] == "helpful")

    from trellis.retrieve.nearby import nearby_listed_ids  # noqa: PLC0415

    listed = {
        (pack_id, item_id)
        for pack_id, payload in pack_payloads.items()
        for item_id in nearby_listed_ids(payload)
    }
    fetch_events = 0
    joined: set[tuple[str, str]] = set()
    joined_nearby: set[tuple[str, str]] = set()
    unjoined: dict[str, set[tuple[str, str]]] = {
        "no_pack": set(),
        "pack_not_in_window": set(),
        "item_not_served": set(),
    }
    fetch_scan = ScanCoverage()
    try:
        scan = scan_events(
            event_log,
            event_type=EventType.PACK_ITEMS_FETCHED,
            since=since,
            until=until,
            limit=limit,
        )
        fetch_scan = scan.coverage
        for event in scan.events:
            fetch_events += 1
            fetch = _fetch_row(event)
            for item_id in fetch.served_item_ids:
                key = (fetch.pack_id or "", item_id)
                outcome = _fetch_join(
                    key,
                    has_pack=fetch.pack_id is not None,
                    pack_ids=pack_payloads,
                    servings=servings,
                    listed=listed,
                )
                if outcome == "joined":
                    joined.add(key)
                elif outcome == "nearby":
                    joined_nearby.add(key)
                else:
                    unjoined[outcome].add(key)
    except Exception:
        # GRACEFUL-DEGRADATION: the fetch half is an additive hint beside a
        # report that stands without it; a read failure degrades to no fetch
        # signal, not to no report. Logged, and the zeros are not a finding.
        logger.exception("fetch_signal_read_failed")

    fetched_tokens = sum(servings[key][0] for key in joined)
    fetched_unjudged = sum(
        servings[key][0] for key in joined if servings[key][1] == "unjudged"
    )
    overlap = [key for key in joined if servings[key][1] != "unjudged"]
    overlap_helpful = sum(1 for key in overlap if servings[key][1] == "helpful")

    thin = len(flat_packs) < MIN_ATTRIBUTED_PACKS
    thin_overlap = len(overlap) < MIN_FETCH_OVERLAP
    re_retrieved, with_session, without_session = _count_re_retrieved(
        pack_events.values()
    )
    return ImplicitSignals(
        packs=len(flat_packs),
        injected_tokens=injected,
        unjudged_tokens=unjudged,
        fetch_events=fetch_events,
        fetched_items=len(joined),
        fetched_tokens=fetched_tokens,
        fetched_token_fraction=None if thin else _fraction(fetched_tokens, injected),
        fetched_unjudged_tokens=fetched_unjudged,
        fetched_unjudged_token_share=(
            None if thin else _fraction(fetched_unjudged, unjudged)
        ),
        fetch_unjoined=sum(len(v) for v in unjoined.values()),
        fetch_unjoined_no_pack=len(unjoined["no_pack"]),
        fetch_unjoined_pack_not_in_window=len(unjoined["pack_not_in_window"]),
        fetch_unjoined_item_not_served=len(unjoined["item_not_served"]),
        fetch_joined_nearby=len(joined_nearby),
        fetch_suppressed=thin,
        fetch_suppressed_reason=SUPPRESSED_THIN_PACK_SAMPLE if thin else "",
        fetch_scan=fetch_scan,
        graded_servings=len(graded),
        graded_helpful_servings=graded_helpful,
        fetched_graded_servings=len(overlap),
        fetched_graded_helpful_servings=overlap_helpful,
        p_helpful=None if thin_overlap else _fraction(graded_helpful, len(graded)),
        p_helpful_given_fetched=(
            None if thin_overlap else _fraction(overlap_helpful, len(overlap))
        ),
        agreement_suppressed=thin_overlap,
        agreement_suppressed_reason=(
            SUPPRESSED_THIN_FETCH_OVERLAP if thin_overlap else ""
        ),
        re_retrieved_packs=re_retrieved,
        packs_with_session=with_session,
        packs_without_session=without_session,
        notes=_implicit_notes(
            fetch_scan=fetch_scan,
            overlap=len(overlap),
            without_session=without_session,
        ),
    )


def _implicit_notes(
    *, fetch_scan: ScanCoverage, overlap: int, without_session: int
) -> list[str]:
    """Caveats for the ``implicit`` block, in both output formats."""
    notes = [
        (
            "implicit signals are report-only and are not merged into "
            "useful_token_fraction. A fetch is a positive hint about one item; "
            "the absence of a fetch is no evidence it was unhelpful, so none of "
            "this is demotion evidence."
        ),
        (
            "fetched_token_fraction and fetched_unjudged_token_share count over "
            "every flat pack in the window, graded or not, so they are not "
            "shares of the headline's attributed-pack tokens."
        ),
        (
            "re_retrieved_packs is a weak, pack-level signal: another pack in "
            f"the same session within {RE_RETRIEVAL_WINDOW_MINUTES} minutes may "
            "mean the first was not enough or that the task changed."
        ),
    ]
    if fetch_scan.truncated and fetch_scan.note:
        notes.insert(0, f"fetch events: {fetch_scan.note}")
    if overlap < MIN_FETCH_OVERLAP:
        notes.append(
            f"Agreement withheld: {overlap} fetched-and-graded serving(s) is "
            f"below the {MIN_FETCH_OVERLAP}-serving floor."
        )
    if without_session:
        notes.append(
            f"{without_session} pack(s) carry no session_id and cannot be "
            "tested for re-retrieval."
        )
    return notes


def _charged_tokens(payload: Mapping[str, Any]) -> dict[str, int]:
    """Per-item tokens the pack's budget walk actually charged.

    Built from ``budget_trace[]``, which records what was spent rather than
    what the item would have cost as an excerpt. Only *included* steps are
    read: an excluded step describes an item the pack never served.

    Returns an empty mapping for an event with no ``budget_trace`` — every
    caller then falls back to ``estimated_tokens``, which is the same
    number on any pack that served excerpts.
    """
    trace = payload.get("budget_trace")
    if not isinstance(trace, list):
        return {}
    out: dict[str, int] = {}
    for step in trace:
        if not isinstance(step, Mapping) or not step.get("included"):
            continue
        item_id = step.get("item_id")
        tokens = step.get("item_tokens")
        if isinstance(item_id, str) and item_id and isinstance(tokens, int | float):
            out[item_id] = int(tokens)
    return out


def _response_token_join(
    event_log: EventLog,
    *,
    since: datetime,
    limit: int,
    attributed_ids: set[str],
    until: datetime | None = None,
) -> dict[str, Any]:
    """Join ``TOKEN_TRACKED`` to attributed packs on ``pack_id``.

    The per-call half of the ratio. ``pack_id`` on ``TOKEN_TRACKED`` is
    new, so on any deployment with history this returns near-zero
    coverage for a while — which is reported, not smoothed over. A pack
    with no response measurement contributes nothing rather than falling
    back to its ``estimated_tokens`` sum: silently substituting a
    different quantity is how a metric ends up measuring something other
    than its name.
    """
    events = 0
    with_pack_id = 0
    tokens_by_pack: dict[str, int] = {}
    coverage = ScanCoverage()
    try:
        scan = scan_events(
            event_log,
            event_type=EventType.TOKEN_TRACKED,
            since=since,
            until=until,
            limit=limit,
        )
        coverage = scan.coverage
        # ``scan.events`` is ascending, which is what "last write wins"
        # below means by "last". A descending feed would silently invert
        # that rule into "first write wins".
        for event in scan.events:
            events += 1
            payload = event.payload or {}
            pack_id = payload.get("pack_id")
            if not isinstance(pack_id, str) or not pack_id:
                continue
            with_pack_id += 1
            if pack_id not in attributed_ids:
                continue
            raw = payload.get("response_tokens")
            if isinstance(raw, int | float):
                # Last write wins per pack: a retried render is one
                # delivery, and summing would double-count its cost.
                tokens_by_pack[pack_id] = int(raw)
    except Exception:
        # GRACEFUL-DEGRADATION: the item-level half is the headline and
        # is already computed; a TOKEN_TRACKED read failure must degrade
        # to zero call-level coverage, not to no report at all.
        logger.exception("response_token_join_failed")

    return {
        "events": events,
        "with_pack_id": with_pack_id,
        "coverage": round(with_pack_id / events, 4) if events else 0.0,
        "packs_covered": len(tokens_by_pack),
        "tokens": sum(tokens_by_pack.values()),
        "coverage_scan": coverage,
    }


def _build_notes(
    *,
    attributed_packs: int,
    sectioned: int,
    cited_not_served: int,
    cited_not_served_shapes: Mapping[str, int],
    unjudged: int,
    injected: int,
    judged: int,
    helpful: int,
    scan: ScanCoverage,
    response: dict[str, Any],
    unstamped_graph_servings: int = 0,
) -> list[str]:
    """Caveats that travel with the numbers, in both output formats."""
    notes: list[str] = [
        (
            "useful_token_fraction measures the precision of what was served, "
            "not benefit: it cannot say whether memory improved the outcome, "
            "only what share of injected tokens the caller cited."
        ),
    ]
    if scan.truncated and scan.note:
        # First after the definitional note, and before every other
        # caveat: if the window is not the window, nothing below it means
        # what it says.
        notes.append(scan.note)
    if attributed_packs < MIN_ATTRIBUTED_PACKS:
        notes.append(
            f"Ratios suppressed: {attributed_packs} attributed pack(s) is "
            f"below the {MIN_ATTRIBUTED_PACKS}-pack minimum."
        )
    if unjudged and injected:
        lower = helpful / injected
        upper = (helpful + unjudged) / injected
        notes.append(
            f"{unjudged / injected:.0%} of injected tokens got no verdict "
            "(neither helpful nor unhelpful), so useful_token_fraction is a "
            f"lower bound: the true share lies in [{lower:.1%}, {upper:.1%}] "
            "(useful_token_fraction .. useful_token_fraction_upper_bound), "
            "and the width of that interval IS the unjudged share."
        )
        if judged:
            notes.append(
                f"Conditional on being graded, {helpful / judged:.1%} of the "
                f"{judged:,} judged tokens were cited helpful "
                "(useful_token_fraction_judged). This is NOT a corrected "
                "headline: extending it to the ungraded tokens assumes they "
                "are missing at random, and graders cite what helped rather "
                "than enumerating what they ignored (#364)."
            )
    if sectioned:
        notes.append(
            f"{sectioned} sectioned pack(s) excluded: they carry no "
            "injected_items[] (assembled before #958, or withheld), so there "
            "are no per-item rows to attribute."
        )
    if cited_not_served:
        near = cited_not_served_shapes.get(
            STRAY_PREFIX_ADDED, 0
        ) + cited_not_served_shapes.get(STRAY_PREFIX_DROPPED, 0)
        notes.append(
            f"{cited_not_served} cited id(s) were not served by the pack that "
            f"cited them, so their verdicts reached nothing; {near} of those "
            "name an id the pack DID serve, under a different namespace "
            "prefix."
        )
    if unstamped_graph_servings:
        notes.append(
            f"{unstamped_graph_servings} graph-axis serving(s) carry no "
            "graph_selection stamp (assembled before it was recorded), so "
            f'they sit in the "{GRAPH_SELECTION_UNSTAMPED}" bucket, not in '
            "recency_window or seeded."
        )
    if not response["with_pack_id"]:
        notes.append(
            "No TOKEN_TRACKED event carries a pack_id, so response-token cost "
            "is unattributed. That field is new — coverage grows from packs "
            "assembled after it shipped."
        )
    return notes


__all__ = [
    "fetch_row",
    "GRAPH_SEED_NAMESPACE_UNRECORDED",
    "GRAPH_SEED_NAMESPACE_UNSEEDED",
    "GRAPH_SELECTION_NOT_GRAPH",
    "GRAPH_SELECTION_UNSTAMPED",
    "MIN_ATTRIBUTED_PACKS",
    "MIN_FETCH_OVERLAP",
    "NO_NAMESPACE",
    "RE_RETRIEVAL_WINDOW_MINUTES",
    "TIER_BODY",
    "TIER_POINTER",
    "TIER_UNKNOWN",
    "collect_pack_verdicts",
    "SUPPRESSED_NO_JUDGED_TOKENS",
    "SUPPRESSED_THIN_FETCH_OVERLAP",
    "SUPPRESSED_THIN_PACK_SAMPLE",
    "SUPPRESSED_THIN_SAMPLE",
    "GraphSelectionBreakdown",
    "ImplicitSignals",
    "PackValueReport",
    "TierBreakdown",
    "ValueBreakdown",
    "graph_seed_namespace_bucket",
    "graph_selection_bucket",
    "item_namespace",
    "served_tier",
    "summarize_pack_value",
]
