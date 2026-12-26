"""The pack holdout experiment's pre-registered analysis (effect work item 5).

#701 added ``TRELLIS_PACK_HOLDOUT_RATE``. Above zero, each built pack is
withheld with that probability, drawn from a hash of its pack id, and the
agent receives an empty pack in the normal shape. Every ``PACK_ASSEMBLED``
row since #701 records ``holdout`` and ``holdout_rate``; a withheld row keeps
its would-be pack under ``holdout_items`` (flat) or ``holdout_sections``
(sectioned). This module reads that experiment and writes nothing.

**Units.** One unit per sub-agent task: a captured transcript whose latest
``CAPTURE_SESSION_PACKS`` join names a parent session. The task's first pack
is the first pack id its join parsed, and its arm is that pack's
``holdout`` (intention to treat), so a task whose later calls fell in the
other arm keeps its first arm and is counted. A task is eligible when its
first pack

* was written inside the window by a build that records ``holdout``
  (older rows are counted and left out: they are not experiment rows),
* was written at the analysed rate,
* is non-empty in its own arm's terms: a withheld row's would-be items
  count, so eligibility is defined identically in both arms,

and the task has finished: a completed, non-dry-run capture sweep ran at
least ``settle_hours`` after its latest join. A changed transcript gets a
new join, so that sweep saw nothing new (the pre-registration's "no new
record for 3 h").

**Exclusions.** Usage-limit cut-offs (``outcome.ended_on_error``) are
post-treatment and excluded unless ``itt``. The pre-treatment exclusion
drops a task whose first retrieval came after a stop-hook's feedback or
after the session's first commit, read from the join's ``retrieval_timing``:
a retrieval made at the end, or after the work was committed, is an
afterthought, not a treatment. A join that lacks either comparison and
shows neither is ``unknown``: it stays in, the funnel counts it, and the
exclusion reads "partially applied" until every unit is decided. A join
written before capture recorded the first commit's position is one. The
post-hoc share is the share of the tasks that reached that rule, with every
position it needs, whose first retrieval came after hook feedback, after
the first commit or in the last 10% of the session's tool calls.

**Primary statistic.** The stratum-weighted difference in mean outcome,
served minus withheld, with weights ``n1*n0/(n1+n0)`` over strata of parent
session x ISO week of the first pack. A stratum holding one arm has weight
zero, contributes nothing and is counted. The p-value is two-sided, from
within-stratum permutations of the arm labels, so every permutation keeps
each stratum's arm counts; the confidence interval is a percentile
interval from a stratified bootstrap that resamples tasks within each
stratum, arm labels attached, and recomputes the weights per replicate.

**Secondary analysis.** Two covariate-adjusted fits sit beside the primary
and never replace it: the outcome is regressed, both arms pooled, on the
stratum indicators and a covariate set, and the within-stratum permutation
test and stratified bootstrap run on the residuals. The first adjusts for
``log1p`` of the task's brief length and the second adds the sub-agent's
type; both are pre-registered secondary analyses and neither is decisive.
Each reports the tasks it used and the tasks it dropped for a missing
covariate. Both come from the join's
``covariates`` block, which capture writes. The fit never contains the arm,
so the residuals do not depend on the assignment and the permutation test is
exact under the sharp null. A task missing a covariate is dropped from that
adjustment and counted, never imputed. The bootstrap holds the fitted
coefficients fixed, so its interval ignores their uncertainty. The fit
is refused (``not_measurable``) when the covariates explain more than 0.9 of
the arm's within-stratum variance, because the adjusted difference is then
not identified. Each adjustment covers only the tasks that carry its
covariates, so it also reports the primary's test on those same tasks
(``unadjusted_same_subset``), and its verdict is never the primary's. See
:func:`_adjustment`.

**Power** re-runs the prestudy's simulation at the realised N: stratified
bootstraps of the analysed outcomes, with any estimated effect removed,
random arms at the analysed rate (the planned 50/50 when no rate in (0, 1)
ran), and a shift added to the served arm, each tested with
:data:`POWER_PERMUTATIONS` within-stratum permutations. The planned figures
are parameters, defaulting to the pre-registration's (MDE 0.33 log at
N about 114).

**The [R] re-measure.** The descriptive block reprints each figure the
pre-registration took from the prestudy and marks [R], computed the
prestudy's way: the analytic MDE ``(t(0.975) + t(0.80)) * SD * sqrt(4 / N)``
with t at ``N - 2`` degrees of freedom (:func:`analytic_mde`), at 30, 60 and
90 days of analysed tasks at the measured rate; the N a 10% effect needs;
the largest parent session's share of eligible tasks; and the same counts
and MDE for main sessions with their sub-agent tasks rolled up. A figure the
rows cannot give is ``None``, and ``not_measurable`` says what is missing.

**The task window.** Only rows at the analysed rate make tasks, so the task
figures per 30 days, and the horizons built on them, divide by the span
those rows can occupy: from the window's first row at the analysed rate to
the window end, or the whole window when the newest pack row before it was
already at that rate. A window that opens before the holdout build was
deployed would otherwise read the rate low and the MDE high. The
main-session figures count packs from every build, so they keep the whole
window.

**Guardrails** are reported per arm and decide nothing: no p-value,
interval or verdict. PRs created and whether the task committed (each left
out when it is the primary), log1p commits, tool errors (covariate grade)
and the re-call rate, the share of tasks whose join parsed a second pack id
(a manipulation check), are each averaged over the primary's analysed
tasks; the cut-off rate is over every eligible task, read as the exclusion
reads it, because the analysed set excludes the cut-offs unless ``itt``
keeps them. Any other guardrail whose field no task in an arm carries is
``None`` there, with the missing field named.

**Builds.** ``by_commit`` (opt-in) tabulates the analysed tasks per arm by
the build that wrote the pack that sets the task's arm (``pack_ids[0]``), the
commit of its ``write_provenance``. A build with no commit is keyed by its
version, and a commit seen under several versions is one row that names each
(``analyze health`` keys on the ``(version, commit)`` pair; ``--operational``
keys on the commit, as this table does). It is descriptive: a serving change
that lands mid-window mixes builds inside each arm, and the table shows how, so
a reader can judge whether a deploy confounds the comparison. It adds each arm's
outcome mean and the served-minus-withheld difference per build, with no
interval and no p-value, labelled descriptive and non-decisive; it changes no
other figure. A build serving fewer than five withheld analysed tasks is
pooled into one ``other`` row, whose difference is computed over the pooled
tasks.

**Parent concentration.** ``parent_concentration`` is the sensitivity the
pre-registration declared before any outcome was read, and is descriptive and
non-decisive. On the primary's analysed tasks it gives the primary statistic
on the top parent session's tasks (the parent ``top_parent_share`` measures),
the same on every other parent's, and the mean of the per-parent served-minus-
withheld mean differences with each parent weighted equally over the parents
holding both arms, each with n per arm and no p-value, interval or verdict. It
draws nothing at random and changes no other figure.

**Settled window.** A read given ``until`` is complete only once the capture
sweeps have settled past it: the first completed sweep at or after ``until``
writes the joins of the last tasks, and a sweep ``settle_hours`` after that
one finishes them. The window is also unsettled while any in-window, in-rate
task is unfinished: a join written after its source's last sweep (a join-only
re-parse, or a long task the second sweep rewrote) is dropped from the read,
so the read that dropped it is not the readout, and a later sweep settles it.
Only sources with such a task are waited on, and a sweep that parsed no
session and lost some to an error settles nothing.

A checked read whose window is not settled is refused: :func:`analyze_holdout`
returns a :class:`HoldoutRefusal`. The evidence is gathered before the check,
so the funnel counts and the task units are computed and then discarded; the
descriptive block, the by-build table, the guardrails, the power figures and
the inference never run, and none of it is published. The refusal is an
allow-list. Its keys are absent, not ``None``, and it carries only what the
caller asked (``outcome``, ``rate`` as given, the window bounds, ``itt``,
``settle_hours``), the planned MDE and N, ``settled_window`` and one note that
names ``--operational`` for an early view of uptake. ``reason`` carries no
count of tasks, no join time and no outcome. Three values in it still move
with the store: ``needs_sweep_after``, a single pooled timestamp that moves
with the latest unfinished task's last join; ``latest_sweep``, which moves
with the sweeps' own times and not with the sessions they parsed; and
``reason``, which moves with which source has no sweep, those sweep times,
whether some in-scope task is unfinished and which sources have an in-scope
task at all. That set reads whether a join has an outcome block, as presence
only, so a missing block can turn a refusal into a full report. That is
accepted: the analysed set does not depend on the block's contents, and
current capture always writes it. A checked read whose event scan was
truncated is refused too, with a constant clause naming ``--limit``; whether
a scan truncates still moves with row volume. A checked read that finds
several holdout rates names them without row counts. A read taken after the
window settles is the readout. Without ``until`` the check does not run and
nothing is refused. ``settle_hours=0`` settles on one sweep. An early check of
whether the experiment is running is ``--operational``.

**Operational mode.** :func:`analyze_holdout_operational` answers "is the
experiment running?" without reading its outcomes. It returns a
:class:`HoldoutOperationalReport`, a separate model that has no field for an
outcome mean, estimate, interval, outcome p-value, power, SD, guardrail or
covariate fit. It does not scan ``PACK_ASSEMBLED``. It reads the capture
joins, the capture sweeps and, for each join, the one pack row that join
names first, fetched by id, and nothing else from the pack stream, so a later
pack, the number of packs and the volume of pack rows reach no figure. Its
design rule: a figure may depend only on values fixed when the task's first
pack was assembled (that pack's time, arm draw, build stamp and rate, and the
join's agent type, brief and the two timing flags set before the first
retrieval) and on capture sweep timestamps, which belong to no task. Those
join fields come from the session's anchor join, the earliest that names a
pack (the earliest of all when none does), so a join written again later
changes none of them. A task is admitted on its first pack (the latest
sweep for its source system ran ``settle_hours`` after it) and windowed by it,
where the full report admits on the latest join; the two ``eligible`` counts
can differ on the same night. The rate, the unkeyed-row note, the task window
(from the earliest admitted first pack at the rate to the window end) and the
arm-ratio check come from first packs alone: a first pack at another rate
counts under ``other_rate``, and a later pack at another rate is not seen. The
joins and sweeps are paged to completion, so no figure depends on a scan cap
and there is no ``limit``.

One exception is disclosed: a join's outcome block is tested for presence
(``no_outcome``), never read, because a join without one is dropped before
eligibility; capture writes the block on every join, so only a join written by
an older build lacks it. Five limits are stated rather than fixed. A
session none of whose joins names a pack, or whose first pack has no row, has no
first pack to anchor on, so it is windowed on its join time and its arm is
unknown, and the rows with no arm are pooled. A join that names no pack waits
for a sweep ``settle`` after it, and one that names a pack written later than
that leaves the session pooled as ``no_retrieval`` for the nights between
(``no_outcome`` when that join has no outcome block; a main session's join is in
no pooled stage). A join that names no pack and is too close to a window's end
to have settled is missing from that night's report and skipped in the next, the
session then having a join before its start, so a stored nightly series
undercounts it; it depends on join time, not on a treatment value. A task whose
anchor join is written after the sweep that would admit it enters from the
night the join exists, and a night asked about again shows a larger ``eligible``
only if a sweep ran between its first pack's settling time and that write;
under healthy capture the join is written at the first sweep after the first
pack, so the known causes are a session's parse error retried at a later sweep,
a failed join write, and a ``--rejoin-since`` backfill, whose join is stamped
when it is written. A page or more of joins (or of sweeps)
stamped at one instant cannot be paged through, so this report refuses where
the full report, which reads a capped scan, does not; the pile carries no arm,
and only an imported or crafted log reaches it. And the report is only as sound as the
first-pack row the join names. The full report reads every one of these values
and carries no such guarantee.

**Output** is counts and statistics only. No pack id, session id, intent or
item text leaves this module, and a non-significant result reads
:data:`NO_EFFECT_VERDICT`, never "no effect".
"""

from __future__ import annotations

import math
import sys
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from statistics import NormalDist
from typing import TYPE_CHECKING, Any, TypeGuard

import numpy as np
import numpy.typing as npt
from pydantic import Field, model_serializer

from trellis.core.base import TrellisModel
from trellis.core.pack_holdout import (
    HOLDOUT_ITEMS_KEY,
    HOLDOUT_KEY,
    HOLDOUT_RATE_KEY,
    HOLDOUT_SECTIONS_KEY,
    is_holdout,
)
from trellis.ops.serving_builds import NO_PROVENANCE_LABEL, build_label, stamp_fields
from trellis.stores.base.event_log import (
    DEFAULT_SCAN_LIMIT,
    EventType,
    ScanCoverage,
    merge_coverage,
    scan_events,
)

if TYPE_CHECKING:
    from trellis.stores.base.event_log import Event, EventLog

#: Two-sided significance level, fixed by the pre-registration.
ALPHA = 0.05
#: The power the pre-registration sized the experiment for.
TARGET_POWER = 0.80
#: The pre-registration pauses the experiment when the arm ratio fails a
#: binomial test at this level.
ARM_RATIO_PAUSE_P = 0.001
#: Within-stratum permutations per simulated experiment (the prestudy's 499).
POWER_PERMUTATIONS = 499
#: The pre-registration's planned figures, and the prestudy's seed.
DEFAULT_PLANNED_MDE = 0.33
DEFAULT_PLANNED_N = 114
DEFAULT_SEED = 20261004
#: The pre-registration's "finished": no new record for this many hours.
DEFAULT_SETTLE_HOURS = 3.0
DEFAULT_OUTCOME = "log1p_turns"

DETECTED_VERDICT = f"difference detected at alpha {ALPHA:g}"
NO_EFFECT_VERDICT = "no effect larger than the MDE detected"
NO_TASKS = "no tasks"
NO_WITHHELD_ARM = "no withheld arm"
NO_SERVED_ARM = "no served arm"
NO_BOTH_ARM_STRATUM = "no stratum with both arms"
#: ``status`` of the refusal a read gets when the capture sweeps have not
#: settled its window.
WINDOW_NOT_SETTLED = "window not settled"
#: The note on that refusal.
_REFUSAL_NOTE = (
    f"{WINDOW_NOT_SETTLED}: no figure is published. Run `trellis analyze "
    "holdout --operational` for whether the experiment is running, which needs "
    "no settled window."
)

_DAY_SECONDS = 86_400
#: Events read per page when the operational report pages the joins and sweeps.
_PAGE_SIZE = DEFAULT_SCAN_LIMIT
_RATE_TOLERANCE = 1e-9
#: Below this within-stratum sum of squares the arm is taken not to vary.
_ARM_SS_TOLERANCE = 1e-9
#: Cap on one permutation block's cells, so memory stays flat at any N.
_BLOCK_CELLS = 2_000_000
#: Shifts tried when searching for the MDE at the target power.
_POWER_GRID_POINTS = 241
#: z(0.975) + z(0.80): the normal-approximation MDE multiplier.
_MDE_MULTIPLIER = 2.8016
_SOURCE_SYSTEM_DEFAULT = "claude-code"
#: A spread, or a stratum that can hold both arms, needs two tasks.
_PAIR = 2
#: The pre-registration's 50/50 split, simulated when no rate in (0, 1) ran.
_PLANNED_SHARE = 0.5
#: Days of evidence the pre-registration's MDE table reads.
HORIZON_DAYS = (30, 60, 90)
#: The analytic MDE needs ``N - 2 >= 4`` degrees of freedom; the prestudy
#: leaves it undefined below.
MIN_FORMULA_N = 6
#: The pre-registration's "10% effect".
_TEN_PERCENT = 0.1
_EMPTY_WINDOW = "the evidence window is empty"
#: A build as ``analyze health`` keys one: the stamped ``(version, commit)``,
#: each ``None`` when the row carries no usable value. ``by_commit`` groups on
#: the commit alone (:func:`_build_group`).
BuildKey = tuple[str | None, str | None]
#: A build serving fewer withheld analysed tasks than this joins the pooled row.
BY_COMMIT_POOL_THRESHOLD = 5
#: The pooled row's ``build``.
OTHER_BUILD = "other"
BY_COMMIT_VERDICT = "descriptive, not decisive"
_BY_COMMIT_NOTE = (
    "Descriptive and non-decisive; carries no inference and cannot overturn "
    "or rescue the primary. difference is the served mean minus the withheld "
    "mean of each row's tasks, null when an arm holds none. A build serving "
    f"fewer than {BY_COMMIT_POOL_THRESHOLD} withheld analysed tasks is pooled "
    f"into one row named {OTHER_BUILD!r}, whose difference is computed over "
    "the pooled tasks. Each analysed task is counted "
    "once, under the build stamped on the first pack of its join (the pack "
    "that sets its arm), and a task whose packs span several builds is also "
    "counted in units_spanning_builds. A build is its stamped "
    "commit, so one commit under several versions is one row that names each; "
    "a build with no commit keeps its version as the key, and a pack with no "
    f"usable stamp reads {NO_PROVENANCE_LABEL!r}."
)
_NO_ELIGIBLE = "no eligible task"

_PRE_TREATMENT_NOT_APPLIED = (
    "Not applied: no eligible task's join records the first retrieval's "
    "position against both a stop hook's feedback and the first commit "
    "(joins written before capture recorded them, or no task reached the "
    "rule), so a first retrieval made after the work cannot be told apart."
)
#: The last tenth of a session's tool calls, as an integer comparison on the
#: calls made before the retrieval: ``(ordinal - 1) / calls >= 9 / 10``.
_LAST_TENTH_NUMERATOR = 9
_LAST_TENTH_DENOMINATOR = 10
_NON_EPHEMERAL_NOTE = (
    "Upstream: session capture writes no join for a session in an ephemeral "
    "project, so none reaches this analysis or its counts."
)
#: The join's covariate block and its two keys, written by
#: ``SessionDigest.covariates_payload`` (``tests/unit/analyze/
#: test_holdout_capture_contract.py`` keeps the two sides joined).
_COVARIATES_KEY = "covariates"
_BRIEF_CHARS_KEY = "brief_chars"
_AGENT_TYPE_KEY = "agent_type_digest"
#: An agent type with fewer tasks than this, in an adjustment's subset, is
#: pooled with the other rare ones before its indicators are built.
_MIN_LEVEL_TASKS = 3
#: An adjustment with fewer residual degrees of freedom is not measured.
_MIN_RESIDUAL_DF = 4
#: An adjustment whose covariates explain more of the arm's within-stratum
#: variance than this is not measured: the arm is nearly a function of them,
#: so the residuals carry no arm contrast and the test reads a null.
_MAX_ARM_R2 = 0.9
#: The verdict of every secondary result. It is never the primary's.
SECONDARY_VERDICT = "secondary_not_decisive"
_NOT_MEASURABLE = "not_measurable"
_NO_COVARIATES = (
    "no analysed task's join records the covariates (joins written before "
    "capture recorded them)"
)
_BRIEF_LENGTH = "brief_length"
_BRIEF_LENGTH_AND_AGENT_TYPE = "brief_length_and_agent_type"
#: ``(name, preregistered, with_agent_type)`` of each covariate adjustment, in
#: the order the report lists them.
_ADJUSTMENT_SPECS = (
    (_BRIEF_LENGTH, True, False),
    (_BRIEF_LENGTH_AND_AGENT_TYPE, True, True),
)


class HoldoutAnalysisError(ValueError):
    """The analysis cannot run as asked; the message says what to change."""


# ---------------------------------------------------------------------------
# Report models
# ---------------------------------------------------------------------------


class HoldoutRows(TrellisModel):
    """``PACK_ASSEMBLED`` rows inside the evidence window."""

    scanned: int = 0
    without_holdout_key: int = 0
    by_rate: dict[str, int] = Field(default_factory=dict)
    at_rate: int = 0
    withheld_at_rate: int = 0


class HoldoutFunnel(TrellisModel):
    """Every captured session, from scanned join to analysed unit.

    Each stage counts the sessions it removes, in order, so the stage
    counts from ``main_sessions`` to ``pre_treatment_excluded`` plus
    ``eligible`` sum to ``sessions`` (the ``no_retrieval_*`` fields split
    ``no_retrieval`` and are not stages), and ``eligible`` minus
    ``cut_offs_excluded`` and ``outcome_missing`` is ``analysed``.
    ``pre_treatment_excluded`` is the last stage before ``eligible``: tasks
    whose first retrieval followed a stop hook's feedback or the session's
    first commit. ``pre_treatment_excluded_after_commit`` is the part of them
    that followed a commit, whether or not hook feedback came first too.
    ``eligible_with_unparsed_pack_ids`` is not a stage: it counts the
    eligible tasks whose join reports a pack id the capture could not parse,
    so their first parsed pack may not be their first call.

    ``no_retrieval`` is the total of four sub-counts, by why the join holds
    no pack: ``never_called`` (no retrieval result in the transcript),
    ``errored`` (every retrieval result was an error, e.g. a transport
    failure), ``unparsed`` (a result named a pack the capture could not
    read) and ``empty_answer`` (a result came back with no pack, as an empty
    answer does). ``pre_treatment_unknown`` is not a stage either: it counts
    the eligible tasks whose join predates ``retrieval_timing`` or lacks a
    usable value for either comparison and showed neither, which the
    exclusion could not decide and so kept.
    ``pre_treatment_hook_feedback_seen`` counts the decided tasks whose
    session held any hook feedback message: zero across a population that
    ran under a stop hook means the capture's pattern matches nothing.
    ``post_hoc_measured`` counts the tasks that reached the pre-treatment
    rule, kept or excluded, whose join carries every position the post-hoc
    share needs, and ``post_hoc_after_work`` those of them whose first
    retrieval came after hook feedback, after the first commit or in the
    last 10% of the session's tool calls. Neither is a stage.
    """

    joins_scanned: int = 0
    sessions: int = 0
    main_sessions: int = 0
    no_outcome: int = 0
    no_retrieval: int = 0
    no_retrieval_never_called: int = 0
    no_retrieval_errored: int = 0
    no_retrieval_unparsed: int = 0
    no_retrieval_empty_answer: int = 0
    first_pack_not_found: int = 0
    outside_window: int = 0
    first_pack_old_build: int = 0
    other_rate: int = 0
    empty_first_pack: int = 0
    unfinished: int = 0
    pre_treatment_excluded: int = 0
    pre_treatment_excluded_after_commit: int = 0
    eligible: int = 0
    pre_treatment_unknown: int = 0
    pre_treatment_hook_feedback_seen: int = 0
    post_hoc_measured: int = 0
    post_hoc_after_work: int = 0
    cut_offs_excluded: int = 0
    outcome_missing: int = 0
    analysed: int = 0
    eligible_with_unparsed_pack_ids: int = 0


class HoldoutExclusion(TrellisModel):
    """One pre-registered population rule or exclusion, and what it removed.

    ``excluded`` is ``None`` when this analysis cannot count what the rule
    removed: it was not applied, or it was applied before the rows it reads.
    ``unknown`` is how many units the rule could not decide and so kept, for
    a rule that reads a field some joins lack: ``applied`` with a non-zero
    ``unknown`` is "partially applied". ``None`` for a rule that has no
    such units.
    """

    name: str
    timing: str
    applied: bool
    excluded: int | None
    note: str
    unknown: int | None = None


class ArmCounts(TrellisModel):
    served: int = 0
    withheld: int = 0


class ArmShares(TrellisModel):
    served: float | None = None
    withheld: float | None = None


class ArmRatioCheck(TrellisModel):
    """An exact two-sided binomial test of the withheld share against the rate."""

    population: str
    n: int
    withheld: int
    expected_share: float
    p_value: float


class HoldoutHorizon(TrellisModel):
    """The analytic MDE after ``days`` of evidence at the measured rate.

    ``n`` is the measured count per 30 days scaled to ``days``. ``ratio`` is
    ``exp(mde)``, the multiplicative change a log1p outcome's MDE stands
    for; ``share_of_mean`` is ``mde`` over the mean it is compared with, for
    an outcome on its own scale. ``not_measurable`` says why ``mde`` is
    ``None``.
    """

    days: int
    n: float | None
    mde: float | None
    ratio: float | None
    share_of_mean: float | None
    not_measurable: str | None


class HoldoutSessions(TrellisModel):
    """Main sessions with their sub-agent tasks rolled up (the prestudy's unit).

    A main session is its own join plus every join naming it as parent,
    dated by when capture wrote the latest of those joins (the prestudy
    dated a session by its start); one dated outside the window is not
    counted. One whose main transcript never joined, or with a join no
    completed sweep has settled, is counted and left out. Of the rest,
    ``reaching_retrieval`` made a retrieval call (a parsed pack id or a
    retrieval result), ``eligible`` got a non-empty pack in its own arm's
    terms, and ``analysed`` is eligible with an outcome on every join,
    summed field by field. Every pack counts whatever its rate, and one
    from a build before #701, which records no holdout, counts as served;
    the task figures keep only the analysed rate's rows. Cut-offs are kept,
    as in the prestudy. ``outcome_sd`` is the plain SD of the analysed
    sessions' outcomes. Because every build's packs count, the figures per
    30 days and the MDE horizons divide by the whole window the scan
    covers, not by the task window, and ``note`` says so.
    """

    rolled_up: int
    not_finished: int
    without_main_join: int
    reaching_retrieval: int
    reaching_retrieval_per_30d: float | None
    eligible: int
    eligible_per_30d: float | None
    analysed: int
    analysed_per_30d: float | None
    outcome_sd: float | None
    mde_by_horizon: list[HoldoutHorizon]
    note: str
    not_measurable: dict[str, str] = Field(default_factory=dict)


class HoldoutDescriptive(TrellisModel):
    """The pre-registration's [R] re-measure, reported in every flag state.

    ``between_parent_share`` is bias-adjusted (epsilon-squared: one minus
    the within-parent variance over the total variance), floored at 0, as
    in the prestudy, and taken over the analysed tasks like the SDs it
    compares; the prestudy's also counted cut-offs, as ``itt`` does.
    ``pr_base_rate_served`` counts served-arm tasks only;
    ``prs_created_mean`` is over both arms. ``top_parent_share`` is the
    largest parent session's share of eligible tasks, both arms and
    cut-offs included. The figures per 30 days divide by the task window
    (``HoldoutReport.task_window_days``). ``mde_by_horizon`` uses the
    within-parent SD and N from analysed tasks per 30 days;
    ``n_for_10pct_effect`` is the N that MDE formula needs for x0.9 on a
    log1p outcome, or for 10% of the served-arm mean otherwise.
    ``not_measurable`` maps each ``None`` figure to what the rows lack.
    """

    eligible_tasks: int
    eligible_per_30d: float | None
    analysed_tasks: int
    analysed_per_30d: float | None
    outcome_sd_within_parent: float | None
    outcome_sd_total: float | None
    between_parent_share: float | None
    parents: int
    packs_per_task: float | None
    tasks_with_several_packs: int
    post_hoc_share: float | None
    post_hoc_note: str
    cut_off_share: float | None
    cut_off_share_by_arm: ArmShares
    pr_base_rate_served: float | None
    prs_created_mean: float | None
    eligible_by_arm: ArmCounts
    cut_offs_by_arm: ArmCounts
    analysed_by_arm: ArmCounts
    tasks_with_both_arms: int
    arm_ratio: list[ArmRatioCheck]
    top_parent_share: float | None
    mde_by_horizon: list[HoldoutHorizon]
    #: The withheld share ``mde_by_horizon`` and ``n_for_10pct_effect`` size at:
    #: the analysed ``--rate`` when it lies in (0, 1), else the planned 0.5.
    mde_withheld_share: float
    n_for_10pct_effect: int | None
    sessions: HoldoutSessions
    not_measurable: dict[str, str] = Field(default_factory=dict)


class HoldoutSettledWindow(TrellisModel):
    """Whether the capture sweeps have settled past a read's ``--until``.

    Computed from the sweeps in the event log and nothing else. A task whose
    first pack came just before ``until`` is joined by the first completed
    sweep at or after it, and counts as finished only when a later sweep ran
    ``settle_hours`` after that join. Until then the window is incomplete
    and the read is refused (:class:`HoldoutRefusal`). Not checked when no
    ``until`` was given: a window ending now always holds unfinished tasks.
    Several source systems must each be settled.

    ``needs_sweep_after`` is the time a completed sweep must reach for the
    window to settle, and ``None`` when it has. The read is repeatable only
    from then on.

    The window is also unsettled while an in-window, in-rate task is
    unfinished, whatever its source: a join stamped after its source's last
    sweep is dropped from the read, so ``reason`` says so, with no count, and
    a later sweep settles it.
    """

    checked: bool
    settled: bool | None
    needs_sweep_after: str | None
    latest_sweep: str | None
    reason: str | None


class HoldoutInference(TrellisModel):
    """The primary analysis, or the reason it cannot run."""

    status: str
    verdict: str
    mean_served: float | None
    mean_withheld: float | None
    difference: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    alpha: float
    permutations: int
    bootstraps: int
    strata: int
    strata_both_arms: int
    strata_one_arm: int
    tasks_in_one_arm_strata: int
    #: The share of the estimator's total weight (``n1*n0/n`` summed over the
    #: strata) held by the heaviest stratum: a weight share, not a task share.
    #: ``None`` whenever the primary does not run.
    top_stratum_weight_share: float | None = None


class HoldoutSecondaryInference(TrellisModel):
    """A secondary test: the primary's machinery and none of its verdict.

    ``verdict`` is always :data:`SECONDARY_VERDICT`, so nothing here reads as a
    detection or a null. An adjusted result carries ``mean_residual_served``
    and ``mean_residual_withheld`` (the arms' mean residuals, which are not
    outcome means and sit under no outcome-mean key); the unadjusted run on
    the same tasks carries the outcome means in ``mean_served`` and
    ``mean_withheld``. The other arm's pair is ``None``.
    """

    status: str
    verdict: str
    mean_served: float | None
    mean_withheld: float | None
    mean_residual_served: float | None
    mean_residual_withheld: float | None
    difference: float | None
    ci_low: float | None
    ci_high: float | None
    p_value: float | None
    permutations: int
    bootstraps: int
    strata: int
    strata_both_arms: int


class HoldoutAdjustment(TrellisModel):
    """One covariate-adjusted fit of the secondary analysis, or why it has none.

    ``n_used + n_missing_covariate`` is the number of analysed tasks; a task
    lacking a covariate the adjustment needs is dropped, never imputed.
    ``agent_type_levels`` counts the levels after rare ones are pooled and is
    ``None`` for an adjustment that has no agent type. ``df_residual`` is
    ``n_used`` less the design's rank. ``inference`` is the primary's test run
    on the residuals; its bootstrap interval holds the fitted coefficients
    fixed. ``unadjusted_same_subset`` is the same test on the raw outcomes of
    the same ``n_used`` tasks, so the gap between its point estimate and
    ``inference``'s is the adjustment alone (the p-values and intervals use
    separate resampling streams and also differ by Monte Carlo noise), and
    the gap to the primary also includes the subset.
    ``arm_balance_r2`` is the share of the arm's within-stratum variance the
    covariates explain; above 0.9 the adjustment is ``not_measurable``.
    """

    name: str
    preregistered: bool
    status: str
    reason: str | None
    n_used: int
    n_missing_covariate: int
    agent_type_levels: int | None
    df_residual: int | None
    arm_balance_r2: float | None
    inference: HoldoutSecondaryInference | None
    unadjusted_same_subset: HoldoutSecondaryInference | None


class HoldoutCovariateAdjusted(TrellisModel):
    """The secondary, covariate-adjusted analysis. It decides nothing."""

    status: str
    note: str
    adjustments: list[HoldoutAdjustment]


class HoldoutPower(TrellisModel):
    """Achieved power at the realised N against the planned figures."""

    status: str
    planned_mde: float
    planned_n: int
    target_power: float
    withheld_share: float
    realised_n: int
    realised_sd: float | None
    power_at_planned_mde: float | None
    mde_at_target_power: float | None
    sims: int
    sim_permutations: int


class HoldoutGuardrailArm(TrellisModel):
    """One arm's guardrail: the mean over the ``n`` tasks it reads.

    ``missing`` counts the arm's tasks in the guardrail's task set that
    lack its field, never for the cut-off rate, which reads a task without
    the field as not cut off; ``not_measurable`` says why ``value`` is
    ``None``.
    """

    n: int
    value: float | None
    missing: int
    not_measurable: str | None


class HoldoutGuardrail(TrellisModel):
    """A pre-registered guardrail per arm, with no test attached.

    ``reads`` names the join field it is computed from and ``task_set``
    the tasks it averages over. ``withheld`` is ``None`` when no eligible
    task is in the withheld arm.
    """

    name: str
    label: str
    reads: str
    task_set: str
    served: HoldoutGuardrailArm
    withheld: HoldoutGuardrailArm | None


class HoldoutGuardrails(TrellisModel):
    """The pre-registration's guardrails: reported per arm, never decisive."""

    status: str
    note: str
    measures: list[HoldoutGuardrail]


class HoldoutBuildArm(TrellisModel):
    """One arm's analysed tasks under one build; a mean of nothing is ``None``."""

    n: int
    outcome_mean: float | None


class HoldoutBuildRow(TrellisModel):
    """The analysed tasks attributed to one build, split by arm.

    ``first_seen`` and ``last_seen`` are the earliest and latest first-pack
    times of the tasks counted under the build, as ISO-8601 UTC strings.
    """

    build: str
    first_seen: str
    last_seen: str
    served: HoldoutBuildArm
    withheld: HoldoutBuildArm
    #: Served mean minus withheld mean; ``None`` when either arm is empty.
    #: Descriptive: it has no p-value and decides nothing.
    difference: float | None = None


class HoldoutByCommit(TrellisModel):
    """The analysed tasks per serving build: descriptive, never an estimate.

    Rows are in first-seen order, the pooled ``other`` row last. A build
    serving fewer than :data:`BY_COMMIT_POOL_THRESHOLD` withheld analysed
    tasks is pooled into it, and ``pooled_builds`` counts those builds.
    A task whose packs span several builds is
    counted once, under the build of its first pack (the one that sets its
    arm), and again in ``units_spanning_builds``. ``build`` is the
    ``(version, commit)`` label ``analyze health`` gives the same stamp, or
    ``v1, v2 @ commit`` when one commit was served under several versions.
    """

    rows: list[HoldoutBuildRow]
    units_spanning_builds: int
    note: str
    verdict: str = BY_COMMIT_VERDICT
    pool_threshold: int = BY_COMMIT_POOL_THRESHOLD
    pooled_builds: int = 0


class HoldoutParentSubset(TrellisModel):
    """The primary statistic on one subset of the analysed tasks, and no more.

    ``difference`` is :func:`weighted_difference`, the primary's estimator over
    the primary's strata, on the subset's tasks alone. ``n`` counts the
    subset's analysed tasks per arm. There is no p-value, no interval and no
    verdict. ``reason`` says why ``difference`` is ``None`` (an arm, or every
    two-arm stratum, is missing from the subset); it is ``None`` otherwise.
    """

    n: ArmCounts
    difference: float | None
    reason: str | None


class HoldoutParentMean(TrellisModel):
    """The per-parent differences averaged with each parent weighted equally.

    A parent's difference is the plain served mean minus the withheld mean of
    its analysed tasks. ``parents_both_arms`` counts the parents that have
    analysed tasks in both arms, the ones the mean is taken over, and ``n``
    counts those parents' tasks per arm. ``parents_one_arm`` counts the parents
    left out because every analysed task they hold is in one arm. ``reason``
    says why ``mean_difference`` is ``None``.
    """

    n: ArmCounts
    parents_both_arms: int
    parents_one_arm: int
    mean_difference: float | None
    reason: str | None


class HoldoutParentConcentration(TrellisModel):
    """How far one parent session carries the primary: descriptive, non-decisive.

    The pre-registration declared it before any outcome was read. It reads the
    primary's analysed tasks (so ``--itt`` moves it exactly as it moves the
    primary) and no other data. ``top_parent`` is the parent
    ``descriptive.top_parent_share`` measures, the one with the most eligible
    tasks (a tie goes to the parent met first in the join scan);
    ``other_parents`` is every other parent's analysed tasks; and
    ``equal_parent_weight`` is :class:`HoldoutParentMean`. No parent session id
    is reported. It cannot overturn or rescue the primary.
    """

    top_parent: HoldoutParentSubset
    other_parents: HoldoutParentSubset
    equal_parent_weight: HoldoutParentMean
    note: str


class HoldoutOperationalSessions(TrellisModel):
    """Main transcripts, each as its own first pack fixes it, with no roll-up.

    The full report rolls a main session up with its sub-agents' joins and
    admits it on the latest of them. Neither is fixed by a first pack, so this
    counts a main transcript's own first pack instead: ``with_first_pack``
    names one that assembled a pack, ``eligible`` one whose first pack held
    items (or would have, if withheld). A retrieval that assembled no pack has
    no first pack to anchor on and is not counted.
    """

    with_first_pack: int
    with_first_pack_per_30d: float | None
    eligible: int
    eligible_per_30d: float | None
    note: str
    not_measurable: dict[str, str] = Field(default_factory=dict)


class HoldoutOperationalFunnel(TrellisModel):
    """:class:`HoldoutFunnel` less every count a post-treatment value moves.

    The stages, in order, over the sub-agent joins admitted on their first
    pack, each read from its session's earliest join. Absent: the join and
    session totals, ``main_sessions`` (counted under the sessions block, on each
    transcript's own first pack), ``outside_window`` and ``unfinished`` (each is
    a function of when a join was written, and capture writes a join again when
    its session goes on), the cut-off, outcome-missing and analysed counts
    (outcome values), the post-hoc counts (the session's tool-call count), the
    hook-feedback-seen count (feedback however late) and the unparsed-pack-id
    count (a whole session's retrievals). A join with no pack, or whose first
    pack has no row, has no first pack to window or admit it on, so it is
    windowed on its join time and counted pooled. ``no_outcome`` stays: whether
    a join carries an outcome block decides eligibility, and the arm-ratio check
    reads the arms of the tasks that remain.
    """

    no_outcome: int = 0
    no_retrieval: int = 0
    no_retrieval_never_called: int = 0
    no_retrieval_errored: int = 0
    no_retrieval_unparsed: int = 0
    no_retrieval_empty_answer: int = 0
    first_pack_not_found: int = 0
    first_pack_old_build: int = 0
    other_rate: int = 0
    empty_first_pack: int = 0
    pre_treatment_excluded: int = 0
    pre_treatment_excluded_after_commit: int = 0
    eligible: int = 0
    pre_treatment_unknown: int = 0


#: Either funnel: the stages both count are the ones the shared code touches.
_AnyFunnel = HoldoutFunnel | HoldoutOperationalFunnel


class HoldoutOperationalDescriptive(TrellisModel):
    """:class:`HoldoutDescriptive` less every figure a post-treatment value moves.

    Counts of eligible tasks, by arm, and their arrival rate, the parent
    concentration, the arm-ratio checks and the main-transcript counts. Eligible
    here is admitted on a task's first pack, so it can differ from the full
    report's on the same night. Nothing here is per task after its first pack:
    no packs per task, no pack row count, no cut-off or analysed count, no
    post-hoc share.
    """

    eligible_tasks: int
    eligible_per_30d: float | None
    eligible_by_arm: ArmCounts
    arm_ratio: list[ArmRatioCheck]
    top_parent_share: float | None
    sessions: HoldoutOperationalSessions
    not_measurable: dict[str, str] = Field(default_factory=dict)


class HoldoutCovariateCoverage(TrellisModel):
    """How many eligible tasks carry the covariates an adjustment needs.

    The counts :class:`HoldoutAdjustment` reports as ``n_used`` and
    ``n_missing_covariate``, over eligible tasks rather than analysed ones,
    with no fit.
    """

    name: str
    preregistered: bool
    n_used: int
    n_missing_covariate: int


class HoldoutBuildCountRow(TrellisModel):
    """The eligible tasks attributed to one commit, split by arm, as counts.

    ``build`` is named as the outcome read's row is: the commit, with every
    version stamped under it.
    """

    build: str
    first_seen: str
    last_seen: str
    served: int
    withheld: int


class HoldoutOperationalByCommit(TrellisModel):
    """:class:`HoldoutByCommit` as counts of eligible tasks, with no outcome.

    Rows are in first-seen order. There is no spanning-builds count: whether
    a task's later packs came from another build is a fact about packs after
    the first.
    """

    rows: list[HoldoutBuildCountRow]
    note: str


class HoldoutOperationalReport(TrellisModel):
    """Whether the experiment is running, from what a task's first pack fixed.

    Every field is a count, a rate, a window, a configuration echo or a note.
    There is no outcome mean, estimate, interval, outcome p-value, power, SD,
    guardrail or covariate fit, no pack row count, and the seed is left out
    because nothing here is random. The report reads the capture joins, the
    capture sweeps and each join's first pack, fetched by id, and nothing else
    from the pack stream. A figure depends only on values fixed when a task's
    first pack was assembled (that pack's time, arm draw, build and rate, and
    the join's agent type, brief and the two timing flags set before the first
    retrieval, read from the session's earliest join) and on capture sweep
    times. One exception is disclosed: whether a join carries an outcome block
    (tested for presence, never read). A task is admitted and windowed on its
    first pack, so ``eligible`` can differ from the full report's on the same
    night. ``outcome`` and ``itt`` are not echoed: they only choose which tasks
    are analysed, and this report analyses none.
    """

    status: str = "ok"
    mode: str = "operational"
    window_days: int
    since: str
    until: str
    task_window_since: str
    task_window_days: float
    rate: float | None
    settle_hours: float
    funnel: HoldoutOperationalFunnel
    exclusions: list[HoldoutExclusion]
    descriptive: HoldoutOperationalDescriptive
    covariate_coverage: list[HoldoutCovariateCoverage]
    #: Set only when ``by_commit`` is asked for, and absent from a dump
    #: otherwise, as in :class:`HoldoutReport`.
    by_commit: HoldoutOperationalByCommit | None = None
    notes: list[str] = Field(default_factory=list)

    @model_serializer(mode="wrap")
    def _omit_unrequested_by_commit(self, handler: Any) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.by_commit is None:
            dumped.pop("by_commit", None)
        return dumped


class HoldoutReport(TrellisModel):
    status: str = "ok"
    window_days: int
    effective_window_days: float
    since: str
    until: str
    task_window_since: str
    task_window_days: float
    rate: float | None
    outcome: str
    itt: bool
    seed: int
    settle_hours: float
    rows: HoldoutRows
    funnel: HoldoutFunnel
    exclusions: list[HoldoutExclusion]
    descriptive: HoldoutDescriptive
    inference: HoldoutInference
    settled_window: HoldoutSettledWindow
    covariate_adjusted: HoldoutCovariateAdjusted
    power: HoldoutPower
    guardrails: HoldoutGuardrails
    #: Set only when ``by_commit`` is asked for, and absent from a dump
    #: otherwise, so every other caller's payload is what it always was.
    by_commit: HoldoutByCommit | None = None
    scan: ScanCoverage
    notes: list[str] = Field(default_factory=list)
    #: The declared parent-concentration sensitivity. Last, so every key
    #: before it keeps its place in the dump.
    parent_concentration: HoldoutParentConcentration

    @model_serializer(mode="wrap")
    def _omit_unrequested_by_commit(self, handler: Any) -> dict[str, Any]:
        dumped: dict[str, Any] = handler(self)
        if self.by_commit is None:
            dumped.pop("by_commit", None)
        return dumped


class HoldoutRefusal(TrellisModel):
    """What a checked read returns when its window has not settled.

    An allow-list: every key is listed here and nothing else is published, so
    a figure added to :class:`HoldoutReport` cannot reach a refused read by
    omission. It holds what the caller asked (``outcome``, ``rate`` as given
    and ``None`` when not given, ``itt``, ``settle_hours``, the window the
    caller's ``days`` and ``until`` fix), the planned MDE and N, and
    ``settled_window``. The evidence behind it is gathered, so the funnel
    counts and task units are computed and then discarded: none of it is
    published, and the refusal reports no count of tasks, so it does not move
    with a task's length, its pack calls or its outcome.

    Three values in ``settled_window`` still move with the store.
    ``needs_sweep_after`` is a single timestamp, pooled over the unfinished
    tasks, that moves with the latest of their last joins. ``latest_sweep``
    moves with the sweeps' own times, not with the sessions they parsed.
    ``reason`` says which sweeps are missing and carries no count, so it moves
    only with which source has no sweep, the sweeps' own times, whether some
    in-scope task is unfinished, which sources have an in-scope task (a join
    needs an outcome block to be in scope, read as presence only) and whether
    the scan was truncated. A missing outcome block can therefore turn a
    refusal into a full report; that is accepted.
    """

    status: str = WINDOW_NOT_SETTLED
    window_days: int
    since: str
    until: str
    rate: float | None
    outcome: str
    itt: bool
    settle_hours: float
    planned_mde: float
    planned_n: int
    settled_window: HoldoutSettledWindow
    notes: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Outcomes
# ---------------------------------------------------------------------------

_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def _is_count(value: object) -> TypeGuard[int | float]:
    """Whether ``value`` is a finite, non-negative number that is not a bool.

    An int too large for a float is not a count: ``math.isfinite`` raises on
    it, and the comparison below is exact for an int, so it cannot.
    """
    if isinstance(value, bool) or not isinstance(value, int | float):
        return False
    if isinstance(value, int):
        return 0 <= value <= sys.float_info.max
    return math.isfinite(value) and value >= 0


def _count(value: object) -> float | None:
    return float(value) if _is_count(value) else None


def _log1p_count(value: object) -> float | None:
    number = _count(value)
    return None if number is None else math.log1p(number)


def _log1p_tokens(outcome: Mapping[str, Any]) -> float | None:
    counts = [_count(outcome.get(name)) for name in _TOKEN_FIELDS]
    present = [count for count in counts if count is not None]
    return math.log1p(sum(present)) if present else None


def _any_commit(outcome: Mapping[str, Any]) -> float | None:
    commits = _count(outcome.get("commits"))
    return None if commits is None else float(commits > 0)


#: Outcomes read from ``SessionOutcome``; ``None`` means not captured. The
#: first four are the task's choices; ``log1p_commits`` and ``any_commit``
#: are the pre-registration's commit guardrails.
OUTCOMES: dict[str, Callable[[Mapping[str, Any]], float | None]] = {
    "log1p_turns": lambda outcome: _log1p_count(outcome.get("assistant_turns")),
    "prs_created": lambda outcome: _count(outcome.get("prs_created")),
    "log1p_tokens": _log1p_tokens,
    "commits": lambda outcome: _count(outcome.get("commits")),
    "log1p_commits": lambda outcome: _log1p_count(outcome.get("commits")),
    "any_commit": _any_commit,
}


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _codes(strata: npt.ArrayLike) -> npt.NDArray[np.intp]:
    """Stratum labels as dense integer codes ``0..G-1``."""
    _, inverse = np.unique(np.asarray(strata), return_inverse=True)
    return np.asarray(inverse, dtype=np.intp).reshape(-1)


@dataclass(frozen=True)
class _Design:
    """Per-unit centred outcomes and the total weight of one assignment."""

    codes: npt.NDArray[np.intp]
    centred: npt.NDArray[np.float64]
    total_weight: float


def _stratum_weights(
    served: npt.NDArray[np.bool_], codes: npt.NDArray[np.intp]
) -> npt.NDArray[np.float64]:
    """Each stratum's weight in the estimator, ``n1 * n0 / n``.

    Zero for a stratum holding one arm, and for a code no task carries. The
    estimator and the share of weight a stratum holds both read this.
    """
    groups = int(np.max(codes)) + 1 if codes.size else 0
    n = np.bincount(codes, minlength=groups).astype(float)
    n1 = np.bincount(codes, weights=served.astype(float), minlength=groups)
    present = n > 0
    weights = np.zeros(groups)
    weights[present] = n1[present] * (n[present] - n1[present]) / n[present]
    return weights


def _design(
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    codes: npt.NDArray[np.intp],
) -> _Design:
    groups = int(np.max(codes)) + 1 if codes.size else 0
    n = np.bincount(codes, minlength=groups).astype(float)
    present = n > 0
    weights = _stratum_weights(served, codes)
    means = np.zeros(groups)
    means[present] = (
        np.bincount(codes, weights=y, minlength=groups)[present] / n[present]
    )
    return _Design(codes, y - means[codes], float(weights.sum()))


def weighted_difference(
    y: npt.ArrayLike, served: npt.ArrayLike, strata: npt.ArrayLike
) -> float | None:
    """Served minus withheld, stratum by stratum, weighted by ``n1*n0/n``.

    Equal to ``sum(y_i - mean_s(i) for served i) / sum(n1*n0/n)``, the form
    the permutation test uses. ``None`` when no stratum holds both arms.
    """
    values = np.asarray(y, dtype=float)
    arms = np.asarray(served, dtype=bool)
    design = _design(values, arms, _codes(strata))
    if design.total_weight <= 0:
        return None
    return float(arms.astype(float) @ design.centred / design.total_weight)


def permute_within_strata(
    served: npt.ArrayLike,
    strata: npt.ArrayLike,
    rng: np.random.Generator,
    n: int,
) -> npt.NDArray[np.bool_]:
    """``n`` relabellings of ``served``, each shuffled inside every stratum.

    Row ``r`` keeps every stratum's number of served units: sorting
    ``code + U(0, 1)`` groups positions by stratum in a random order within
    each, and the stratum-sorted labels are written back onto them.
    """
    arms = np.asarray(served, dtype=bool)
    codes = _codes(strata)
    order = np.argsort(codes[None, :] + rng.random((n, codes.size)), axis=1)
    template = arms[np.argsort(codes, kind="stable")]
    perms = np.empty((n, codes.size), dtype=bool)
    np.put_along_axis(perms, order, np.broadcast_to(template, perms.shape), axis=1)
    return perms


def _exceed_tolerance(magnitude: float | npt.NDArray[np.float64]) -> Any:
    return 1e-9 * np.maximum(1.0, magnitude)


def permutation_p_value(
    y: npt.ArrayLike,
    served: npt.ArrayLike,
    strata: npt.ArrayLike,
    rng: np.random.Generator,
    permutations: int,
) -> float | None:
    """Two-sided p-value of :func:`weighted_difference` under the sharp null.

    ``(1 + b) / (permutations + 1)``, where ``b`` counts within-stratum
    permutations whose statistic is at least as far from zero as the
    observed one. ``None`` when no stratum holds both arms.
    """
    values = np.asarray(y, dtype=float)
    arms = np.asarray(served, dtype=bool)
    design = _design(values, arms, _codes(strata))
    if design.total_weight <= 0:
        return None
    observed = abs(float(arms.astype(float) @ design.centred / design.total_weight))
    threshold = observed - _exceed_tolerance(observed)
    block = max(1, min(1_000, _BLOCK_CELLS // max(1, values.size)))
    beyond = 0
    done = 0
    while done < permutations:
        size = min(block, permutations - done)
        perms = permute_within_strata(arms, design.codes, rng, size)
        stats = perms.astype(float) @ design.centred / design.total_weight
        beyond += int(np.count_nonzero(np.abs(stats) >= threshold))
        done += size
    return (1 + beyond) / (permutations + 1)


def bootstrap_ci(
    y: npt.ArrayLike,
    served: npt.ArrayLike,
    strata: npt.ArrayLike,
    rng: np.random.Generator,
    bootstraps: int,
    level: float = 0.95,
) -> tuple[float, float] | None:
    """Percentile interval of :func:`weighted_difference` over task resamples.

    Each replicate draws every stratum's tasks with replacement from that
    stratum, arm labels attached, and recomputes the ``n1*n0/n`` weights, so
    a stratum's arm split varies as it would in a fresh draw of tasks. A
    replicate in which no stratum holds both arms is dropped. ``None`` when
    no stratum holds both arms, or no replicate kept one.
    """
    values = np.asarray(y, dtype=float)
    arms = np.asarray(served, dtype=bool)
    codes = _codes(strata)
    if _design(values, arms, codes).total_weight <= 0:
        return None
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    sorted_y = values[order]
    sorted_served = arms[order].astype(float)
    sizes = np.bincount(sorted_codes)
    starts = np.concatenate(([0], np.cumsum(sizes)[:-1]))
    column_start = starts[sorted_codes]
    column_size = sizes[sorted_codes]
    block = max(1, min(bootstraps, _BLOCK_CELLS // max(1, values.size)))
    kept: list[npt.NDArray[np.float64]] = []
    done = 0
    while done < bootstraps:
        rows = min(block, bootstraps - done)
        picks = column_start + rng.integers(0, column_size, size=(rows, values.size))
        drawn_y = sorted_y[picks]
        drawn_served = sorted_served[picks]
        n1 = np.add.reduceat(drawn_served, starts, axis=1)
        n0 = sizes - n1
        sum1 = np.add.reduceat(drawn_y * drawn_served, starts, axis=1)
        sum0 = np.add.reduceat(drawn_y, starts, axis=1) - sum1
        both = (n1 > 0) & (n0 > 0)
        weights = np.where(both, n1 * n0 / sizes, 0.0)
        gaps = np.where(both, sum1 / np.maximum(n1, 1) - sum0 / np.maximum(n0, 1), 0.0)
        total = weights.sum(axis=1)
        good = total > 0
        kept.append((weights * gaps).sum(axis=1)[good] / total[good])
        done += rows
    stats = np.concatenate(kept)
    if stats.size == 0:
        return None
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(stats, [tail, 1.0 - tail])
    return float(low), float(high)


def simulate_power(
    pool: npt.ArrayLike,
    strata: npt.ArrayLike,
    rng: np.random.Generator,
    deltas: Sequence[float],
    *,
    sims: int,
    permutations: int = POWER_PERMUTATIONS,
    withheld_share: float = 0.5,
) -> list[float]:
    """Share of simulated experiments the permutation test rejects, per shift.

    Each simulation draws a stratified bootstrap of ``pool``, withholds
    each task with probability ``withheld_share``, adds ``delta`` to the
    served arm and runs the within-stratum permutation test at
    :data:`ALPHA`. A shift moves every relabelled statistic linearly, so
    one set of permutations serves every ``delta``.
    """
    outcomes = np.asarray(pool, dtype=float)
    codes = _codes(strata)
    groups = [np.flatnonzero(codes == code) for code in range(int(np.max(codes)) + 1)]
    sizes = np.bincount(codes).astype(float)
    shifts = np.asarray(deltas, dtype=float)
    rejections = np.zeros(shifts.size)
    for _ in range(sims):
        y = np.empty_like(outcomes)
        for members in groups:
            y[members] = outcomes[rng.choice(members, size=members.size)]
        served = rng.random(outcomes.size) >= withheld_share
        design = _design(y, served, codes)
        if design.total_weight <= 0:
            continue
        share_served = np.bincount(codes, weights=served.astype(float)) / sizes
        offsets = served.astype(float) - share_served[codes]
        perms = permute_within_strata(served, codes, rng, permutations).astype(float)
        base = perms @ design.centred
        slope = perms @ offsets
        observed = served.astype(float) @ design.centred / design.total_weight
        observed_stats = np.abs(observed + shifts)
        stats = np.abs(
            (base[None, :] + shifts[:, None] * slope[None, :]) / design.total_weight
        )
        threshold = observed_stats - _exceed_tolerance(observed_stats)
        beyond = np.count_nonzero(stats >= threshold[:, None], axis=1)
        rejections += (1 + beyond) / (permutations + 1) < ALPHA
    return [float(value) for value in rejections / sims]


def binomial_two_sided(k: int, n: int, p: float) -> float:
    """Exact two-sided binomial p-value: the mass of outcomes no likelier than ``k``."""
    if n <= 0:
        return 1.0
    if p <= 0.0:
        return 1.0 if k == 0 else 0.0
    if p >= 1.0:
        return 1.0 if k == n else 0.0
    log_p, log_q = math.log(p), math.log1p(-p)
    log_n = math.lgamma(n + 1)
    log_pmf = [
        log_n
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * log_p
        + (n - i) * log_q
        for i in range(n + 1)
    ]
    bound = log_pmf[k] + 1e-7
    return min(1.0, math.fsum(math.exp(value) for value in log_pmf if value <= bound))


def _t_quantile(p: float, df: float) -> float:
    """Student's t quantile by the Cornish-Fisher expansion, without SciPy.

    Four terms in ``1/df`` around the normal quantile: within 0.04% of the
    exact quantile at 4 degrees of freedom, the fewest :func:`analytic_mde`
    uses, and closer as ``df`` grows.
    """
    z = NormalDist().inv_cdf(p)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


def analytic_mde(sd: float, n: float, share: float = _PLANNED_SHARE) -> float | None:
    """The prestudy's MDE: ``(t(0.975) + t(0.80)) * sd * sqrt(1 / (n * p * (1 - p)))``.

    The two-sample formula for ``n`` units of which a share ``p`` is
    withheld, two-sided at :data:`ALPHA` with :data:`TARGET_POWER`, its t
    quantiles at ``n - 2`` degrees of freedom. ``p`` defaults to the 50/50
    split the prestudy sized at, where the variance factor is ``4 / n``; a
    run at another assignment rate passes its own share, because the same
    ``n`` buys a larger MDE the further the split is from even. ``None``
    below :data:`MIN_FORMULA_N` units, where the prestudy leaves it
    undefined.

    Raises:
        ValueError: ``share`` is not strictly between 0 and 1.
    """
    if not 0.0 < share < 1.0:
        message = f"share must be strictly between 0 and 1, got {share:g}"
        raise ValueError(message)
    if n < MIN_FORMULA_N:
        return None
    df = n - _PAIR
    multiplier = _t_quantile(1 - ALPHA / 2, df) + _t_quantile(TARGET_POWER, df)
    return multiplier * sd * math.sqrt(1 / (n * share * (1 - share)))


def share_for_rate(rate: float | None) -> float:
    """The withheld share the power figures size at for an assignment ``rate``.

    The rate itself when it is strictly between 0 and 1, otherwise the
    :data:`_PLANNED_SHARE` the prestudy sized at.
    """
    return rate if rate is not None and 0.0 < rate < 1.0 else _PLANNED_SHARE


def n_for_mde(sd: float, effect: float, share: float = _PLANNED_SHARE) -> int:
    """The smallest N whose :func:`analytic_mde` is at most ``effect``.

    Read at ``sd`` and the withheld ``share``.

    Raises:
        ValueError: ``effect`` is not positive.
    """
    if effect <= 0:
        message = f"effect must be positive, got {effect:g}"
        raise ValueError(message)

    def reaches(n: int) -> bool:
        mde = analytic_mde(sd, n, share)
        return mde is not None and mde <= effect

    low, high = MIN_FORMULA_N - 1, MIN_FORMULA_N
    while not reaches(high):
        low, high = high, 2 * high
    while high - low > 1:
        middle = (low + high) // 2
        if reaches(middle):
            high = middle
        else:
            low = middle
    return high


# ---------------------------------------------------------------------------
# Units
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class _Arrival:
    """An eligible task as the first pack fixes it, before treatment can act.

    Everything here is settled by the task's first pack and the join's brief
    and covariates. Both reports build these; the operational report counts
    over them and reads nothing else of the task, so a figure over them cannot
    depend on a post-treatment value.
    """

    parent: str
    stratum: str
    withheld: bool
    #: The ``(version, commit)`` of the pack that sets the task's arm, and
    #: that pack's time; only ``by_commit`` reads them.
    build: BuildKey
    first_pack_at: datetime
    #: The brief's length in characters, and a pseudonymous handle for the
    #: sub-agent's type, from the join's ``covariates``; ``None`` when the
    #: join lacks one or holds an unusable value. The handle is only compared
    #: for equality and never reaches the report.
    brief_chars: float | None = None
    agent_type: str | None = None


@dataclass(kw_only=True)
class _Unit(_Arrival):
    """An :class:`_Arrival` with the post-treatment facts the full report reads."""

    packs: int
    both_arms: bool
    cut_off: bool
    outcome: Mapping[str, Any]
    #: Whether the task's packs came from more than one build; only
    #: ``by_commit`` reads it.
    spans_builds: bool


@dataclass(frozen=True)
class _Assignment:
    """A join's first pack at the rate: when it was drawn and which arm it drew."""

    at: datetime
    withheld: bool


@dataclass
class _MainTranscripts:
    """Main joins counted on their own first pack; no sub-agent is rolled in."""

    with_first_pack: int = 0
    eligible: int = 0


@dataclass
class _Rows:
    window: list[Event] = field(default_factory=list)

    def report(self, rate: float | None) -> HoldoutRows:
        keyed = [e for e in self.window if HOLDOUT_KEY in (e.payload or {})]
        at_rate = [e for e in keyed if _matches_rate(e.payload or {}, rate)]
        return HoldoutRows(
            scanned=len(self.window),
            without_holdout_key=len(self.window) - len(keyed),
            by_rate=dict(
                sorted(Counter(_rate_label(e.payload) for e in keyed).items())
            ),
            at_rate=len(at_rate),
            withheld_at_rate=sum(is_holdout(e.payload) for e in at_rate),
        )


def _as_utc(moment: datetime) -> datetime:
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def _rate_value(payload: Mapping[str, Any] | None) -> float | None:
    value = (payload or {}).get(HOLDOUT_RATE_KEY)
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    try:
        return float(value)
    except OverflowError:
        return None


def _rate_label(payload: Mapping[str, Any] | None) -> str:
    value = _rate_value(payload)
    return "unknown" if value is None else f"{value:g}"


def _matches_rate(payload: Mapping[str, Any], rate: float | None) -> bool:
    value = _rate_value(payload)
    return (
        rate is not None and value is not None and abs(value - rate) <= _RATE_TOLERANCE
    )


def _section_items(sections: object) -> int:
    if not isinstance(sections, list):
        return 0
    total = 0
    for section in sections:
        if not isinstance(section, Mapping):
            continue
        count = section.get("items_count")
        if isinstance(count, int) and not isinstance(count, bool):
            total += count
        elif isinstance(section.get("item_ids"), list):
            total += len(section["item_ids"])
    return total


def _pack_size(payload: Mapping[str, Any]) -> int:
    """Items the pack held, or would have held when it was withheld."""
    if is_holdout(payload):
        items = payload.get(HOLDOUT_ITEMS_KEY)
        if isinstance(items, list):
            return len(items)
        return _section_items(payload.get(HOLDOUT_SECTIONS_KEY))
    for key in ("items_count", "total_items"):
        count = payload.get(key)
        if isinstance(count, int) and not isinstance(count, bool):
            return count
    ids = payload.get("injected_item_ids")
    if isinstance(ids, list):
        return len(ids)
    return _section_items(payload.get("sections"))


def _iso_week(moment: datetime) -> str:
    year, week, _ = moment.isocalendar()
    return f"{year}-W{week:02d}"


def _completed_sweeps(events: Sequence[Event]) -> dict[str, list[datetime]]:
    """Every completed capture sweep per source system, oldest first.

    A dry run settles nothing, and neither does a sweep that parsed no session
    and lost some to an error: it wrote no join, so a task's join is not
    finished by it. A sweep that parsed none and errored none had nothing to
    do, and counts. This one helper feeds the settled window and
    :func:`_finished`, so the two agree.
    """
    found: dict[str, list[datetime]] = {}
    for event in events:
        payload = event.payload or {}
        if payload.get("dry_run") is True:
            continue
        if payload.get("sessions_parsed") == 0 and (
            _count(payload.get("sessions_errored")) or 0
        ):
            continue
        source = payload.get("source_system")
        if not isinstance(source, str) or not source:
            if not event.entity_id:
                continue
            source = event.entity_id.removeprefix("capture:")
        found.setdefault(source, []).append(_as_utc(event.occurred_at))
    return {source: sorted(times) for source, times in found.items()}


def _latest_sweeps(events: Sequence[Event]) -> dict[str, datetime]:
    """The latest completed, non-dry-run capture sweep per source system."""
    return {source: times[-1] for source, times in _completed_sweeps(events).items()}


def _join_source(join: Event) -> str:
    source = (join.payload or {}).get("source_system")
    return source if isinstance(source, str) and source else _SOURCE_SYSTEM_DEFAULT


@dataclass
class _SettleScope:
    """The joins a settled-window check reads: the tasks a read can analyse.

    ``joins`` holds every join that cleared the first pack's window, rate and
    size checks, the tasks the read would count were their windows settled;
    ``unfinished`` those of them that no completed sweep has followed by the
    settle allowance. A join outside the window or the rate, or one a
    retired source wrote, is in neither, so it cannot hold a read open.
    """

    joins: list[Event] = field(default_factory=list)
    unfinished: list[Event] = field(default_factory=list)


#: The clause of a settled-window ``reason`` for in-scope tasks no sweep has
#: finished. A constant: it names no source, no count and no time, so what it
#: says does not depend on how many tasks were running or when they joined.
_UNFINISHED_REASON = (
    "some in-window tasks are not finished: no completed sweep has run {hours} "
    "h after their latest join"
)

#: The clause for a checked read whose event scan was truncated. A constant:
#: it carries no count of rows or events.
_TRUNCATED_REASON = (
    "the event scan was cut off by --limit before it reached the start of the "
    "window, so the window was not read in full; raise --limit"
)


def _settled_window(
    sweep_events: Sequence[Event],
    scope: _SettleScope,
    *,
    end: datetime,
    settle: timedelta,
    checked: bool,
    truncated: bool = False,
) -> HoldoutSettledWindow:
    """Whether every source's sweeps have settled past the window end.

    For each source system an in-scope task's join came from (the default
    source when there is none): the first completed sweep at or after
    ``end`` writes the joins of the tasks still running at it, and the window
    is settled once a later sweep ran ``settle`` after that one. A source
    with no sweep at or after ``end`` has not started to settle. The window
    is also unsettled while any in-scope task is unfinished: a join written
    after its source's last sweep (a re-parse, or a long task the second
    sweep rewrote) is dropped from the read, so a read that dropped it is
    not the readout. A later sweep settles it.

    A checked read whose event scan was truncated is not settled either: the
    scan kept the newest events and stopped short of the window start, so
    which unfinished task it saw depends on how many rows were written, and
    the clause that says so is a constant (:data:`_TRUNCATED_REASON`).
    """
    sweeps = _completed_sweeps(sweep_events)
    every = [at for times in sweeps.values() for at in times]
    latest = max(every).isoformat() if every else None
    if not checked:
        return HoldoutSettledWindow(
            checked=False,
            settled=None,
            needs_sweep_after=None,
            latest_sweep=latest,
            reason=None,
        )
    needs: list[datetime] = []
    reasons: list[str] = []
    hours = f"{settle.total_seconds() / 3600:g}"
    for source in sorted(
        {_join_source(join) for join in scope.joins} or {_SOURCE_SYSTEM_DEFAULT}
    ):
        times = sweeps.get(source, [])
        first = next((at for at in times if at >= end), None)
        if first is None:
            needs.append(end)
            reasons.append(
                f"no completed {source} sweep has run at or after the window "
                f"end {end.isoformat()}; the first writes the joins of the "
                f"last tasks and one {hours} h after it settles them"
            )
        elif not any(at >= first + settle for at in times):
            needs.append(first + settle)
            reasons.append(
                f"the first {source} sweep at or after the window end ran "
                f"{first.isoformat()} and no completed sweep has run "
                f"{hours} h after it, so the joins it wrote are not yet finished"
            )
    if scope.unfinished:
        stamped = max(_as_utc(join.occurred_at) for join in scope.unfinished)
        needs.append(stamped + settle)
        reasons.append(_UNFINISHED_REASON.format(hours=hours))
    if truncated:
        reasons.append(_TRUNCATED_REASON)
    settled = not needs and not truncated
    return HoldoutSettledWindow(
        checked=True,
        settled=settled,
        needs_sweep_after=max(needs).isoformat() if needs else None,
        latest_sweep=latest,
        reason=None if settled else "; ".join(reasons),
    )


def _pack_ids(payload: Mapping[str, Any]) -> list[str]:
    """The pack ids a join parsed, in call order."""
    return [p for p in payload.get("pack_ids") or [] if isinstance(p, str) and p]


def _count_no_retrieval(payload: Mapping[str, Any], funnel: _AnyFunnel) -> None:
    """Count a join that names no pack, by the reason its own counters give.

    The order is what each counter proves: no retrieval result at all is
    "never called"; a result the capture could not read says nothing about
    what it served, so it is "unparsed" before it is anything else; every
    result an error is "errored"; the rest came back with no pack.
    """
    funnel.no_retrieval += 1
    results = _count(payload.get("retrieval_results")) or 0
    if results <= 0:
        funnel.no_retrieval_never_called += 1
    elif (_count(payload.get("pack_ids_unparsed")) or 0) > 0:
        funnel.no_retrieval_unparsed += 1
    elif (_count(payload.get("retrieval_errors")) or 0) >= results:
        funnel.no_retrieval_errored += 1
    else:
        funnel.no_retrieval_empty_answer += 1


def _flag(timing: Mapping[str, Any], key: str) -> bool | None:
    """A timing comparison if it is a real boolean; ``null`` and any other
    type, like an absent key, is not an answer."""
    value = timing.get(key)
    return value if isinstance(value, bool) else None


def _position(value: object) -> int | None:
    """A 1-based position or count: an integer of at least one, else ``None``."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _post_hoc(
    timing: Mapping[str, Any], after_hook: bool | None, after_commit: bool | None
) -> bool | None:
    """Whether the first retrieval came after the work, or ``None`` if unknown.

    After hook feedback, after the first commit, or with at least 90% of the
    session's tool calls before it. Counting the calls before the retrieval,
    not its own position, keeps a short session whose only call is the
    retrieval from reading as late. It needs every position, so a join missing one is
    not measured: counting only the late ones among the rest would inflate
    the share. Keys are written by ``SessionDigest.retrieval_timing_payload``;
    the core library does not import the workers, so a contract test holds
    the two together.
    """
    ordinal = _position(timing.get("first_retrieval_ordinal"))
    calls = _position(timing.get("tool_call_count"))
    if (
        after_hook is None
        or after_commit is None
        or ordinal is None
        or calls is None
        or ordinal > calls
    ):
        return None
    return (
        after_hook
        or after_commit
        or (ordinal - 1) * _LAST_TENTH_DENOMINATOR >= calls * _LAST_TENTH_NUMERATOR
    )


def _pre_treatment_excluded(payload: Mapping[str, Any], funnel: _AnyFunnel) -> bool:
    """Whether the unit's first retrieval followed a stop hook's feedback or a commit.

    Either comparison being true decides it. A join that has no real boolean
    for one comparison and shows neither is undecidable: it is kept, counted
    as ``pre_treatment_unknown``, never read as passing. The full funnel also
    counts whether the session held any hook feedback at all, and what the
    post-hoc share needs, so an undecidable join stays eligible and visibly
    so. Both read what comes after the first retrieval (the session's whole
    tool-call count, feedback however late), so the operational funnel has no
    field for them and they are not read for it.
    """
    raw = payload.get("retrieval_timing")
    timing: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    after_hook = _flag(timing, "hook_feedback_before_first_retrieval")
    after_commit = _flag(timing, "commit_before_first_retrieval")
    full = funnel if isinstance(funnel, HoldoutFunnel) else None
    if full is not None:
        post_hoc = _post_hoc(timing, after_hook, after_commit)
        if post_hoc is not None:
            full.post_hoc_measured += 1
            full.post_hoc_after_work += post_hoc
    excluded = after_hook is True or after_commit is True
    if not excluded and (after_hook is None or after_commit is None):
        funnel.pre_treatment_unknown += 1
        return False
    if full is not None and (_count(timing.get("hook_feedback_messages")) or 0) > 0:
        full.pre_treatment_hook_feedback_seen += 1
    funnel.pre_treatment_excluded_after_commit += after_commit is True
    return excluded


def _swept(join: Event, sweeps: Mapping[str, datetime], at: datetime) -> bool:
    """A completed sweep for the join's source system ran at or after ``at``."""
    swept = sweeps.get(_join_source(join))
    return swept is not None and swept >= at


def _finished(join: Event, sweeps: Mapping[str, datetime], settle: timedelta) -> bool:
    """A completed sweep for the join's source system ran ``settle`` after it."""
    return _swept(join, sweeps, _as_utc(join.occurred_at) + settle)


def _pack_by_id(event_log: EventLog, pack_id: str) -> Event | None:
    """The pack's row, fetched by id."""
    found = event_log.get_events(
        event_type=EventType.PACK_ASSEMBLED, entity_id=pack_id, limit=1
    )
    return found[0] if found else None


def _find_pack(
    event_log: EventLog, packs: dict[str, Event], pack_id: str
) -> Event | None:
    """The pack's row from the scan, or by id when it predates the scan."""
    return packs[pack_id] if pack_id in packs else _pack_by_id(event_log, pack_id)


def _resolve_rate(
    rows: _Rows, rate: float | None, *, counts: bool = True, unit: str = "row"
) -> tuple[float | None, list[str]]:
    """The rate to analyse, refusing to guess between several.

    ``unit`` names what ``rows`` holds in the note for a rate no row was
    written at.
    """
    keyed = [e.payload or {} for e in rows.window if HOLDOUT_KEY in (e.payload or {})]
    present = Counter(
        value for value in (_rate_value(p) for p in keyed) if value is not None
    )
    if rate is not None:
        if any(abs(value - rate) <= _RATE_TOLERANCE for value in present):
            return rate, []
        return rate, [f"No {unit} in the window was written at rate {rate:g}."]
    if not present:
        return None, []
    if len(present) > 1:
        listing = ", ".join(
            f"{value:g} ({count} rows)" if counts else f"{value:g}"
            for value, count in sorted(present.items())
        )
        message = (
            f"Several holdout rates are present in the window: {listing}. "
            "Name the one to analyse with --rate."
        )
        raise HoldoutAnalysisError(message)
    return next(iter(present)), []


def _keyed_at(payload: Mapping[str, Any] | None, rate: float) -> bool:
    """Whether a pack row records a holdout and was written at ``rate``."""
    return HOLDOUT_KEY in (payload or {}) and _matches_rate(payload or {}, rate)


def _task_window_start(
    event_log: EventLog, rows: _Rows, rate: float | None, start: datetime
) -> datetime:
    """Where tasks at ``rate`` can begin: ``start``, or the first row at it.

    When the newest pack row before ``start`` was already at ``rate``, the
    build writing that rate was running as the window opened, so the whole
    window counts. Otherwise tasks begin with the window's first row at
    ``rate``. ``until`` is inclusive, hence the microsecond.
    """
    if rate is None:
        return start
    before = event_log.get_events(
        event_type=EventType.PACK_ASSEMBLED,
        until=start - timedelta(microseconds=1),
        order="desc",
        limit=1,
    )
    if before and _keyed_at(before[0].payload, rate):
        return start
    at_rate = [
        _as_utc(event.occurred_at)
        for event in rows.window
        if _keyed_at(event.payload, rate)
    ]
    return min(at_rate, default=start)


def _task_window_note(
    *, days: int, truncated: bool, task_start: datetime, task_days: float, rate: float
) -> str:
    """Why the task figures divide by fewer days than the window holds."""
    before = "the scanned part of the window" if truncated else "the window"
    return (
        "The task figures per 30 days and the task MDE horizons divide by the "
        f"{round(task_days, 2):g} days from {task_start.isoformat()} to the window "
        f"end, not by the {days}-day window: the window's first row at rate "
        f"{rate:g} was written then, and no pack row before {before} shows that "
        "rate running as it opened."
    )


# ---------------------------------------------------------------------------
# The analysis
# ---------------------------------------------------------------------------


def _validate(
    *,
    days: int,
    rate: float | None,
    outcome: str,
    permutations: int,
    bootstraps: int,
    power_sims: int,
    planned_mde: float,
    planned_n: int,
    settle_hours: float,
    seed: int,
    limit: int | None,
) -> None:
    """Refuse out-of-range options, naming each one as the CLI spells it."""
    problems: list[str] = []
    if outcome not in OUTCOMES:
        problems.append(f"--outcome {outcome!r} is not one of: {', '.join(OUTCOMES)}")
    counts = {
        "--days": days,
        "--permutations": permutations,
        "--bootstraps": bootstraps,
        "--power-sims": power_sims,
        "--planned-n": planned_n,
    }
    if limit is not None:
        counts["--limit"] = limit
    problems.extend(
        f"{name} must be at least 1, got {value}"
        for name, value in counts.items()
        if value < 1
    )
    if rate is not None and not 0.0 <= rate <= 1.0:
        problems.append(f"--rate must lie in [0, 1], got {rate:g}")
    if planned_mde <= 0:
        problems.append(f"--planned-mde must be positive, got {planned_mde:g}")
    if settle_hours < 0:
        problems.append(f"--settle-hours must not be negative, got {settle_hours:g}")
    if seed < 0:
        problems.append(f"--seed must not be negative, got {seed}")
    if problems:
        message = "; ".join(problems) + "."
        raise HoldoutAnalysisError(message)


def analyze_holdout(
    event_log: EventLog,
    *,
    days: int = 60,
    until: datetime | None = None,
    rate: float | None = None,
    outcome: str = DEFAULT_OUTCOME,
    itt: bool = False,
    by_commit: bool = False,
    permutations: int = 10_000,
    bootstraps: int = 4_000,
    power_sims: int = 600,
    planned_mde: float = DEFAULT_PLANNED_MDE,
    planned_n: int = DEFAULT_PLANNED_N,
    settle_hours: float = DEFAULT_SETTLE_HOURS,
    seed: int = DEFAULT_SEED,
    limit: int = DEFAULT_SCAN_LIMIT,
) -> HoldoutReport | HoldoutRefusal:
    """Run the pre-registered holdout analysis over ``days`` before ``until``.

    Args:
        event_log: Operational event log holding ``PACK_ASSEMBLED``,
            ``CAPTURE_SESSION_PACKS`` and ``CAPTURE_SWEEP_COMPLETED``.
        days: Window length; a task belongs to it by its first pack's time.
        until: Window end (default: now). Joins and sweeps after it are
            read, because a task's outcome is captured after it starts.
        rate: The ``holdout_rate`` to analyse. Default: the single rate
            present in the window.
        outcome: A key of :data:`OUTCOMES`.
        itt: Keep usage-limit cut-offs (the first sensitivity analysis).
        by_commit: Add the descriptive per-build table of the analysed
            tasks (:class:`HoldoutByCommit`), keyed on the commit; no other
            figure changes.
        permutations: Within-stratum permutations for the p-value.
        bootstraps: Stratified bootstrap replicates for the 95% CI.
        power_sims: Simulated experiments per power estimate.
        planned_mde: The planned minimum detectable effect, in outcome units.
        planned_n: The planned number of analysed tasks.
        settle_hours: Hours a completed sweep must follow a task's latest
            join before the task counts as finished.
        seed: Seed for every random draw.
        limit: Per-event-type scan limit.

    Returns:
        A :class:`HoldoutReport` of counts and statistics only, or, when
        ``until`` was given and the capture sweeps have not settled past it,
        a :class:`HoldoutRefusal` that holds no figure and no count.

    Raises:
        HoldoutAnalysisError: An option is out of range, or several rates
            are present and ``rate`` names none of them.
    """
    _validate(
        days=days,
        rate=rate,
        outcome=outcome,
        permutations=permutations,
        bootstraps=bootstraps,
        power_sims=power_sims,
        planned_mde=planned_mde,
        planned_n=planned_n,
        settle_hours=settle_hours,
        seed=seed,
        limit=limit,
    )
    funnel = HoldoutFunnel()
    ev = _gather(
        event_log,
        days=days,
        until=until,
        rate=rate,
        settle_hours=settle_hours,
        limit=limit,
        funnel=funnel,
    )
    if ev.settled_window.settled is False:
        return HoldoutRefusal(
            window_days=days,
            since=ev.since.isoformat(),
            until=ev.end.isoformat(),
            rate=rate,
            outcome=outcome,
            itt=itt,
            settle_hours=settle_hours,
            planned_mde=planned_mde,
            planned_n=planned_n,
            settled_window=ev.settled_window,
            notes=[_REFUSAL_NOTE],
        )
    sessions = _sessions(
        event_log,
        ev.joins,
        ev.packs,
        ev.sweeps,
        ev.settle,
        ev.evidence_start,
        ev.end,
        ev.effective_days,
        outcome,
    )

    return _report(
        units=ev.units,
        rows=ev.rows,
        funnel=funnel,
        scan=ev.scan,
        notes=ev.notes,
        sweeps=ev.sweeps,
        sessions=sessions,
        settled_window=ev.settled_window,
        options={
            "days": days,
            "since": ev.since,
            "end": ev.end,
            "effective_days": ev.effective_days,
            "task_since": ev.task_start,
            "task_days": ev.task_days,
            "rate": ev.rate,
            "outcome": outcome,
            "itt": itt,
            "by_commit": by_commit,
            "permutations": permutations,
            "bootstraps": bootstraps,
            "power_sims": power_sims,
            "planned_mde": planned_mde,
            "planned_n": planned_n,
            "settle_hours": settle_hours,
            "seed": seed,
        },
    )


_OPERATIONAL_NOTE = (
    "Operational view: no outcome mean, estimate, interval, outcome p-value, "
    "power, SD, guardrail or covariate fit was computed. This view reads the "
    "capture joins, the capture sweeps and, for each join, the one pack row it "
    "names first. It does not scan PACK_ASSEMBLED, so a later pack, the number "
    "of packs and the volume of pack rows are not read. Each task is read from "
    "its session's earliest join that names a pack (a later join can change "
    "the timing flags, the covariates and the first pack id), admitted on its "
    "first pack once a completed sweep ran settle_hours after it, and "
    "windowed by it, so "
    "eligible counts can differ from the full report's on the same night. One "
    "disclosed exception: whether a join carries an outcome block at all (a "
    "join without one is dropped before eligibility; its values are never "
    "read). A task whose first join is written after the sweep that would "
    "admit it counts from the night the join exists. A session with no "
    "join that names a pack, or whose first pack has no row, has no arm: it "
    "is windowed on its join time and counted pooled. --outcome and --itt "
    "change nothing here."
)
_OPERATIONAL_BY_COMMIT_NOTE = (
    "Counts only. Each eligible task is counted once, under the build stamped "
    "on the first pack of its join (the pack that sets its arm). A row is a "
    "commit, as in the outcome read: one commit stamped under several versions "
    "is one row, named with each version, and a stamp with no commit keeps its "
    f"version as its row. A pack with no usable stamp reads {NO_PROVENANCE_LABEL!r}."
)
_OPERATIONAL_SESSIONS_NOTE = (
    "Main transcripts are counted on their own first pack, from every build "
    "and rate, with no roll-up of sub-agent joins; a retrieval that assembled "
    "no pack is not counted. Their figures per 30 days divide by the whole "
    "{days:g}-day window, not by the task window."
)


def analyze_holdout_operational(
    event_log: EventLog,
    *,
    days: int = 60,
    until: datetime | None = None,
    rate: float | None = None,
    outcome: str = DEFAULT_OUTCOME,
    itt: bool = False,
    by_commit: bool = False,
    permutations: int = 10_000,
    bootstraps: int = 4_000,
    power_sims: int = 600,
    planned_mde: float = DEFAULT_PLANNED_MDE,
    planned_n: int = DEFAULT_PLANNED_N,
    settle_hours: float = DEFAULT_SETTLE_HOURS,
    seed: int = DEFAULT_SEED,
) -> HoldoutOperationalReport:
    """Say whether the holdout is running, without reading its outcomes.

    Reads the capture joins and sweeps from ``days`` before ``until`` to
    ``until`` and, for each join, the one pack row its first pack id names,
    fetched by id. It queries ``PACK_ASSEMBLED`` no other way, so a later
    pack, the number of packs and the volume of pack rows reach no figure.
    Each task is read from its session's earliest join, admitted on its first
    pack (a completed sweep ran ``settle_hours`` after it) and windowed by it,
    so ``eligible`` can differ from :func:`analyze_holdout`'s on the same
    night, which admits on the latest join. The rate, the unkeyed-row note,
    the task window and the arm-ratio check come from the first packs alone.
    The joins and sweeps are paged to completion, so no figure is a function
    of a scan cap and there is no ``limit``.

    One disclosed exception: whether a join carries an outcome block (a join
    without one is dropped before eligibility, never read).

    ``outcome``, ``itt``, ``permutations``, ``bootstraps``, ``power_sims``,
    ``planned_mde``, ``planned_n`` and ``seed`` change no figure. They are
    validated as :func:`analyze_holdout` validates them, so one command line
    has one exit status in both formats, and are otherwise ignored. Across the
    two modes the status can differ: ``--limit`` is a usage error here and
    accepted there, a later pack at another rate raises ("several holdout
    rates") in the full report only, and a page or more of joins stamped at one
    instant raises here only.

    Args:
        event_log: Operational event log, as for :func:`analyze_holdout`.
        days: Window length.
        until: Window end (default: now).
        rate: The ``holdout_rate`` to analyse (default: the single one that
            the tasks' first packs show).
        outcome: A key of :data:`OUTCOMES`; validated and ignored.
        itt: Validated and ignored.
        by_commit: Add the per-build counts of eligible tasks
            (:class:`HoldoutOperationalByCommit`).
        permutations: Validated and ignored.
        bootstraps: Validated and ignored.
        power_sims: Validated and ignored.
        planned_mde: Validated and ignored.
        planned_n: Validated and ignored.
        settle_hours: Hours a completed sweep must follow a task's first pack.
        seed: Validated and ignored.

    Returns:
        A :class:`HoldoutOperationalReport`.

    Raises:
        HoldoutAnalysisError: An option is out of range, several rates are
            present among the first packs and ``rate`` names none of them, or
            the log cannot be paged to completion.
    """
    del itt  # accepted for the shared command line; nothing here depends on it
    _validate(
        days=days,
        rate=rate,
        outcome=outcome,
        permutations=permutations,
        bootstraps=bootstraps,
        power_sims=power_sims,
        planned_mde=planned_mde,
        planned_n=planned_n,
        settle_hours=settle_hours,
        seed=seed,
        limit=None,
    )
    funnel = HoldoutOperationalFunnel()
    ev = _gather_operational(
        event_log,
        days=days,
        until=until,
        rate=rate,
        settle_hours=settle_hours,
        funnel=funnel,
    )
    mains = ev.mains
    first_pack_per_30d = _per_30d(mains.with_first_pack, days)
    session_eligible_per_30d = _per_30d(mains.eligible, days)
    sessions = HoldoutOperationalSessions(
        with_first_pack=mains.with_first_pack,
        with_first_pack_per_30d=first_pack_per_30d,
        eligible=mains.eligible,
        eligible_per_30d=session_eligible_per_30d,
        note=_OPERATIONAL_SESSIONS_NOTE.format(days=days),
        not_measurable=_reasons(
            {
                "with_first_pack_per_30d": (first_pack_per_30d, _EMPTY_WINDOW),
                "eligible_per_30d": (session_eligible_per_30d, _EMPTY_WINDOW),
            }
        ),
    )
    arrivals = ev.arrivals
    arm_ratio = _assigned_arm_ratio(ev.assigned, arrivals, ev.rate)
    eligible_per_30d = _per_30d(len(arrivals), ev.task_days)
    by_parent = Counter(arrival.parent for arrival in arrivals)
    top_share = _share(max(by_parent.values()), len(arrivals)) if arrivals else None
    descriptive = HoldoutOperationalDescriptive(
        eligible_tasks=len(arrivals),
        eligible_per_30d=eligible_per_30d,
        eligible_by_arm=_arm_counts(arrivals),
        arm_ratio=arm_ratio,
        top_parent_share=top_share,
        sessions=sessions,
        not_measurable=_reasons(
            {
                "eligible_per_30d": (eligible_per_30d, _EMPTY_WINDOW),
                "top_parent_share": (top_share, _NO_ELIGIBLE),
            }
        ),
    )
    coverage = [
        HoldoutCovariateCoverage(
            name=name,
            preregistered=preregistered,
            n_used=sum(_has_covariates(a, with_agent_type) for a in arrivals),
            n_missing_covariate=sum(
                not _has_covariates(a, with_agent_type) for a in arrivals
            ),
        )
        for name, preregistered, with_agent_type in _ADJUSTMENT_SPECS
    ]
    return HoldoutOperationalReport(
        window_days=days,
        since=ev.since.isoformat(),
        until=ev.end.isoformat(),
        task_window_since=ev.task_start.isoformat(),
        task_window_days=round(ev.task_days, 2),
        rate=ev.rate,
        settle_hours=settle_hours,
        funnel=funnel,
        exclusions=_population_exclusions(funnel),
        descriptive=descriptive,
        covariate_coverage=coverage,
        by_commit=_operational_by_commit(arrivals) if by_commit else None,
        notes=[*_operational_notes(ev, funnel, arm_ratio, days), _OPERATIONAL_NOTE],
    )


def _operational_by_commit(
    arrivals: Sequence[_Arrival],
) -> HoldoutOperationalByCommit:
    """The eligible tasks per commit and arm, in the order commits were first seen.

    Keyed and labelled as the outcome read keys and labels its table
    (:func:`_build_group`, :func:`_group_label`), so the two agree on what a
    row is. Rows first seen at the same instant are ordered by label.
    """
    by_build: dict[BuildKey, list[_Arrival]] = {}
    for unit in arrivals:
        by_build.setdefault(_build_group(unit.build), []).append(unit)
    named = [
        (_group_label(u.build for u in members), members)
        for members in by_build.values()
    ]
    ordered = sorted(
        named, key=lambda item: (min(u.first_pack_at for u in item[1]), item[0])
    )
    return HoldoutOperationalByCommit(
        rows=[
            HoldoutBuildCountRow(
                build=label,
                first_seen=min(u.first_pack_at for u in members).isoformat(),
                last_seen=max(u.first_pack_at for u in members).isoformat(),
                served=sum(not u.withheld for u in members),
                withheld=sum(u.withheld for u in members),
            )
            for label, members in ordered
        ],
        note=_OPERATIONAL_BY_COMMIT_NOTE,
    )


@dataclass
class _OperationalEvidence:
    """What the operational report reads: first packs, joins and sweeps only.

    ``first_packs`` are the rows the joins name first, inside the window; no
    other pack row is held, so none can reach a figure.
    """

    arrivals: list[_Arrival]
    assigned: list[_Assignment]
    mains: _MainTranscripts
    first_packs: list[Event]
    notes: list[str]
    sweeps: dict[str, datetime]
    since: datetime
    end: datetime
    rate: float | None
    task_start: datetime
    task_days: float


def _gather_operational(
    event_log: EventLog,
    *,
    days: int,
    until: datetime | None,
    rate: float | None,
    settle_hours: float,
    funnel: HoldoutOperationalFunnel,
) -> _OperationalEvidence:
    """Read the joins, the sweeps and each join's first pack, and count the tasks.

    Reads ``PACK_ASSEMBLED`` only for first packs, each by id: the only id
    ever named is the first pack id of a session's anchor join, the earliest
    that names a pack (the earliest of all when none does). A session with a
    pack-naming join older than the window began before it, so its first pack
    is outside the window whatever a later join says, and it is left out. So is
    a session whose anchor names no pack and which has any join older than the
    window: that join was read, or will be, by the window it falls in, and a
    join written again later must not make the session count in another.

    An anchor that names no pack waits for a sweep ``settle`` after the join,
    as the full report's admission does, so a join that names one and was
    written within ``settle`` of it replaces it before anything is counted.
    Counted at once, the pooled figures would move with how long that second
    join took.
    """
    end = _as_utc(until) if until is not None else datetime.now(tz=UTC)
    since = end - timedelta(days=days)
    joins = _earliest_joins(
        _read_window(event_log, EventType.CAPTURE_SESSION_PACKS, since, end)
    )
    sweeps = _latest_sweeps(
        _read_window(event_log, EventType.CAPTURE_SWEEP_COMPLETED, since, end)
    )
    settle = timedelta(hours=settle_hours)
    named: list[tuple[Event, Event | None]] = []
    for session, join in joins.items():
        before = _joins_before(event_log, session, since)
        first_id = _first_pack_id(join.payload or {})
        # An anchor that names no pack is read only from a session none of whose
        # joins precede the window: otherwise a join written again later would
        # become the anchor of a later window and count the session a second time.
        if _began_before(before) or (first_id is None and before):
            continue
        if first_id is None and not _finished(join, sweeps, settle):
            continue
        named.append((join, _first_pack_row(event_log, first_id) if first_id else None))
    first_packs = [
        first
        for _, first in named
        if first is not None and since <= _as_utc(first.occurred_at) < end
    ]
    rate, notes = _resolve_rate(
        _Rows(window=first_packs), rate, counts=False, unit="first pack"
    )
    arrivals: list[_Arrival] = []
    assigned: list[_Assignment] = []
    mains = _MainTranscripts()
    for join, first in named:
        arrival = _operational_arrival(
            join,
            first,
            sweeps=sweeps,
            settle=settle,
            rate=rate,
            start=since,
            end=end,
            funnel=funnel,
            assigned=assigned,
            mains=mains,
        )
        if arrival is not None:
            arrivals.append(arrival)
    task_start = min((draw.at for draw in assigned), default=since)
    return _OperationalEvidence(
        arrivals=arrivals,
        assigned=assigned,
        mains=mains,
        first_packs=first_packs,
        notes=notes,
        sweeps=sweeps,
        since=since,
        end=end,
        rate=rate,
        task_start=task_start,
        task_days=max((end - task_start).total_seconds(), 0.0) / _DAY_SECONDS,
    )


def _read_window(
    event_log: EventLog,
    event_type: EventType,
    since: datetime | None,
    until: datetime,
    *,
    entity_id: str | None = None,
) -> list[Event]:
    """Every ``event_type`` event from ``since`` to ``until``, oldest first.

    Events at one instant are ordered by event id, so the order does not
    depend on how the log returned them. ``entity_id`` narrows the read to one
    entity, and ``since=None`` leaves the window open at the start.

    Read a page at a time, newest first, each page ending where the last one
    began; ``until`` is inclusive, so the boundary rows come twice and are
    kept once. No cap applies, so no figure is a function of how many events
    the window holds. A page that holds nothing new is a timestamp shared by
    more events than a page, which a timestamp cursor cannot get past, and is
    an error rather than a silently short window.
    """
    seen: dict[str, Event] = {}
    cursor = until
    while True:
        page = event_log.get_events(
            event_type=event_type,
            entity_id=entity_id,
            since=since,
            until=cursor,
            limit=_PAGE_SIZE,
            order="desc",
        )
        fresh = [event for event in page if event.event_id not in seen]
        seen.update((event.event_id, event) for event in fresh)
        if len(page) < _PAGE_SIZE:
            break
        if not fresh:
            message = (
                f"A page or more ({_PAGE_SIZE}) of {event_type.value} events "
                "share one timestamp, so the log cannot be read to completion."
            )
            raise HoldoutAnalysisError(message)
        cursor = min(_as_utc(event.occurred_at) for event in page)
    return sorted(
        seen.values(), key=lambda event: (_as_utc(event.occurred_at), event.event_id)
    )


def _earliest_joins(events: Sequence[Event]) -> dict[str, Event]:
    """Each session's anchor join, by entity id, from events oldest first.

    The anchor is the earliest join that names a pack, else the session's
    earliest. Capture writes a join for any transcript with a turn or a tool
    call, so a sweep that lands before the first retrieval writes one that
    names no pack, and the join that names it follows; anchoring on the first
    would lose the task. A join is read past the anchor only while the anchor
    names no pack, and only to ask whether it names one.
    """
    anchors: dict[str, Event] = {}
    for event in events:
        if not event.entity_id:
            continue
        held = anchors.get(event.entity_id)
        if held is None or (
            _first_pack_id(held.payload or {}) is None
            and _first_pack_id(event.payload or {}) is not None
        ):
            anchors[event.entity_id] = event
    return anchors


def _joins_before(event_log: EventLog, session: str, since: datetime) -> list[Event]:
    """The session's joins written before the window opened, oldest first."""
    return _read_window(
        event_log,
        EventType.CAPTURE_SESSION_PACKS,
        None,
        since - timedelta(microseconds=1),
        entity_id=session,
    )


def _began_before(before: Sequence[Event]) -> bool:
    """Whether any of a session's joins before the window names a pack.

    One that does puts the session's first pack before the window, whatever a
    later join says. A pack-free earlier join does not: it names no first pack,
    and the caller handles it, because what it changes is which join anchors
    the session, not when the session began.
    """
    return any(_first_pack_id(join.payload or {}) is not None for join in before)


def _first_pack_row(event_log: EventLog, pack_id: str) -> Event | None:
    """The pack's row, by id. The one way the operational path reads a pack."""
    found = event_log.get_events(
        event_type=EventType.PACK_ASSEMBLED, entity_id=pack_id, limit=1
    )
    return found[0] if found else None


def _operational_arrival(  # noqa: PLR0911 - one return per funnel stage
    join: Event,
    first: Event | None,
    *,
    sweeps: Mapping[str, datetime],
    settle: timedelta,
    rate: float | None,
    start: datetime,
    end: datetime,
    funnel: HoldoutOperationalFunnel,
    assigned: list[_Assignment],
    mains: _MainTranscripts,
) -> _Arrival | None:
    """The join's eligible task, admitted and windowed on its first pack.

    ``join`` is the session's anchor (the earliest that names a pack, the
    earliest of all when none does) and ``first`` the row its first pack id
    names. The anchor is that pack alone: it is windowed by its time and
    admitted once a completed sweep ran ``settle`` after it, so nothing about
    the join (when it was written, whether it was written again) or any later
    pack moves the night a task counts, except that a join must exist to be
    read. A session with no join that names a pack, or whose first pack has
    no row, has no such anchor: it is windowed on its join time and counted
    pooled.
    Past the anchor the one post-treatment fact read is whether the join
    carries an outcome block; its values never are.
    """
    payload = join.payload or {}
    first_id = _first_pack_id(payload)
    if first is not None:
        first_at = _as_utc(first.occurred_at)
        if not start <= first_at < end or not _swept(join, sweeps, first_at + settle):
            return None
        first_payload = first.payload or {}
        if HOLDOUT_KEY in first_payload and _matches_rate(first_payload, rate):
            assigned.append(
                _Assignment(at=first_at, withheld=is_holdout(first_payload))
            )
    parent = payload.get("parent_session_id")
    if not isinstance(parent, str) or not parent:
        if first is not None:
            mains.with_first_pack += 1
            mains.eligible += _pack_size(first.payload or {}) > 0
        return None
    if not isinstance(payload.get("outcome"), Mapping):
        funnel.no_outcome += 1
        return None
    if first_id is None:
        _count_no_retrieval(payload, funnel)
        return None
    if first is None:
        funnel.first_pack_not_found += 1
        return None
    first_payload = first.payload or {}
    if HOLDOUT_KEY not in first_payload:
        funnel.first_pack_old_build += 1
        return None
    if not _matches_rate(first_payload, rate):
        funnel.other_rate += 1
        return None
    if _pack_size(first_payload) <= 0:
        funnel.empty_first_pack += 1
        return None
    if _pre_treatment_excluded(payload, funnel):
        funnel.pre_treatment_excluded += 1
        return None
    funnel.eligible += 1
    brief_chars, agent_type = _covariates(payload)
    return _Arrival(
        parent=parent,
        stratum=f"{parent}|{_iso_week(first_at)}",
        withheld=is_holdout(first_payload),
        build=_build_of(first),
        first_pack_at=first_at,
        brief_chars=brief_chars,
        agent_type=agent_type,
    )


def _operational_notes(
    ev: _OperationalEvidence,
    funnel: HoldoutOperationalFunnel,
    arm_ratio: Sequence[ArmRatioCheck],
    days: int,
) -> list[str]:
    """The operational report's notes, each from first packs, joins or sweeps."""
    notes = list(ev.notes)
    keyed = sum(HOLDOUT_KEY in (e.payload or {}) for e in ev.first_packs)
    if ev.first_packs and not keyed:
        notes.append(
            "No task's first pack in the window records a holdout: the build "
            "that wrote them predates #701, so nothing here is an experiment row."
        )
    elif len(ev.first_packs) > keyed:
        notes.append(
            "Some tasks' first packs record no holdout (builds before #701); "
            "they are not experiment rows, so the task figures leave them out."
        )
    if ev.rate == 0.0:
        notes.append(
            "At rate 0 an empty pack is returned without a pack id, so a task "
            "whose first retrieval was empty joins from its first non-empty "
            "pack: eligibility can over-count such tasks."
        )
    if funnel.first_pack_not_found:
        notes.append(
            f"{funnel.first_pack_not_found} tasks name a first pack with no "
            "PACK_ASSEMBLED row; every eligible task should join to its row."
        )
    if not ev.sweeps:
        notes.append(
            "No completed, non-dry-run capture sweep was found, so no task "
            "counts as finished."
        )
    notes.extend(_pre_treatment_notes(funnel))
    if ev.rate is not None and ev.task_start > ev.since:
        notes.append(
            f"The task figures per 30 days divide by the {round(ev.task_days, 2):g} "
            f"days from {ev.task_start.isoformat()} to the window end, not by "
            f"the {days}-day window: the earliest admitted first pack at rate "
            f"{ev.rate:g} was written then."
        )
    failing = [c.population for c in arm_ratio if c.p_value < ARM_RATIO_PAUSE_P]
    if failing:
        notes.append(
            "Arm ratio off the rate (binomial p < 0.001) for: "
            f"{', '.join(failing)}. The pre-registration says pause and fix."
        )
    return notes


@dataclass
class _Evidence:
    """What the full report reads: the scan, the rows and the eligible tasks."""

    units: list[_Unit]
    rows: _Rows
    scan: ScanCoverage
    notes: list[str]
    sweeps: dict[str, datetime]
    joins: dict[str, Event]
    packs: dict[str, Event]
    settle: timedelta
    since: datetime
    end: datetime
    evidence_start: datetime
    effective_days: float
    rate: float | None
    task_start: datetime
    task_days: float
    settled_window: HoldoutSettledWindow


def _gather(
    event_log: EventLog,
    *,
    days: int,
    until: datetime | None,
    rate: float | None,
    settle_hours: float,
    limit: int,
    funnel: HoldoutFunnel,
) -> _Evidence:
    """Scan the log and count every join into ``funnel``, building the full units."""
    end = _as_utc(until) if until is not None else datetime.now(tz=UTC)
    since = end - timedelta(days=days)
    pack_scan = scan_events(
        event_log, event_type=EventType.PACK_ASSEMBLED, since=since, limit=limit
    )
    join_scan = scan_events(
        event_log, event_type=EventType.CAPTURE_SESSION_PACKS, since=since, limit=limit
    )
    sweep_scan = scan_events(
        event_log,
        event_type=EventType.CAPTURE_SWEEP_COMPLETED,
        since=since,
        limit=limit,
    )
    scan = merge_coverage(pack_scan.coverage, join_scan.coverage, sweep_scan.coverage)
    evidence_start = since
    if scan.truncated and scan.covered_since:
        evidence_start = max(since, _as_utc(datetime.fromisoformat(scan.covered_since)))
    effective_days = max((end - evidence_start).total_seconds(), 0.0) / _DAY_SECONDS

    packs: dict[str, Event] = {}
    rows = _Rows()
    for event in pack_scan.events:
        if event.entity_id:
            packs.setdefault(event.entity_id, event)
        if evidence_start <= _as_utc(event.occurred_at) < end:
            rows.window.append(event)
    rate, notes = _resolve_rate(rows, rate, counts=until is None)
    task_start = _task_window_start(event_log, rows, rate, evidence_start)
    task_days = max((end - task_start).total_seconds(), 0.0) / _DAY_SECONDS
    if task_start > evidence_start and rate is not None:
        notes.append(
            _task_window_note(
                days=days,
                truncated=evidence_start > since,
                task_start=task_start,
                task_days=task_days,
                rate=rate,
            )
        )

    funnel.joins_scanned = len(join_scan.events)
    latest_joins = _latest_joins(join_scan.events)
    sweeps = _latest_sweeps(sweep_scan.events)
    settle = timedelta(hours=settle_hours)
    scope = _SettleScope()
    units: list[_Unit] = []
    for join in latest_joins.values():
        funnel.sessions += 1
        unit = _unit(
            event_log,
            join,
            packs,
            sweeps,
            settle,
            rate,
            evidence_start,
            end,
            funnel,
            scope,
        )
        if unit is not None:
            units.append(unit)
    settled_window = _settled_window(
        sweep_scan.events,
        scope,
        end=end,
        settle=settle,
        checked=until is not None,
        truncated=scan.truncated,
    )
    return _Evidence(
        units=units,
        rows=rows,
        scan=scan,
        notes=notes,
        sweeps=sweeps,
        joins=latest_joins,
        packs=packs,
        settle=settle,
        since=since,
        end=end,
        evidence_start=evidence_start,
        effective_days=effective_days,
        rate=rate,
        task_start=task_start,
        task_days=task_days,
        settled_window=settled_window,
    )


def _latest_joins(events: Sequence[Event]) -> dict[str, Event]:
    """Each session's latest join, by entity id."""
    latest: dict[str, Event] = {}
    for event in events:
        if event.entity_id:
            latest[event.entity_id] = event
    return latest


def _first_pack_id(payload: Mapping[str, Any]) -> str | None:
    """The first pack id a join parsed. Reads index 0 and nothing after it."""
    ids = payload.get("pack_ids")
    if not isinstance(ids, list):
        return None
    try:
        first = ids[0]
    except IndexError:
        return None
    return first if isinstance(first, str) and first else None


def _arrival(  # noqa: PLR0911 - one return per funnel stage
    event_log: EventLog,
    join: Event,
    packs: dict[str, Event],
    sweeps: Mapping[str, datetime],
    settle: timedelta,
    rate: float | None,
    start: datetime,
    end: datetime,
    funnel: HoldoutFunnel,
    scope: _SettleScope | None = None,
) -> _Arrival | None:
    """The join's eligible task for the full report, else ``None`` and a count.

    This is the preregistered admission and the full report's alone: a join is
    windowed on its first pack but admitted once a sweep ran ``settle`` after
    the join itself (:func:`_finished`), and the join read is the latest one
    for the session. When a join was written, and whether it was written
    again, are values a session's length can move, so this anchor is not the
    one the operational report uses (:func:`_operational_arrival`), and the
    two ``eligible`` counts can differ on the same night. A join without an
    outcome block is dropped here, as there.
    """
    payload = join.payload or {}
    parent = payload.get("parent_session_id")
    if not isinstance(parent, str) or not parent:
        funnel.main_sessions += 1
        return None
    if not isinstance(payload.get("outcome"), Mapping):
        funnel.no_outcome += 1
        return None
    pack_ids = _pack_ids(payload)
    if not pack_ids:
        _count_no_retrieval(payload, funnel)
        return None
    first = _find_pack(event_log, packs, pack_ids[0])
    if first is None:
        funnel.first_pack_not_found += 1
        return None
    first_at = _as_utc(first.occurred_at)
    if not start <= first_at < end:
        funnel.outside_window += 1
        return None
    first_payload = first.payload or {}
    if HOLDOUT_KEY not in first_payload:
        funnel.first_pack_old_build += 1
        return None
    if not _matches_rate(first_payload, rate):
        funnel.other_rate += 1
        return None
    if _pack_size(first_payload) <= 0:
        funnel.empty_first_pack += 1
        return None
    finished = _finished(join, sweeps, settle)
    if scope is not None:
        scope.joins.append(join)
        if not finished:
            scope.unfinished.append(join)
    if not finished:
        funnel.unfinished += 1
        return None
    if _pre_treatment_excluded(payload, funnel):
        funnel.pre_treatment_excluded += 1
        return None
    funnel.eligible += 1
    brief_chars, agent_type = _covariates(payload)
    return _Arrival(
        parent=parent,
        stratum=f"{parent}|{_iso_week(first_at)}",
        withheld=is_holdout(first_payload),
        build=_build_of(first),
        first_pack_at=first_at,
        brief_chars=brief_chars,
        agent_type=agent_type,
    )


def _unit(
    event_log: EventLog,
    join: Event,
    packs: dict[str, Event],
    sweeps: Mapping[str, datetime],
    settle: timedelta,
    rate: float | None,
    start: datetime,
    end: datetime,
    funnel: HoldoutFunnel,
    scope: _SettleScope | None = None,
) -> _Unit | None:
    """The join's eligible unit, or ``None`` after counting why it is not one.

    The task as :func:`_arrival` fixes it, plus what the full report reads
    after the first pack: its outcome, its later packs and its cut-off.
    """
    arrival = _arrival(
        event_log, join, packs, sweeps, settle, rate, start, end, funnel, scope
    )
    payload = join.payload or {}
    outcome = payload.get("outcome")
    if arrival is None or not isinstance(outcome, Mapping):
        return None
    pack_ids = _pack_ids(payload)
    if (_count(payload.get("pack_ids_unparsed")) or 0) > 0:
        funnel.eligible_with_unparsed_pack_ids += 1
    arms = {
        is_holdout(packs[p].payload)
        for p in pack_ids
        if p in packs and HOLDOUT_KEY in (packs[p].payload or {})
    }
    return _Unit(
        parent=arrival.parent,
        stratum=arrival.stratum,
        withheld=arrival.withheld,
        build=arrival.build,
        first_pack_at=arrival.first_pack_at,
        brief_chars=arrival.brief_chars,
        agent_type=arrival.agent_type,
        packs=len(pack_ids),
        both_arms=len(arms) == _PAIR,
        cut_off=outcome.get("ended_on_error") is True,
        outcome=outcome,
        spans_builds=any(
            _build_of(packs[p]) != arrival.build for p in pack_ids[1:] if p in packs
        ),
    )


def _build_of(pack: Event) -> BuildKey:
    """The ``(version, commit)`` build that stamped a pack row.

    Reads the stamp as ``analyze health`` does when it groups serving builds,
    so the two name one build alike. A row with no stamp, or a stamp with no
    commit or version (an image built without ``make docker-build``), keeps
    its ``None`` parts; it served a pack, so it is a group, not a drop.
    """
    version, commit, _ = stamp_fields(pack)
    return version, commit


def _covariates(payload: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """The join's brief length and agent-type handle; ``None`` for an unusable one.

    A join written before capture recorded the block has neither. A bool, a
    negative or non-finite number, or a digest that is not a non-empty string
    is unusable, and is never read as zero.
    """
    raw = payload.get(_COVARIATES_KEY)
    block: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    digest = block.get(_AGENT_TYPE_KEY)
    return (
        _count(block.get(_BRIEF_CHARS_KEY)),
        digest if isinstance(digest, str) and digest else None,
    )


def _share(part: int, whole: int) -> float | None:
    return part / whole if whole else None


def _per_30d(count: int, window_days: float) -> float | None:
    return count * 30 / window_days if window_days > 0 else None


def _arm_counts(units: Sequence[_Arrival]) -> ArmCounts:
    withheld = sum(unit.withheld for unit in units)
    return ArmCounts(served=len(units) - withheld, withheld=withheld)


def _parent_spread(
    values: npt.NDArray[np.float64], parents: Sequence[str]
) -> tuple[float | None, float | None, float | None]:
    """SD within parent, SD overall and the between-parent share of variance.

    The share is bias-adjusted as in the prestudy: epsilon-squared, one
    minus the within-parent variance (on ``n - groups`` degrees of freedom)
    over the total variance (on ``n - 1``), floored at 0.
    """
    n = values.size
    if n < _PAIR:
        return None, None, None
    codes = _codes(np.asarray(parents))
    groups = int(np.max(codes)) + 1
    means = np.bincount(codes, weights=values) / np.bincount(codes)
    ss_within = float(((values - means[codes]) ** 2).sum())
    ss_total = float(((values - values.mean()) ** 2).sum())
    sd_within = math.sqrt(ss_within / (n - groups)) if n > groups else None
    sd_total = math.sqrt(ss_total / (n - 1))
    share = (
        max(0.0, 1 - sd_within**2 / sd_total**2)
        if sd_within is not None and sd_total > 0
        else None
    )
    return sd_within, sd_total, share


def _log_scale(outcome: str) -> bool:
    """Whether the outcome is a log1p count, whose MDE reads as a ratio."""
    return outcome.startswith("log1p_")


def _horizons(
    per_30d: float | None,
    sd: float | None,
    mean: float | None,
    *,
    log_scale: bool,
    sd_reason: str,
    share: float = _PLANNED_SHARE,
) -> list[HoldoutHorizon]:
    """The analytic MDE after each of :data:`HORIZON_DAYS` days of evidence."""
    horizons: list[HoldoutHorizon] = []
    for days in HORIZON_DAYS:
        n = None if per_30d is None else per_30d * days / 30
        mde = None if sd is None or n is None else analytic_mde(sd, n, share)
        reason = None
        if sd is None:
            reason = sd_reason
        elif n is None:
            reason = _EMPTY_WINDOW
        elif mde is None:
            reason = f"N {n:.3g} is below {MIN_FORMULA_N}, the formula's minimum"
        horizons.append(
            HoldoutHorizon(
                days=days,
                n=n,
                mde=mde,
                ratio=math.exp(mde) if mde is not None and log_scale else None,
                share_of_mean=(
                    mde / mean if mde is not None and not log_scale and mean else None
                ),
                not_measurable=reason,
            )
        )
    return horizons


def _n_for_ten_percent(
    sd: float | None,
    mean: float | None,
    *,
    log_scale: bool,
    sd_reason: str,
    share: float = _PLANNED_SHARE,
) -> tuple[int | None, str]:
    """N for a 10% effect: x0.9 on a log1p outcome, else 10% of ``mean``."""
    if sd is None:
        return None, sd_reason
    if log_scale:
        return n_for_mde(sd, -math.log(1 - _TEN_PERCENT), share), ""
    if mean is None:
        return None, "no analysed task in the served arm"
    if mean <= 0:
        return None, "the served mean is 0, so 10% of it is zero"
    return n_for_mde(sd, _TEN_PERCENT * mean, share), ""


def _reasons(figures: Mapping[str, tuple[object, str]]) -> dict[str, str]:
    """Each ``None`` figure's reason, keyed by the figure's name."""
    return {name: why for name, (value, why) in figures.items() if value is None}


def _rolled_outcome(
    payloads: Sequence[Mapping[str, Any]],
    read: Callable[[Mapping[str, Any]], float | None],
) -> float | None:
    """The joins' outcomes summed field by field, then read.

    ``None`` when a join carries no outcome. A field that any join lacks,
    or holds as something other than a count, is ``None`` in the sum.
    """
    found = [payload.get("outcome") for payload in payloads]
    outcomes = [outcome for outcome in found if isinstance(outcome, Mapping)]
    if len(outcomes) < len(found):
        return None
    rolled: dict[str, float | None] = {}
    for key in {key for outcome in outcomes for key in outcome}:
        counts = [_count(outcome.get(key)) for outcome in outcomes]
        known = [count for count in counts if count is not None]
        rolled[key] = math.fsum(known) if len(known) == len(counts) else None
    return read(rolled)


def _non_empty_pack(
    event_log: EventLog, packs: dict[str, Event], payload: Mapping[str, Any]
) -> bool:
    """Whether a pack the join parsed held items, or would have if withheld."""
    for pack_id in _pack_ids(payload):
        pack = _find_pack(event_log, packs, pack_id)
        if pack is not None and _pack_size(pack.payload or {}) > 0:
            return True
    return False


@dataclass
class _SessionTally:
    """The main sessions' counts, and the payloads of each eligible one."""

    rolled_up: int = 0
    not_finished: int = 0
    without_main_join: int = 0
    reaching: int = 0
    eligible: list[Sequence[Mapping[str, Any]]] = field(default_factory=list)


def _tally_sessions(
    event_log: EventLog,
    joins: Mapping[str, Event],
    packs: dict[str, Event],
    sweeps: Mapping[str, datetime],
    settle: timedelta,
    start: datetime,
    end: datetime,
) -> _SessionTally:
    """Roll joins up to main sessions and count them; reads no outcome."""
    tally = _SessionTally()
    groups: dict[str, list[Event]] = {}
    for session_id, join in joins.items():
        parent = (join.payload or {}).get("parent_session_id")
        key = parent if isinstance(parent, str) and parent else session_id
        groups.setdefault(key, []).append(join)
    for key, members in groups.items():
        if not start <= max(_as_utc(m.occurred_at) for m in members) < end:
            continue
        if key not in {m.entity_id for m in members}:
            tally.without_main_join += 1
            continue
        if not all(_finished(m, sweeps, settle) for m in members):
            tally.not_finished += 1
            continue
        tally.rolled_up += 1
        payloads = [m.payload or {} for m in members]
        if any(
            _pack_ids(p) or (_count(p.get("retrieval_results")) or 0) > 0
            for p in payloads
        ):
            tally.reaching += 1
        if not any(_non_empty_pack(event_log, packs, p) for p in payloads):
            continue
        tally.eligible.append(payloads)
    return tally


def _sessions(
    event_log: EventLog,
    joins: Mapping[str, Event],
    packs: dict[str, Event],
    sweeps: Mapping[str, datetime],
    settle: timedelta,
    start: datetime,
    end: datetime,
    window_days: float,
    outcome: str,
) -> HoldoutSessions:
    """Main sessions with their sub-agent tasks rolled up (:class:`HoldoutSessions`)."""
    tally = _tally_sessions(event_log, joins, packs, sweeps, settle, start, end)
    rolled_up, not_finished = tally.rolled_up, tally.not_finished
    without_main_join, reaching = tally.without_main_join, tally.reaching
    eligible = len(tally.eligible)
    values = [
        value
        for payloads in tally.eligible
        if (value := _rolled_outcome(payloads, OUTCOMES[outcome])) is not None
    ]
    sd = float(np.std(values, ddof=1)) if len(values) >= _PAIR else None
    sd_reason = (
        "needs 2 main sessions with a non-empty pack whose joins all carry the "
        f"outcome, found {len(values)}"
    )
    reaching_per_30d = _per_30d(reaching, window_days)
    eligible_per_30d = _per_30d(eligible, window_days)
    analysed_per_30d = _per_30d(len(values), window_days)
    return HoldoutSessions(
        rolled_up=rolled_up,
        not_finished=not_finished,
        without_main_join=without_main_join,
        reaching_retrieval=reaching,
        reaching_retrieval_per_30d=reaching_per_30d,
        eligible=eligible,
        eligible_per_30d=eligible_per_30d,
        analysed=len(values),
        analysed_per_30d=analysed_per_30d,
        outcome_sd=sd,
        mde_by_horizon=_horizons(
            analysed_per_30d,
            sd,
            float(np.mean(values)) if values else None,
            log_scale=_log_scale(outcome),
            sd_reason=sd_reason,
        ),
        note=(
            "Main sessions count packs from every build and rate, so their "
            "figures per 30 days and MDE horizons divide by the whole "
            f"{round(window_days, 2):g}-day window, not by the task window."
        ),
        not_measurable=_reasons(
            {
                "reaching_retrieval_per_30d": (reaching_per_30d, _EMPTY_WINDOW),
                "eligible_per_30d": (eligible_per_30d, _EMPTY_WINDOW),
                "analysed_per_30d": (analysed_per_30d, _EMPTY_WINDOW),
                "outcome_sd": (sd, sd_reason),
            }
        ),
    )


def _post_hoc_share(funnel: HoldoutFunnel) -> tuple[float | None, str]:
    """The post-hoc share and a note saying what it counts and what it lacks.

    Taken over the tasks that reached the pre-treatment rule, kept and
    excluded, in both arms: after the exclusion the hook and commit halves
    would be zero by construction. A task's arm does not move where its first
    retrieval sat. ``None`` and a reason when no join carried every position.
    """
    reached = funnel.eligible + funnel.pre_treatment_excluded
    measured = funnel.post_hoc_measured
    if not reached:
        return None, "no task reached the pre-treatment rule"
    if not measured:
        return None, (
            f"none of the {reached} tasks that reached the pre-treatment rule "
            "has a join recording the first retrieval's position, the tool-call "
            "count, hook feedback and the first commit's position (joins "
            "written before capture recorded the last lack it)"
        )
    lacking = reached - measured
    return funnel.post_hoc_after_work / measured, (
        f"{funnel.post_hoc_after_work} of {measured} tasks that reached the "
        "pre-treatment rule, in both arms, made their first retrieval after "
        "hook feedback, after the first commit or in the last 10% of the "
        f"session's tool calls; {lacking} lacked a position the rule needs "
        "and are not counted. Taken before the pre-treatment exclusion, so it "
        "includes the tasks that exclusion drops."
    )


def _descriptive(
    *,
    units: Sequence[_Unit],
    analysed: Sequence[_Unit],
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    arm_ratio: list[ArmRatioCheck],
    sessions: HoldoutSessions,
    funnel: HoldoutFunnel,
    options: Mapping[str, Any],
) -> HoldoutDescriptive:
    """The [R] re-measure over the eligible and the analysed tasks."""
    window_days: float = options["task_days"]
    parents = [unit.parent for unit in analysed]
    sd_within, sd_total, between = _parent_spread(y, parents)
    spread_reason = (
        "needs more analysed tasks than parent sessions, found "
        f"{len(analysed)} across {len(set(parents))}"
    )
    cut_offs = [unit for unit in units if unit.cut_off]
    eligible_by_arm = _arm_counts(units)
    cut_offs_by_arm = _arm_counts(cut_offs)
    shares = ArmShares(
        served=_share(cut_offs_by_arm.served, eligible_by_arm.served),
        withheld=_share(cut_offs_by_arm.withheld, eligible_by_arm.withheld),
    )
    prs = [(unit, _count(unit.outcome.get("prs_created"))) for unit in analysed]
    prs_known = [value for _, value in prs if value is not None]
    prs_served = [v for unit, v in prs if v is not None and not unit.withheld]
    pr_base_rate = _share(sum(v >= 1 for v in prs_served), len(prs_served))
    prs_mean = sum(prs_known) / len(prs_known) if prs_known else None
    top = _top_parent(units)
    top_share = _share(top[1], len(units)) if top is not None else None
    packs_per_task = sum(unit.packs for unit in units) / len(units) if units else None
    cut_off_share = _share(len(cut_offs), len(units))
    eligible_per_30d = _per_30d(len(units), window_days)
    analysed_per_30d = _per_30d(len(analysed), window_days)
    log_scale = _log_scale(options["outcome"])
    served_mean = float(y[served].mean()) if served.any() else None
    share = share_for_rate(options["rate"])
    n_10, n_10_reason = _n_for_ten_percent(
        sd_within,
        served_mean,
        log_scale=log_scale,
        sd_reason=spread_reason,
        share=share,
    )
    post_hoc_share, post_hoc_note = _post_hoc_share(funnel)
    figures: dict[str, tuple[object, str]] = {
        "eligible_per_30d": (eligible_per_30d, _EMPTY_WINDOW),
        "analysed_per_30d": (analysed_per_30d, _EMPTY_WINDOW),
        "outcome_sd_within_parent": (sd_within, spread_reason),
        "outcome_sd_total": (sd_total, f"needs 2 analysed tasks, found {y.size}"),
        "between_parent_share": (
            between,
            spread_reason
            if sd_within is None
            else "every analysed outcome is equal, so there is no variance to share",
        ),
        "top_parent_share": (top_share, _NO_ELIGIBLE),
        "packs_per_task": (packs_per_task, _NO_ELIGIBLE),
        "post_hoc_share": (post_hoc_share, post_hoc_note),
        "cut_off_share": (cut_off_share, _NO_ELIGIBLE),
        "cut_off_share_by_arm.served": (
            shares.served,
            "no eligible task in the served arm",
        ),
        "cut_off_share_by_arm.withheld": (
            shares.withheld,
            "no eligible task in the withheld arm",
        ),
        "pr_base_rate_served": (
            pr_base_rate,
            "no analysed served-arm task records prs_created",
        ),
        "prs_created_mean": (prs_mean, "no analysed task records prs_created"),
        "n_for_10pct_effect": (n_10, n_10_reason),
    }
    return HoldoutDescriptive(
        eligible_tasks=len(units),
        eligible_per_30d=eligible_per_30d,
        analysed_tasks=len(analysed),
        analysed_per_30d=analysed_per_30d,
        outcome_sd_within_parent=sd_within,
        outcome_sd_total=sd_total,
        between_parent_share=between,
        parents=len(set(parents)),
        packs_per_task=packs_per_task,
        tasks_with_several_packs=sum(unit.packs > 1 for unit in units),
        post_hoc_share=post_hoc_share,
        post_hoc_note=post_hoc_note,
        cut_off_share=cut_off_share,
        cut_off_share_by_arm=shares,
        pr_base_rate_served=pr_base_rate,
        prs_created_mean=prs_mean,
        eligible_by_arm=eligible_by_arm,
        cut_offs_by_arm=cut_offs_by_arm,
        analysed_by_arm=_arm_counts(analysed),
        tasks_with_both_arms=sum(unit.both_arms for unit in units),
        arm_ratio=arm_ratio,
        top_parent_share=top_share,
        mde_by_horizon=_horizons(
            analysed_per_30d,
            sd_within,
            served_mean,
            log_scale=log_scale,
            sd_reason=spread_reason,
            share=share,
        ),
        mde_withheld_share=share,
        n_for_10pct_effect=n_10,
        sessions=sessions,
        not_measurable=_reasons(figures),
    )


def _top_parent(units: Sequence[_Arrival]) -> tuple[str, int] | None:
    """The parent with the most eligible tasks, and its count; ``None`` for none.

    ``descriptive.top_parent_share`` is this count's share, and the
    parent-concentration block splits on this parent. A tie goes to the parent
    met first in ``units``, which follow the join scan.
    """
    if not units:
        return None
    ((parent, count),) = Counter(unit.parent for unit in units).most_common(1)
    return parent, count


_NO_PARENT_BOTH_ARMS = "no parent with analysed tasks in both arms"
_NON_FINITE = "non-finite outcome"
_PARENT_CONCENTRATION_NOTE = (
    "Descriptive and non-decisive; the pre-registration declared it before any "
    "outcome was read. It describes how far one parent session carries the "
    "result and cannot overturn or rescue the primary. top_parent and "
    "other_parents are the primary's stratum-weighted served-minus-withheld "
    "difference on the analysed tasks of the parent with the most eligible "
    "tasks (the parent top_parent_share measures) and of every other parent. "
    "equal_parent_weight averages each parent's served mean minus withheld mean "
    "with every parent weighted equally, over the parents with analysed tasks "
    "in both arms; a parent with one arm is left out and counted. No p-value, "
    "no interval, no verdict; a figure that cannot be computed is null with a "
    "reason."
)


def _parent_subset(
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
    keep: npt.NDArray[np.bool_],
) -> HoldoutParentSubset:
    """The primary statistic on the analysed tasks ``keep`` selects."""
    arms = served[keep]
    status, _, _, _ = _primary_status(arms, strata[keep])
    withheld = int((~arms).sum())
    counts = ArmCounts(served=int(arms.size) - withheld, withheld=withheld)
    if status != "ok":
        return HoldoutParentSubset(n=counts, difference=None, reason=status)
    difference = weighted_difference(y[keep], arms, strata[keep])
    if difference is not None and not math.isfinite(difference):
        return HoldoutParentSubset(n=counts, difference=None, reason=_NON_FINITE)
    return HoldoutParentSubset(n=counts, difference=difference, reason=None)


def _equal_parent_weight(
    analysed: Sequence[_Unit],
    y: npt.NDArray[np.float64],
) -> HoldoutParentMean:
    """Each parent's served mean minus withheld mean, averaged unweighted."""
    by_parent: dict[str, tuple[list[float], list[float]]] = {}
    for unit, value in zip(analysed, y.tolist(), strict=True):
        arms = by_parent.setdefault(unit.parent, ([], []))
        arms[1 if unit.withheld else 0].append(value)
    both = [arms for arms in by_parent.values() if arms[0] and arms[1]]
    served_n = sum(len(arms[0]) for arms in both)
    withheld_n = sum(len(arms[1]) for arms in both)
    mean: float | None = None
    reason = None
    if not analysed:
        reason = NO_TASKS
    elif not both:
        reason = _NO_PARENT_BOTH_ARMS
    else:
        # numpy, as the primary: an overflowing or non-finite outcome gives
        # inf or nan here where ``math.fsum`` would raise, and the report
        # must not fail on an input the primary itself survives.
        with np.errstate(all="ignore"):
            mean = float(
                np.mean([np.mean(arms[0]) - np.mean(arms[1]) for arms in both])
            )
        if not math.isfinite(mean):
            mean, reason = None, _NON_FINITE
    return HoldoutParentMean(
        n=ArmCounts(served=served_n, withheld=withheld_n),
        parents_both_arms=len(both),
        parents_one_arm=len(by_parent) - len(both),
        mean_difference=mean,
        reason=reason,
    )


def _parent_concentration(
    units: Sequence[_Unit],
    analysed: Sequence[_Unit],
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
) -> HoldoutParentConcentration:
    """The declared parent-concentration sensitivity over the primary's tasks.

    ``units`` are the eligible tasks, which name the top parent as
    ``descriptive.top_parent_share`` does; ``analysed``, ``y``, ``served`` and
    ``strata`` are the primary's own columns, in the same order. Draws nothing
    at random, so no other figure moves.
    """
    top = _top_parent(units)
    if top is None:
        empty = HoldoutParentSubset(n=ArmCounts(), difference=None, reason=_NO_ELIGIBLE)
        top_parent, other_parents = empty, empty
    else:
        in_top = np.array([unit.parent == top[0] for unit in analysed], dtype=bool)
        top_parent = _parent_subset(y, served, strata, in_top)
        other_parents = _parent_subset(y, served, strata, ~in_top)
    return HoldoutParentConcentration(
        top_parent=top_parent,
        other_parents=other_parents,
        equal_parent_weight=_equal_parent_weight(analysed, y),
        note=_PARENT_CONCENTRATION_NOTE,
    )


def _build_arm(values: Sequence[float]) -> HoldoutBuildArm:
    return HoldoutBuildArm(
        n=len(values),
        outcome_mean=math.fsum(values) / len(values) if values else None,
    )


def _build_row(
    build: str,
    members: Sequence[tuple[_Unit, float]],
) -> HoldoutBuildRow:
    served = _build_arm([v for u, v in members if not u.withheld])
    withheld = _build_arm([v for u, v in members if u.withheld])
    difference = (
        None
        if served.outcome_mean is None or withheld.outcome_mean is None
        else served.outcome_mean - withheld.outcome_mean
    )
    return HoldoutBuildRow(
        build=build,
        first_seen=min(u.first_pack_at for u, _ in members).isoformat(),
        last_seen=max(u.first_pack_at for u, _ in members).isoformat(),
        served=served,
        withheld=withheld,
        difference=difference,
    )


def _build_group(build: BuildKey) -> BuildKey:
    """The row a build belongs to: its commit, or its version when it has none.

    The pre-registration compares commits, so one commit stamped under two
    version strings is one row. A stamp with no commit cannot be matched to
    another by anything but its version, so it keeps the version as its key.
    """
    version, commit = build
    return (None, commit) if commit is not None else (version, None)


def _group_label(stamps: Iterable[BuildKey]) -> str:
    """A row's name: the commit, with every version stamped under it."""
    builds = set(stamps)
    commit = next(iter(builds))[1]
    versions = sorted({version for version, _ in builds}, key=lambda v: (v is None, v))
    if len(versions) == 1:
        return build_label(versions[0], commit)
    return f"{', '.join(v or 'unknown version' for v in versions)} @ {commit}"


def _by_commit(
    tasks: Sequence[_Unit],
    y: npt.NDArray[np.float64],
) -> HoldoutByCommit:
    """The tasks per build and arm, in the order builds were first seen.

    ``tasks`` are the analysed tasks and ``y`` their outcome column, in the
    same order, so each mean reads the column the primary estimate reads. A
    build is its commit (:func:`_build_group`), so a row names every version
    stamped under it. A build with fewer than :data:`BY_COMMIT_POOL_THRESHOLD`
    withheld tasks joins one ``other`` row, last, whose figures are computed
    over the pooled tasks.
    """
    by_build: dict[BuildKey, list[tuple[_Unit, float]]] = {}
    for unit, value in zip(tasks, y.tolist(), strict=True):
        by_build.setdefault(_build_group(unit.build), []).append((unit, value))
    ordered = sorted(
        by_build.items(), key=lambda item: min(u.first_pack_at for u, _ in item[1])
    )
    standing = [
        (build, members)
        for build, members in ordered
        if sum(u.withheld for u, _ in members) >= BY_COMMIT_POOL_THRESHOLD
    ]
    pooled = [
        (build, members)
        for build, members in ordered
        if sum(u.withheld for u, _ in members) < BY_COMMIT_POOL_THRESHOLD
    ]
    rows = [
        _build_row(_group_label(u.build for u, _ in members), members)
        for _, members in standing
    ]
    if pooled:
        rows.append(
            _build_row(
                OTHER_BUILD, [member for _, members in pooled for member in members]
            )
        )
    return HoldoutByCommit(
        rows=rows,
        units_spanning_builds=sum(unit.spans_builds for unit in tasks),
        note=_BY_COMMIT_NOTE,
        pool_threshold=BY_COMMIT_POOL_THRESHOLD,
        pooled_builds=len(pooled),
    )


# ---------------------------------------------------------------------------
# Guardrails
# ---------------------------------------------------------------------------

#: Guardrails left out when they are the primary outcome.
_UNLESS_PRIMARY = frozenset({"prs_created", "any_commit"})
_ANALYSED_TASKS = "analysed tasks"
_ELIGIBLE_TASKS = "eligible tasks, cut-offs included"
_GUARDRAIL_NOTE = (
    "Reported, never decisive: no p-value and no verdict. Each value is the "
    "arm's mean over the n tasks that carry its field. The cut-off rate "
    "counts every eligible task, cut-offs included, and reads a task without "
    "the field as not cut off, as the exclusion does; every other guardrail "
    "uses the primary's analysed tasks. The re-call rate counts a task whose "
    "join parsed a second pack id: a later retrieval that errored or printed "
    "no pack id the capture could parse does not count."
)


@dataclass(frozen=True)
class _Guardrail:
    name: str
    label: str
    reads: str
    read: Callable[[_Unit], float | None]
    #: Averaged over every eligible task, cut-offs included, rather than
    #: over the primary's analysed tasks.
    eligible: bool = False


def _from_outcome(name: str) -> Callable[[_Unit], float | None]:
    read = OUTCOMES[name]
    return lambda unit: read(unit.outcome)


#: The pre-registration's guardrails.
_GUARDRAILS = (
    _Guardrail(
        "prs_created",
        "PRs created per task",
        "outcome.prs_created",
        _from_outcome("prs_created"),
    ),
    _Guardrail(
        "any_commit",
        "share of tasks with a commit",
        "outcome.commits",
        _from_outcome("any_commit"),
    ),
    _Guardrail(
        "log1p_commits",
        "mean log1p commits",
        "outcome.commits",
        _from_outcome("log1p_commits"),
    ),
    _Guardrail(
        "cut_off_rate",
        "cut-off rate",
        "outcome.ended_on_error",
        lambda unit: float(unit.cut_off),
        eligible=True,
    ),
    _Guardrail(
        "tool_errors",
        "tool errors per task, covariate grade",
        "outcome.tool_errors",
        lambda unit: _count(unit.outcome.get("tool_errors")),
    ),
    _Guardrail(
        "recall_rate",
        "re-call rate after the first retrieval, a manipulation check",
        "pack_ids",
        lambda unit: float(unit.packs > 1),
    ),
)


def _guardrail_arm(
    spec: _Guardrail, pool: Sequence[_Unit], *, withheld: bool, task_set: str
) -> HoldoutGuardrailArm:
    """``spec`` over the tasks of ``pool`` in one arm; ``task_set`` names them."""
    arm = [unit for unit in pool if unit.withheld == withheld]
    values = [value for value in map(spec.read, arm) if value is not None]
    reason = None
    if not arm:
        side = "withheld" if withheld else "served"
        reason = f"no {task_set} task in the {side} arm"
    elif not values:
        reason = f"{spec.reads} missing"
    return HoldoutGuardrailArm(
        n=len(values),
        value=math.fsum(values) / len(values) if values else None,
        missing=len(arm) - len(values),
        not_measurable=reason,
    )


def _guardrails(
    units: Sequence[_Unit],
    analysed: Sequence[_Unit],
    outcome: str,
) -> HoldoutGuardrails:
    """Each guardrail per arm over its task set (:class:`HoldoutGuardrails`)."""
    withheld = sum(unit.withheld for unit in units)
    if not units:
        status = NO_TASKS
    elif not withheld:
        status = NO_WITHHELD_ARM
    elif withheld == len(units):
        status = NO_SERVED_ARM
    else:
        status = "ok"
    notes = [_GUARDRAIL_NOTE]
    if outcome in _UNLESS_PRIMARY:
        notes.append(f"{outcome} is the primary outcome, so it is not repeated here.")
    if not withheld:
        notes.append(
            "No eligible task is in the withheld arm, so each guardrail shows "
            "the served arm only."
        )
    measures: list[HoldoutGuardrail] = []
    for spec in _GUARDRAILS:
        if spec.name == outcome and spec.name in _UNLESS_PRIMARY:
            continue
        pool = units if spec.eligible else analysed
        task_set = _ELIGIBLE_TASKS if spec.eligible else _ANALYSED_TASKS
        kind = "eligible" if spec.eligible else "analysed"
        measures.append(
            HoldoutGuardrail(
                name=spec.name,
                label=spec.label,
                reads=spec.reads,
                task_set=task_set,
                served=_guardrail_arm(spec, pool, withheld=False, task_set=kind),
                withheld=(
                    _guardrail_arm(spec, pool, withheld=True, task_set=kind)
                    if withheld
                    else None
                ),
            )
        )
    return HoldoutGuardrails(status=status, note=" ".join(notes), measures=measures)


def _assigned_arm_ratio(
    assigned: Sequence[_Assignment],
    eligible: Sequence[_Arrival],
    rate: float | None,
) -> list[ArmRatioCheck]:
    """The operational arm-ratio checks, on first packs and never on pack rows.

    ``assigned`` is the first pack of each join at the rate: one draw per task
    that retrieved, so the sample-ratio check keeps its meaning with no pack
    count behind it. ``tasks`` is the eligible set, and one row per ISO week of
    the first pack follows.
    """
    if rate is None:
        return []
    checks = [_assignment_check("assigned", assigned, rate)]
    tasks_withheld = sum(unit.withheld for unit in eligible)
    checks.append(
        ArmRatioCheck(
            population="tasks",
            n=len(eligible),
            withheld=tasks_withheld,
            expected_share=rate,
            p_value=binomial_two_sided(tasks_withheld, len(eligible), rate),
        )
    )
    weeks: dict[str, list[_Assignment]] = {}
    for draw in assigned:
        weeks.setdefault(_iso_week(draw.at), []).append(draw)
    checks.extend(
        _assignment_check(f"assigned {week}", draws, rate)
        for week, draws in sorted(weeks.items())
    )
    return checks


def _assignment_check(
    population: str, draws: Sequence[_Assignment], rate: float
) -> ArmRatioCheck:
    withheld = sum(draw.withheld for draw in draws)
    return ArmRatioCheck(
        population=population,
        n=len(draws),
        withheld=withheld,
        expected_share=rate,
        p_value=binomial_two_sided(withheld, len(draws), rate),
    )


def _arm_ratio(
    rows: _Rows, eligible: Sequence[_Arrival], rate: float | None
) -> list[ArmRatioCheck]:
    if rate is None:
        return []
    at_rate = [
        e
        for e in rows.window
        if HOLDOUT_KEY in (e.payload or {}) and _matches_rate(e.payload or {}, rate)
    ]
    checks = [_ratio_check("rows", at_rate, rate)]
    tasks_withheld = sum(unit.withheld for unit in eligible)
    checks.append(
        ArmRatioCheck(
            population="tasks",
            n=len(eligible),
            withheld=tasks_withheld,
            expected_share=rate,
            p_value=binomial_two_sided(tasks_withheld, len(eligible), rate),
        )
    )
    weeks: dict[str, list[Event]] = {}
    for event in at_rate:
        weeks.setdefault(_iso_week(_as_utc(event.occurred_at)), []).append(event)
    checks.extend(
        _ratio_check(f"rows {week}", events, rate)
        for week, events in sorted(weeks.items())
    )
    return checks


def _ratio_check(
    population: str, events: Sequence[Event], rate: float
) -> ArmRatioCheck:
    withheld = sum(is_holdout(e.payload) for e in events)
    return ArmRatioCheck(
        population=population,
        n=len(events),
        withheld=withheld,
        expected_share=rate,
        p_value=binomial_two_sided(withheld, len(events), rate),
    )


def _report(
    *,
    units: list[_Unit],
    rows: _Rows,
    funnel: HoldoutFunnel,
    scan: ScanCoverage,
    notes: list[str],
    sweeps: Mapping[str, datetime],
    sessions: HoldoutSessions,
    settled_window: HoldoutSettledWindow,
    options: dict[str, Any],
) -> HoldoutReport:
    rate: float | None = options["rate"]
    itt: bool = options["itt"]
    read = OUTCOMES[options["outcome"]]
    cut_offs = [unit for unit in units if unit.cut_off]
    kept = units if itt else [unit for unit in units if not unit.cut_off]
    funnel.cut_offs_excluded = 0 if itt else len(cut_offs)
    measured = [(unit, read(unit.outcome)) for unit in kept]
    analysed = [unit for unit, value in measured if value is not None]
    funnel.outcome_missing = len(kept) - len(analysed)
    funnel.analysed = len(analysed)
    y = np.array([value for _, value in measured if value is not None], dtype=float)
    served = np.array([not unit.withheld for unit in analysed], dtype=bool)
    strata = np.array([unit.stratum for unit in analysed], dtype=str)

    effective_days: float = options["effective_days"]
    arm_ratio = _arm_ratio(rows, units, rate)
    descriptive = _descriptive(
        units=units,
        analysed=analysed,
        y=y,
        served=served,
        arm_ratio=arm_ratio,
        sessions=sessions,
        funnel=funnel,
        options=options,
    )

    # Children 0-2 are the primary's and the power simulation's, in the order
    # they have always had. 3-6 are the two adjustments' (a permutation and a
    # bootstrap stream each) and 7-10 the unadjusted runs on their subsets;
    # a child's stream does not depend on how many are spawned, so appending
    # to the end moves no existing figure.
    rngs = [
        np.random.default_rng(s)
        for s in np.random.SeedSequence(options["seed"]).spawn(11)
    ]
    inference = _inference(y, served, strata, rngs[0], rngs[1], options)
    covariate_adjusted = _covariate_adjusted(
        analysed, y, served, strata, rngs[3:], options
    )
    power = _power(
        y,
        served,
        strata,
        rngs[2],
        inference.difference,
        descriptive.outcome_sd_within_parent,
        rate,
        options,
    )
    guardrails = _guardrails(units, analysed, options["outcome"])
    by_commit = _by_commit(analysed, y) if options["by_commit"] else None
    notes = notes + _notes(
        rows,
        funnel,
        rate,
        sweeps,
        arm_ratio,
        power,
        scan,
        options["settle_hours"],
        sessions,
        covariate_adjusted.note,
    )
    return HoldoutReport(
        window_days=options["days"],
        effective_window_days=round(effective_days, 2),
        since=options["since"].isoformat(),
        until=options["end"].isoformat(),
        task_window_since=options["task_since"].isoformat(),
        task_window_days=round(options["task_days"], 2),
        rate=rate,
        outcome=options["outcome"],
        itt=itt,
        seed=options["seed"],
        settle_hours=options["settle_hours"],
        rows=rows.report(rate),
        funnel=funnel,
        exclusions=_exclusions(funnel, itt),
        descriptive=descriptive,
        inference=inference,
        settled_window=settled_window,
        covariate_adjusted=covariate_adjusted,
        power=power,
        guardrails=guardrails,
        by_commit=by_commit,
        scan=scan,
        notes=notes,
        parent_concentration=_parent_concentration(units, analysed, y, served, strata),
    )


def _population_exclusions(funnel: _AnyFunnel) -> list[HoldoutExclusion]:
    """The two exclusions fixed before treatment: the population and pre-treatment."""
    return [
        HoldoutExclusion(
            name="non_ephemeral",
            timing="population",
            applied=True,
            excluded=None,
            note=_NON_EPHEMERAL_NOTE,
        ),
        _pre_treatment_exclusion(funnel),
    ]


def _exclusions(funnel: HoldoutFunnel, itt: bool) -> list[HoldoutExclusion]:
    """The three pre-registered exclusions, in the order the report lists them."""
    return [
        *_population_exclusions(funnel),
        HoldoutExclusion(
            name="cut_offs",
            timing="post-treatment",
            applied=not itt,
            excluded=funnel.cut_offs_excluded,
            note=(
                "Usage-limit cut-offs, read as outcome.ended_on_error; "
                + ("kept (ITT sensitivity analysis)." if itt else "excluded.")
            ),
        ),
    ]


def _pre_treatment_decided(funnel: _AnyFunnel) -> int:
    """Units whose join let the pre-treatment rule decide: kept or excluded."""
    return (
        funnel.eligible - funnel.pre_treatment_unknown + funnel.pre_treatment_excluded
    )


def _pre_treatment_exclusion(funnel: _AnyFunnel) -> HoldoutExclusion:
    """The pre-treatment exclusion's state: not, partially or fully applied.

    Applied once any unit could be decided. Units whose join lacks the timing
    stay in and are counted as ``unknown``, so a population of legacy joins
    reads "not applied" and a mixed one "partially applied".
    """
    unknown = funnel.pre_treatment_unknown
    decided = _pre_treatment_decided(funnel)
    if not decided:
        return HoldoutExclusion(
            name="pre_treatment",
            timing="pre-treatment",
            applied=False,
            excluded=None,
            unknown=unknown,
            note=_PRE_TREATMENT_NOT_APPLIED,
        )
    excluded = funnel.pre_treatment_excluded
    cause = (
        f"{excluded} tasks whose first retrieval followed a stop hook's "
        f"feedback or the first commit were excluded "
        f"({funnel.pre_treatment_excluded_after_commit} after a commit)"
    )
    if unknown:
        note = (
            f"Partially applied: {cause}; {unknown} eligible tasks have joins "
            "without the retrieval timing for both comparisons, so the rule "
            "could not decide them and they stay in. Read the analysis both "
            "ways."
        )
    else:
        note = f"Applied: {cause}."
    return HoldoutExclusion(
        name="pre_treatment",
        timing="pre-treatment",
        applied=True,
        excluded=excluded,
        unknown=unknown,
        note=note,
    )


def _pre_treatment_notes(funnel: _AnyFunnel) -> list[str]:
    """What a reader of the pre-treatment exclusion needs to know it may be inert."""
    notes: list[str] = []
    if funnel.pre_treatment_unknown:
        notes.append(
            f"{funnel.pre_treatment_unknown} eligible tasks have joins that "
            "record no usable retrieval timing (written before capture kept it, "
            "or its first commit's position): the pre-treatment exclusion could "
            "not decide them, so they stay in."
        )
    if (
        isinstance(funnel, HoldoutFunnel)
        and _pre_treatment_decided(funnel)
        and not funnel.pre_treatment_hook_feedback_seen
    ):
        notes.append(
            "No decided task's session held a stop-hook feedback message. If "
            "these sessions ran under a stop hook, the capture's "
            "HOOK_FEEDBACK_PATTERN matches nothing in them, so the "
            "pre-treatment exclusion removed nothing for that reason."
        )
    return notes


def _primary_status(
    served: npt.NDArray[np.bool_], strata: npt.NDArray[np.str_]
) -> tuple[str, int, int, int]:
    """Whether the primary can run on these tasks, and their strata counts.

    Returns the status (``"ok"`` or why not), the strata holding both arms,
    the strata holding one, and the tasks in one-arm strata. The primary and
    the parent-concentration figures both read it, so a subset is refused
    for exactly the reasons the whole set would be.
    """
    both = one = in_one = 0
    if served.size:
        codes = _codes(strata)
        n = np.bincount(codes)
        n1 = np.bincount(codes, weights=served.astype(float))
        two_arm = (n1 > 0) & (n1 < n)
        both, one = int(two_arm.sum()), int((~two_arm).sum())
        in_one = int(n[~two_arm].sum())
    status = "ok"
    if not served.size:
        status = NO_TASKS
    elif served.all():
        status = NO_WITHHELD_ARM
    elif not served.any():
        status = NO_SERVED_ARM
    elif not both:
        status = NO_BOTH_ARM_STRATUM
    return status, both, one, in_one


def _inference(
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
    permutation_rng: np.random.Generator,
    bootstrap_rng: np.random.Generator,
    options: Mapping[str, Any],
) -> HoldoutInference:
    status, both, one, in_one = _primary_status(served, strata)
    difference = p_value = top_weight_share = None
    interval = None
    if status == "ok":
        weights = _stratum_weights(served, _codes(strata))
        top_weight_share = float(np.max(weights) / weights.sum())
        difference = weighted_difference(y, served, strata)
        p_value = permutation_p_value(
            y, served, strata, permutation_rng, options["permutations"]
        )
        interval = bootstrap_ci(y, served, strata, bootstrap_rng, options["bootstraps"])
    if status != "ok" or p_value is None:
        verdict = status
    elif p_value < ALPHA:
        verdict = DETECTED_VERDICT
    else:
        verdict = NO_EFFECT_VERDICT
    return HoldoutInference(
        status=status,
        verdict=verdict,
        mean_served=float(y[served].mean()) if served.any() else None,
        mean_withheld=float(y[~served].mean()) if (~served).any() else None,
        difference=difference,
        ci_low=None if interval is None else interval[0],
        ci_high=None if interval is None else interval[1],
        p_value=p_value,
        alpha=ALPHA,
        permutations=options["permutations"],
        bootstraps=options["bootstraps"],
        strata=both + one,
        strata_both_arms=both,
        strata_one_arm=one,
        tasks_in_one_arm_strata=in_one,
        top_stratum_weight_share=top_weight_share,
    )


def _agent_type_columns(types: Sequence[str]) -> tuple[npt.NDArray[np.float64], int]:
    """Indicator columns for *types*, rare levels pooled, one level left out.

    A type with fewer than :data:`_MIN_LEVEL_TASKS` tasks joins one pooled
    level with the other rare ones. The reference level, the most common
    (the first in order on a tie), has no column: the stratum indicators
    already span the constant, so the choice moves no residual. Returns the
    columns and the number of levels after pooling.
    """
    counts = Counter(types)
    # A real type sorts before the pooled level, whatever the handle says.
    levels = [(0, t) if counts[t] >= _MIN_LEVEL_TASKS else (1, "") for t in types]
    sizes = Counter(levels)
    reference = max(sorted(sizes), key=lambda level: sizes[level])
    kept = [level for level in sorted(sizes) if level != reference]
    columns = np.array(
        [[level == other for other in kept] for level in levels], dtype=float
    ).reshape(len(levels), len(kept))
    return columns, len(sizes)


def _secondary(
    inference: HoldoutInference, *, residual: bool
) -> HoldoutSecondaryInference:
    """*inference* as a secondary result: its figures, a verdict of its own.

    ``residual`` says the means are of residuals, so they go under the
    residual keys and the outcome-mean keys stay ``None``.
    """
    means = (inference.mean_served, inference.mean_withheld)
    return HoldoutSecondaryInference(
        status=inference.status,
        verdict=SECONDARY_VERDICT,
        mean_served=None if residual else means[0],
        mean_withheld=None if residual else means[1],
        mean_residual_served=means[0] if residual else None,
        mean_residual_withheld=means[1] if residual else None,
        difference=inference.difference,
        ci_low=inference.ci_low,
        ci_high=inference.ci_high,
        p_value=inference.p_value,
        permutations=inference.permutations,
        bootstraps=inference.bootstraps,
        strata=inference.strata,
        strata_both_arms=inference.strata_both_arms,
    )


def _arm_balance_r2(
    design: npt.NDArray[np.float64],
    stratum_columns: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
) -> float:
    """Share of the arm's within-stratum variance that *design* explains.

    The arm indicator is regressed on the stratum indicators alone and then on
    the whole design; the figure is the drop in residual sum of squares over
    the first. 1.0 means the covariates reproduce the arm inside every
    stratum, so the adjusted difference has nothing to be estimated from. An
    arm that does not vary inside any stratum reads 1.0 for the same reason;
    the comparison is against a tolerance because lstsq leaves rounding
    residue of order 1e-31 where the exact answer is zero.
    """
    arm = served.astype(float)

    def residual_ss(columns: npt.NDArray[np.float64]) -> float:
        beta = np.linalg.lstsq(columns, arm, rcond=None)[0]
        return float(np.sum((arm - columns @ beta) ** 2))

    within = residual_ss(stratum_columns)
    if within <= _ARM_SS_TOLERANCE:
        return 1.0
    return min(1.0, max(0.0, 1.0 - residual_ss(design) / within))


def _has_covariates(unit: _Arrival, with_agent_type: bool) -> bool:
    """Whether the unit carries every covariate the adjustment needs."""
    return unit.brief_chars is not None and (
        not with_agent_type or unit.agent_type is not None
    )


def _adjustment(
    name: str,
    *,
    preregistered: bool,
    with_agent_type: bool,
    analysed: Sequence[_Unit],
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
    rngs: Sequence[np.random.Generator],
    options: Mapping[str, Any],
) -> HoldoutAdjustment:
    """The primary analysis on residuals from a treatment-blind covariate fit.

    The subset is the analysed tasks that carry every covariate the
    adjustment needs; the rest are counted in ``n_missing_covariate``. The
    outcome is regressed, both arms pooled, on the stratum indicators and the
    covariates (``log1p`` of the brief length, plus the agent type's
    indicators when asked) by least squares. The arm is never a column, so
    the residuals do not depend on the assignment and the within-stratum
    permutation test of them is exact under the sharp null. The bootstrap
    holds the fitted coefficients fixed instead of refitting, so its interval
    ignores their uncertainty: this is a secondary analysis, and its verdict
    is :data:`SECONDARY_VERDICT`, never the primary's. A missing covariate is
    dropped and counted, never imputed.

    *rngs* are four generators: the adjusted test's permutation and
    bootstrap, then those of the unadjusted run on the same tasks that
    ``unadjusted_same_subset`` holds. The fit is refused when it has fewer
    than :data:`_MIN_RESIDUAL_DF` residual degrees of freedom, when no stratum
    holds both arms, or when the covariates explain more than
    :data:`_MAX_ARM_R2` of the arm's within-stratum variance.
    """
    keep = np.array(
        [_has_covariates(unit, with_agent_type) for unit in analysed], dtype=bool
    )
    used = int(keep.sum())
    missing = len(analysed) - used

    def not_measurable(
        reason: str,
        levels: int | None = None,
        df: int | None = None,
        r2: float | None = None,
        unadjusted: HoldoutSecondaryInference | None = None,
    ) -> HoldoutAdjustment:
        return HoldoutAdjustment(
            name=name,
            preregistered=preregistered,
            status=_NOT_MEASURABLE,
            reason=reason,
            n_used=used,
            n_missing_covariate=missing,
            agent_type_levels=levels,
            df_residual=df,
            arm_balance_r2=r2,
            inference=None,
            unadjusted_same_subset=unadjusted,
        )

    if not analysed:
        return not_measurable("no analysed task")
    if not used:
        return not_measurable(_NO_COVARIATES)
    kept = [unit for unit, ok in zip(analysed, keep, strict=True) if ok]
    y_used, served_used, strata_used = y[keep], served[keep], strata[keep]
    codes = _codes(strata_used)
    stratum_columns = np.eye(int(np.max(codes)) + 1)[codes]
    columns = [stratum_columns]
    columns.append(
        np.array([math.log1p(unit.brief_chars or 0.0) for unit in kept])[:, None]
    )
    levels: int | None = None
    if with_agent_type:
        indicators, levels = _agent_type_columns(
            [unit.agent_type or "" for unit in kept]
        )
        columns.append(indicators)
    design = np.hstack(columns)
    beta, _, rank, _ = np.linalg.lstsq(design, y_used, rcond=None)
    df_residual = used - int(rank)
    if df_residual < _MIN_RESIDUAL_DF:
        return not_measurable(
            f"{df_residual} residual degrees of freedom after the fit, "
            f"fewer than {_MIN_RESIDUAL_DF}",
            levels,
            df_residual,
        )
    in_stratum = np.bincount(codes)
    served_in_stratum = np.bincount(codes, weights=served_used.astype(float))
    if not ((served_in_stratum > 0) & (served_in_stratum < in_stratum)).any():
        return not_measurable(NO_BOTH_ARM_STRATUM, levels, df_residual)
    unadjusted = _secondary(
        _inference(y_used, served_used, strata_used, rngs[2], rngs[3], options),
        residual=False,
    )
    r2 = _arm_balance_r2(design, stratum_columns, served_used)
    if r2 > _MAX_ARM_R2:
        return not_measurable(
            f"the covariates explain {r2:.2f} of the arm's within-stratum "
            f"variance, over the {_MAX_ARM_R2:.1f} limit, so the adjusted "
            "difference is not identified",
            levels,
            df_residual,
            r2,
            unadjusted,
        )
    inference = _inference(
        y_used - design @ beta, served_used, strata_used, rngs[0], rngs[1], options
    )
    return HoldoutAdjustment(
        name=name,
        preregistered=preregistered,
        status="ok",
        reason=None,
        n_used=used,
        n_missing_covariate=missing,
        agent_type_levels=levels,
        df_residual=df_residual,
        arm_balance_r2=r2,
        inference=_secondary(inference, residual=True),
        unadjusted_same_subset=unadjusted,
    )


def _covariate_note(adjustments: Sequence[HoldoutAdjustment], analysed: int) -> str:
    """What the secondary analysis computed, and how many tasks it had to drop."""
    parts = []
    for adjustment in adjustments:
        label = "brief-length" + (
            "" if adjustment.name == _BRIEF_LENGTH else " and agent type"
        )
        label += " (pre-registered)"
        if adjustment.inference is None:
            parts.append(f"{label}: not measurable, {adjustment.reason}")
        else:
            parts.append(
                f"{label}: {adjustment.n_used} of {analysed} analysed tasks used, "
                f"{adjustment.n_missing_covariate} lacked a covariate"
            )
    return (
        "Covariate-adjusted permutation (secondary analysis, not decisive): the "
        "outcome is residualised on the stratum indicators and the covariate, "
        "arm left out of the fit, then tested within strata as the primary is; "
        "the bootstrap interval holds the fitted coefficients fixed and ignores "
        "their uncertainty. Each adjustment covers only the analysed tasks that "
        "carry its covariates, so its gap to the primary mixes the adjustment "
        "with the subset; unadjusted_same_subset is the primary's test on "
        "those same tasks. " + "; ".join(parts) + "."
    )


def _covariate_adjusted(
    analysed: Sequence[_Unit],
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
    rngs: Sequence[np.random.Generator],
    options: Mapping[str, Any],
) -> HoldoutCovariateAdjusted:
    """The two adjustments, brief length first.

    *rngs* are eight generators: the first four are the adjusted tests'
    (a permutation and a bootstrap each), the last four the unadjusted runs'.
    """
    adjustments = [
        _adjustment(
            name,
            preregistered=preregistered,
            with_agent_type=with_agent_type,
            analysed=analysed,
            y=y,
            served=served,
            strata=strata,
            rngs=[
                *rngs[2 * index : 2 * index + 2],
                *rngs[4 + 2 * index : 6 + 2 * index],
            ],
            options=options,
        )
        for index, (name, preregistered, with_agent_type) in enumerate(
            _ADJUSTMENT_SPECS
        )
    ]
    measured = any(a.inference is not None for a in adjustments)
    return HoldoutCovariateAdjusted(
        status="ok" if measured else _NOT_MEASURABLE,
        note=_covariate_note(adjustments, len(analysed)),
        adjustments=adjustments,
    )


def _power(
    y: npt.NDArray[np.float64],
    served: npt.NDArray[np.bool_],
    strata: npt.NDArray[np.str_],
    rng: np.random.Generator,
    estimate: float | None,
    sd: float | None,
    rate: float | None,
    options: Mapping[str, Any],
) -> HoldoutPower:
    planned_mde: float = options["planned_mde"]
    share = share_for_rate(rate)
    result = HoldoutPower(
        status="ok",
        planned_mde=planned_mde,
        planned_n=options["planned_n"],
        target_power=TARGET_POWER,
        withheld_share=share,
        realised_n=int(y.size),
        realised_sd=sd,
        power_at_planned_mde=None,
        mde_at_target_power=None,
        sims=options["power_sims"],
        sim_permutations=POWER_PERMUTATIONS,
    )
    if y.size < _PAIR or np.max(np.bincount(_codes(strata))) < _PAIR:
        result.status = "no stratum with two or more tasks"
        return result
    pool = y - estimate * served if estimate is not None else y
    scale = _MDE_MULTIPLIER * (sd or float(np.std(pool))) * 2 / math.sqrt(y.size)
    top = max(3 * scale, 2 * planned_mde)
    grid = [float(v) for v in np.linspace(0.0, top, _POWER_GRID_POINTS)]
    power = simulate_power(
        pool,
        strata,
        rng,
        [planned_mde, *grid],
        sims=options["power_sims"],
        withheld_share=share,
    )
    result.power_at_planned_mde = power[0]
    reached = [
        delta
        for delta, value in zip(grid, power[1:], strict=True)
        if value >= TARGET_POWER
    ]
    result.mde_at_target_power = reached[0] if reached else None
    return result


def _notes(
    rows: _Rows,
    funnel: HoldoutFunnel,
    rate: float | None,
    sweeps: Mapping[str, datetime],
    arm_ratio: Sequence[ArmRatioCheck],
    power: HoldoutPower,
    scan: ScanCoverage,
    settle_hours: float,
    sessions: HoldoutSessions,
    covariate_note: str,
) -> list[str]:
    notes: list[str] = []
    keyed = sum(HOLDOUT_KEY in (e.payload or {}) for e in rows.window)
    if rows.window and not keyed:
        notes.append(
            "No PACK_ASSEMBLED row in the window records a holdout: the build "
            "that wrote them predates #701, so nothing here is an experiment row. "
            "The main-session figures count them all the same."
        )
    elif len(rows.window) > keyed:
        notes.append(
            f"{len(rows.window) - keyed} PACK_ASSEMBLED rows record no holdout "
            "(builds before #701); they are not experiment rows, so the task "
            "figures leave them out, but the main-session figures count them."
        )
    if rate == 0.0:
        notes.append(
            "At rate 0 an empty pack is returned without a pack id, so a task "
            "whose first retrieval was empty joins from its first non-empty "
            "pack: eligibility can over-count such tasks."
        )
    if funnel.first_pack_not_found:
        notes.append(
            f"{funnel.first_pack_not_found} tasks name a first pack with no "
            "PACK_ASSEMBLED row; every eligible task should join to its row."
        )
    if not sweeps:
        notes.append(
            "No completed, non-dry-run capture sweep was found, so no task "
            "counts as finished."
        )
    elif funnel.unfinished:
        notes.append(
            f"{funnel.unfinished} tasks are not finished yet: no completed, "
            "non-dry-run capture sweep for their source system ran at least "
            f"{settle_hours:g} h after their latest join (completed sweeps found "
            f"for: {', '.join(sorted(sweeps))}). They are left out."
        )
    notes.extend(_pre_treatment_notes(funnel))
    if funnel.eligible_with_unparsed_pack_ids:
        notes.append(
            f"{funnel.eligible_with_unparsed_pack_ids} eligible tasks reported a "
            "pack id the capture could not parse, so the first parsed pack, "
            "which sets the arm, may not be the task's first call."
        )
    if sessions.not_finished or sessions.without_main_join:
        notes.append(
            "Main sessions left out of the session figures: "
            f"{sessions.not_finished} not finished yet, "
            f"{sessions.without_main_join} with no join for the main transcript."
        )
    failing = [
        check.population for check in arm_ratio if check.p_value < ARM_RATIO_PAUSE_P
    ]
    if failing:
        notes.append(
            "Arm ratio off the rate (binomial p < 0.001) for: "
            f"{', '.join(failing)}. The pre-registration says pause and fix."
        )
    if power.status == "ok" and power.mde_at_target_power is None:
        notes.append("Simulated power stays below the target across the shifts tried.")
    if scan.truncated and scan.note:
        notes.append(scan.note)
    notes.append(covariate_note)
    return notes


__all__ = [
    "ALPHA",
    "ARM_RATIO_PAUSE_P",
    "DEFAULT_OUTCOME",
    "DETECTED_VERDICT",
    "HORIZON_DAYS",
    "MIN_FORMULA_N",
    "NO_BOTH_ARM_STRATUM",
    "NO_EFFECT_VERDICT",
    "NO_SERVED_ARM",
    "NO_TASKS",
    "OTHER_BUILD",
    "NO_WITHHELD_ARM",
    "OUTCOMES",
    "POWER_PERMUTATIONS",
    "SECONDARY_VERDICT",
    "TARGET_POWER",
    "ArmCounts",
    "ArmRatioCheck",
    "ArmShares",
    "HoldoutAdjustment",
    "HoldoutAnalysisError",
    "HoldoutCovariateAdjusted",
    "HoldoutDescriptive",
    "HoldoutExclusion",
    "HoldoutBuildCountRow",
    "HoldoutCovariateCoverage",
    "HoldoutFunnel",
    "HoldoutOperationalFunnel",
    "HoldoutGuardrail",
    "HoldoutGuardrailArm",
    "HoldoutGuardrails",
    "HoldoutHorizon",
    "HoldoutInference",
    "HoldoutSettledWindow",
    "HoldoutOperationalByCommit",
    "HoldoutOperationalDescriptive",
    "HoldoutOperationalReport",
    "HoldoutOperationalSessions",
    "HoldoutPower",
    "HoldoutRefusal",
    "HoldoutReport",
    "HoldoutSecondaryInference",
    "HoldoutRows",
    "HoldoutSessions",
    "BY_COMMIT_POOL_THRESHOLD",
    "WINDOW_NOT_SETTLED",
    "analytic_mde",
    "analyze_holdout",
    "analyze_holdout_operational",
    "binomial_two_sided",
    "bootstrap_ci",
    "n_for_mde",
    "share_for_rate",
    "permutation_p_value",
    "permute_within_strata",
    "simulate_power",
    "weighted_difference",
]
