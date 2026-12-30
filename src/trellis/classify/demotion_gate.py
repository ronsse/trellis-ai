"""Evidence gate for effectiveness-based noise demotion (#336).

**Demotion requires evidence of unhelpfulness, never absence of evidence
of helpfulness.** That inversion is the whole module.

The effectiveness pass proposes noise candidates from
``usage_rate = helpful_citations / appearances`` and demotes everything
below ``noise_rate_threshold`` (0.3). The rule reads as "served often,
rarely used" — but it is a claim about a *base rate*, and the base rate
was never measured. On the reference deployment, 30 days to 2026-08-28:

===========================================  =======
measurement                                    value
===========================================  =======
servings (item x graded pack)                    340
helpful citations                                 35
``P(item cited helpful | item served)``       0.1029
unhelpful citations                              140
``P(item cited unhelpful | item served)``     0.4118
servings inside a pack carrying any verdict   0.932
===========================================  =======

The observed consequence needs no model: the proposal rule flagged
**64 of 79 scored items (81%)** on the live corpus — including durable
technical memories that #336 had already restored once, and which the
nightly loop re-demoted on 2026-08-27.

What explains it, treating citations as independent draws at the base
rate (an approximation — citations within one pack are not independent,
and a genuinely useful item should draw above base), is that an ordinary
item served twice goes uncited with probability ``0.897^2 = 0.805``.
Raising ``min_appearances`` does not rescue it: at five appearances that
is still 0.58, and no production item has been served more than five
times. The approximation is only used to explain the 81%; nothing in the
gate depends on it.

The negative signal, meanwhile, is **four times denser** than the
positive one and goes completely unread: the proposal rule never looks
at ``unhelpful_item_ids``. This gate reads it.

Two independent conditions, both of which must hold before a proposed
candidate is admitted:

1. **Corpus coverage** — at least :data:`MIN_ATTRIBUTED_PACKS` packs in
   the window carried a per-item verdict. Below that there is no
   population to reason over and the whole batch is refused, in the
   shape :mod:`trellis.retrieve.pack_value` established: state the
   coverage, refuse the ratio, name the reason.
2. **Per-item evidence** — the item was cited *unhelpful* at least
   :data:`MIN_UNHELPFUL_CITATIONS` times, and cited unhelpful more often
   than helpful.

Condition 1 alone would have changed nothing: production sits at 17
attributed packs, comfortably over the floor, so a coverage gate passes
today and demotes the same 64 items. It is included because coverage can
collapse (a grading agent goes dark, #309) and silence must not read as
consensus — not because it is what makes the gate sound. Condition 2 is
what makes it sound, and the two are deliberately not collapsed into one
number: they fail for different reasons and a reader needs to know which.

Screening is a *decision* and is kept separate from the write —
:func:`~trellis.classify.feedback.apply_noise_tags` stays a dumb writer,
so a caller performing a deliberate manual demotion (which is not an
inference and needs no evidence) is unaffected.

**Citation scope** (:data:`CITATION_SCOPE_SETTING`, default ``all``). An
agent working in one project that marks another project's memory unhelpful
is usually saying "wrong project", not "bad memory". Under ``own_project``
such a citation is not counted as evidence, but only when both the citing
pack and the item record a project and the two differ; an unknown side
counts, so the setting can only narrow what ``all`` would demote. Every
decision reports the counted figure and the foreign and unknown splits, and
every screen carries both scopes' outcomes
(:class:`CitationScopeComparison`), so switching can be priced first.
Nothing here un-tags an item already demoted.

**A lifted demotion is not re-demoted on the same evidence** (#1456). An
operator's ``content_tags.lift_noise`` overrides the loop's verdict, so every
unhelpful citation of an item dated at or before that item's latest
``CONTENT_TAGS_NOISE_LIFTED`` event is not counted
(:attr:`DemotionEvidence.unhelpful_predate_noise_lift`). Citations after the
lift count as any other, so new evidence can demote it again. Like the scope,
the cut-off only ever lowers the counted figure; an item refused only because
of it reads :data:`REFUSED_PREDATE_NOISE_LIFT`.

Demotion remains a **penalty, not an exclusion**, and remains reversible:
an admitted item is tagged ``signal_quality="noise"`` and dropped from
packs by default, and ``retention.restore`` can undo the archival that
follows. The gate narrows *which* items reach that path; it does not
change what the path does.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from typing import Any

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel
from trellis.core.knobs import resolve_int_knob

logger = structlog.get_logger(__name__)

#: Minimum packs carrying a per-item verdict before *any* demotion is
#: admitted. Shares the value and the reasoning of
#: :data:`trellis.retrieve.pack_value.MIN_ATTRIBUTED_PACKS` — below this
#: a rate is not a measurement — so the two coverage surfaces apply one
#: standard. Imported by value rather than by reference to keep
#: ``classify`` free of a dependency on ``retrieve``.
MIN_ATTRIBUTED_PACKS = 5

#: Minimum explicit ``unhelpful_item_ids`` citations before an item is
#: admitted for demotion. One citation is too cheap at the measured
#: unhelpful base rate (0.41): a single serving of an ordinary item
#: produces one roughly two times in five. Two independent citations put
#: that at ~0.17 while still admitting 24 of 79 scored items on the live
#: corpus — the gate has to be able to say *yes*, or it is the same
#: constant it replaces pointing the other way.
MIN_UNHELPFUL_CITATIONS = 2

#: Settings-registry wiring for the two thresholds above — env wins over a
#: stored override, which wins over the module constant. Every caller
#: that builds the two counts this gate checks (the nightly curation
#: worker and the CLI/REST surfaces that run the same analysis on demand)
#: resolves through :func:`resolve_demotion_thresholds` rather than
#: passing the bare constants, so a settings-store change reaches all of
#: them identically. See ``trellis.core.settings_registry``'s
#: ``noise_demotion_min_attributed_packs`` / ``noise_demotion_min_unhelpful_citations``
#: entries.
MIN_ATTRIBUTED_PACKS_ENV = "TRELLIS_NOISE_DEMOTION_MIN_ATTRIBUTED_PACKS"
MIN_UNHELPFUL_CITATIONS_ENV = "TRELLIS_NOISE_DEMOTION_MIN_UNHELPFUL_CITATIONS"
MIN_ATTRIBUTED_PACKS_SETTING = "noise_demotion_min_attributed_packs"
MIN_UNHELPFUL_CITATIONS_SETTING = "noise_demotion_min_unhelpful_citations"


def _resolve_int_threshold(
    *,
    env_var: str,
    setting_name: str,
    default: int,
    settings: Mapping[str, Any] | None,
) -> int:
    """Resolve one integer knob: env var, then a stored setting, then default.

    Delegates to :func:`trellis.core.knobs.resolve_int_knob` (the one
    shared implementation; see its docstring for the coercion and
    precedence rules). ``warning_prefix="demotion_gate"`` keeps this
    caller's event names — ``demotion_gate.bad_env_int`` /
    ``demotion_gate.bad_settings_int`` — exactly what they were before.
    Kept under its original name (``_resolve_int_threshold``, not
    ``_resolve_int_knob``) since that is this module's own near-copy
    spelling, which the other four callers' docstrings already name.
    """
    return resolve_int_knob(
        env_var=env_var,
        setting_name=setting_name,
        default=default,
        settings=settings,
        warning_prefix="demotion_gate",
    )


def resolve_demotion_thresholds(
    settings: Mapping[str, Any] | None = None,
) -> tuple[int, int]:
    """Resolve ``(min_attributed_packs, min_unhelpful_citations)``.

    Env beats a settings-store override beats the module default — the
    same precedence every other read-side knob in this codebase applies
    (see :mod:`trellis.retrieve.builder_factory`'s ``graph_seeding``).
    A caller that already received an explicit per-call override (a CLI
    flag, a query parameter) should use that instead of calling this at
    all; this is for the common case where nothing was explicitly passed.
    """
    return (
        _resolve_int_threshold(
            env_var=MIN_ATTRIBUTED_PACKS_ENV,
            setting_name=MIN_ATTRIBUTED_PACKS_SETTING,
            default=MIN_ATTRIBUTED_PACKS,
            settings=settings,
        ),
        _resolve_int_threshold(
            env_var=MIN_UNHELPFUL_CITATIONS_ENV,
            setting_name=MIN_UNHELPFUL_CITATIONS_SETTING,
            default=MIN_UNHELPFUL_CITATIONS,
            settings=settings,
        ),
    )


#: Which unhelpful citations count as evidence (``noise_demotion_citation_scope``).
#: ``all`` (the default) counts every one, exactly as before the knob existed.
#: ``own_project`` discounts a citation only when **both** sides name a
#: project and the two differ: the citing pack's
#: ``domain_resolution.resolved`` and the item's own
#: ``metadata["domain_resolution"].resolved``. A side that is unrecorded,
#: ``none_*`` (``resolved`` is ``None``), or a pack that named no domain is
#: *unknown*, and an unknown side counts exactly as under ``all``: history
#: carries no records, so reading unknown as foreign would switch demotion
#: off, and not knowing the project is no evidence of a wrong one. Helpful
#: citations are never scoped. Env beats a stored setting beats ``all``; an
#: unrecognised value degrades to ``all`` with a warning that names the
#: variable or setting, never the value.
CITATION_SCOPE_ENV = "TRELLIS_DEMOTION_CITATION_SCOPE"
CITATION_SCOPE_SETTING = "noise_demotion_citation_scope"
CITATION_SCOPE_ALL = "all"
CITATION_SCOPE_OWN_PROJECT = "own_project"
CITATION_SCOPES: tuple[str, ...] = (CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT)


def resolve_citation_scope(settings: Mapping[str, Any] | None = None) -> str:
    """Resolve the citation scope: env, then a stored setting, then ``all``."""
    raw = os.environ.get(CITATION_SCOPE_ENV, "").strip().lower()
    if raw:
        if raw in CITATION_SCOPES:
            return raw
        logger.warning(
            "demotion_gate.citation_scope_env_unrecognised",
            var=CITATION_SCOPE_ENV,
            effective=CITATION_SCOPE_ALL,
        )
        return CITATION_SCOPE_ALL
    stored = (settings or {}).get(CITATION_SCOPE_SETTING)
    value = stored.strip().lower() if isinstance(stored, str) else ""
    if value in CITATION_SCOPES:
        return value
    if value or (stored is not None and not isinstance(stored, str)):
        logger.warning(
            "demotion_gate.citation_scope_settings_unrecognised",
            setting=CITATION_SCOPE_SETTING,
            effective=CITATION_SCOPE_ALL,
        )
    return CITATION_SCOPE_ALL


#: Refusal slugs. Machine-readable, stable, and distinct per cause — a
#: reader has to be able to tell "nobody graded this" from "graders
#: disagreed" from "the corpus is too thin to ask".
REFUSED_THIN_CORPUS = "below_min_attributed_packs"
REFUSED_NO_EVIDENCE = "no_evidence_supplied"
REFUSED_NO_UNHELPFUL = "no_unhelpful_citation"
#: Cited unhelpful, but the active scope discounted every one of those
#: citations (``own_project``, each from a pack scoped to another project).
#: Distinct from :data:`REFUSED_NO_UNHELPFUL`, which means nobody cited it
#: unhelpful at all. Never produced under ``all``, which discounts nothing.
REFUSED_ALL_DISCOUNTED = "all_unhelpful_citations_discounted"
REFUSED_INSUFFICIENT = "insufficient_unhelpful_citations"
#: Refused only because unhelpful citations dated at or before the item's
#: latest ``CONTENT_TAGS_NOISE_LIFTED`` event are not counted: with them
#: counted, the same scope would have admitted it (or every unhelpful
#: citation predates the lift). Never produced when no lift names the item.
REFUSED_PREDATE_NOISE_LIFT = "citations_predate_noise_lift"
REFUSED_CONTESTED = "contested_by_helpful_citations"


class DemotionEvidence(TrellisModel):
    """Per-item citation counts backing (or failing to back) a demotion."""

    item_id: str
    #: Times the item was served in a pack that later received feedback.
    appearances: int = 0
    #: Times a feedback event named it in ``helpful_item_ids``.
    helpful_count: int = 0
    #: Times a feedback event named it in ``unhelpful_item_ids``.
    unhelpful_count: int = 0
    #: Of ``unhelpful_count``: citations where the citing pack and the item
    #: both name a project and the two differ. Discounted under
    #: ``own_project``; reported, and changing nothing, under ``all``.
    unhelpful_foreign_project: int = 0
    #: Of ``unhelpful_count``: citations where either side names no project.
    #: Counted under both scopes.
    unhelpful_unknown_side: int = 0
    #: Of ``unhelpful_count``: citations dated at or before the item's latest
    #: ``CONTENT_TAGS_NOISE_LIFTED`` event. Never counted, under either scope.
    unhelpful_predate_noise_lift: int = 0
    #: Of ``unhelpful_predate_noise_lift``: those also foreign-project, so
    #: ``own_project`` does not discount them a second time.
    unhelpful_predate_foreign_project: int = 0

    @classmethod
    def from_score_row(cls, row: Mapping[str, Any]) -> DemotionEvidence:
        """Build from an ``EffectivenessReport.item_scores`` row.

        Tolerates a row missing ``unhelpful_count`` — an older report, or
        one produced by a backend that never counted it — by treating the
        absence as zero unhelpful citations, which refuses rather than
        admits. Absent evidence must never be the permissive branch.
        """
        return cls(
            item_id=str(row.get("item_id", "")),
            appearances=int(row.get("appearances", 0) or 0),
            helpful_count=int(row.get("referenced_count", 0) or 0),
            unhelpful_count=int(row.get("unhelpful_count", 0) or 0),
        )


class DemotionDecision(TrellisModel):
    """One candidate's verdict, with the counts that produced it."""

    item_id: str
    admitted: bool
    #: Empty when admitted; one of the ``REFUSED_*`` slugs otherwise.
    reason: str = ""
    appearances: int = 0
    helpful_count: int = 0
    unhelpful_count: int = 0
    #: Unhelpful citations the active scope counted as evidence. Equals
    #: ``unhelpful_count`` under ``all``.
    unhelpful_counted: int = 0
    #: Unhelpful citations from a different project than the item's own
    #: (both sides known). Discounted only under ``own_project``.
    unhelpful_foreign_project: int = 0
    #: Unhelpful citations with an unknown side; counted under both scopes.
    unhelpful_unknown_side: int = 0
    #: Unhelpful citations dated at or before the item's latest noise lift;
    #: never counted.
    unhelpful_predate_noise_lift: int = 0
    #: Of ``unhelpful_predate_noise_lift``: those also foreign-project. With it,
    #: ``unhelpful_counted`` is rebuilt from this record alone under
    #: ``own_project``: ``unhelpful_count - unhelpful_predate_noise_lift -
    #: (unhelpful_foreign_project - unhelpful_predate_foreign_project)``.
    unhelpful_predate_foreign_project: int = 0


class CitationScopeComparison(TrellisModel):
    """Both citation scopes over one batch, side by side (ids and counts only).

    Computed on every screen whatever scope is active, so the effect of
    switching can be read before switching. ``demoted_only_under_own_project``
    is empty by construction (discounting only lowers the counted figure and
    helpful citations are never scoped); it is reported so a reader does not
    have to take that on trust.
    """

    demoted_under_all: list[str] = Field(default_factory=list)
    demoted_under_own_project: list[str] = Field(default_factory=list)
    demoted_only_under_all: list[str] = Field(default_factory=list)
    demoted_only_under_own_project: list[str] = Field(default_factory=list)
    #: Unhelpful citations on the screened candidates, split by side.
    unhelpful_citations: int = 0
    unhelpful_same_project: int = 0
    unhelpful_foreign_project: int = 0
    unhelpful_unknown_side: int = 0
    #: Of ``unhelpful_citations``: dated at or before the item's latest noise
    #: lift, so counted under neither scope. Overlaps the three splits above.
    unhelpful_predate_noise_lift: int = 0


class NoiseDemotionScreen(TrellisModel):
    """Outcome of screening one batch of proposed noise candidates.

    Reports the coverage it judged on alongside the verdict, so a reader
    never has to infer why a batch came back empty.
    """

    #: Candidates handed to the screen.
    candidates_considered: int = 0
    #: Item ids cleared for demotion — what a caller should actually write.
    admitted: list[str] = Field(default_factory=list)
    #: Every verdict, admitted and refused alike, in candidate order.
    decisions: list[DemotionDecision] = Field(default_factory=list)
    #: Refusal slug → count. Present even when empty so the shape is stable.
    refused_by_reason: dict[str, int] = Field(default_factory=dict)
    #: Packs in the window that carried any per-item verdict.
    attributed_packs: int = 0
    min_attributed_packs: int = MIN_ATTRIBUTED_PACKS
    min_unhelpful_citations: int = MIN_UNHELPFUL_CITATIONS
    #: True when the whole batch was refused on corpus coverage.
    suppressed: bool = False
    #: :data:`REFUSED_THIN_CORPUS` when suppressed, else empty.
    suppressed_reason: str = ""
    #: The citation scope the decisions above were taken under.
    citation_scope: str = CITATION_SCOPE_ALL
    #: Both scopes' outcomes over this batch; see :class:`CitationScopeComparison`.
    scope_comparison: CitationScopeComparison = Field(
        default_factory=CitationScopeComparison
    )

    @property
    def refused_count(self) -> int:
        """Candidates the screen declined to admit."""
        return self.candidates_considered - len(self.admitted)


def _counted_unhelpful(evidence: DemotionEvidence, citation_scope: str) -> int:
    """Unhelpful citations the scope counts: all of them, or all but foreign.

    Less, under either scope, those dated at or before the item's latest
    noise lift (a foreign one among them is not subtracted twice).
    """
    after_lift = evidence.unhelpful_count - evidence.unhelpful_predate_noise_lift
    if citation_scope == CITATION_SCOPE_OWN_PROJECT:
        return after_lift - (
            evidence.unhelpful_foreign_project
            - evidence.unhelpful_predate_foreign_project
        )
    return after_lift


def _counts(
    evidence: DemotionEvidence | None, citation_scope: str = CITATION_SCOPE_ALL
) -> dict[str, int]:
    """Citation counts to stamp on a decision record.

    ``{}`` when there is no evidence, so the decision keeps its zero
    defaults — and a zero then means what
    :data:`REFUSED_NO_EVIDENCE` says it means. Every decision that *has*
    evidence reports it, including one refused on corpus coverage: the
    counts describe the item, and the coverage floor is a statement
    about the *window*, not about what was cited. Reporting zeros there
    made a refusal-on-coverage indistinguishable from a refusal for want
    of evidence, and contradicted the ``item_scores`` row in the same
    report.
    """
    if evidence is None:
        return {}
    return {
        "appearances": evidence.appearances,
        "helpful_count": evidence.helpful_count,
        "unhelpful_count": evidence.unhelpful_count,
        "unhelpful_counted": _counted_unhelpful(evidence, citation_scope),
        "unhelpful_foreign_project": evidence.unhelpful_foreign_project,
        "unhelpful_unknown_side": evidence.unhelpful_unknown_side,
        "unhelpful_predate_noise_lift": evidence.unhelpful_predate_noise_lift,
        "unhelpful_predate_foreign_project": (
            evidence.unhelpful_predate_foreign_project
        ),
    }


def _judge(
    evidence: DemotionEvidence | None,
    item_id: str,
    *,
    min_unhelpful_citations: int,
    citation_scope: str = CITATION_SCOPE_ALL,
) -> DemotionDecision:
    """Decide one candidate. Pure; the only place the rule is written.

    A refusal the noise-lift cut-off alone caused (the same evidence with its
    pre-lift citations counted would be admitted) reads
    :data:`REFUSED_PREDATE_NOISE_LIFT` rather than the rule it tripped.
    """
    decision = _judge_counted(
        evidence,
        item_id,
        min_unhelpful_citations=min_unhelpful_citations,
        citation_scope=citation_scope,
    )
    if (
        decision.admitted
        or evidence is None
        or evidence.unhelpful_predate_noise_lift <= 0
        or decision.reason == REFUSED_PREDATE_NOISE_LIFT
    ):
        return decision
    uncut = evidence.model_copy(
        update={
            "unhelpful_predate_noise_lift": 0,
            "unhelpful_predate_foreign_project": 0,
        }
    )
    if _judge_counted(
        uncut,
        item_id,
        min_unhelpful_citations=min_unhelpful_citations,
        citation_scope=citation_scope,
    ).admitted:
        return decision.model_copy(update={"reason": REFUSED_PREDATE_NOISE_LIFT})
    return decision


def _judge_counted(
    evidence: DemotionEvidence | None,
    item_id: str,
    *,
    min_unhelpful_citations: int,
    citation_scope: str,
) -> DemotionDecision:
    """:func:`_judge` on the counted figure alone."""
    if evidence is None:
        return DemotionDecision(
            item_id=item_id, admitted=False, reason=REFUSED_NO_EVIDENCE
        )

    unhelpful = _counted_unhelpful(evidence, citation_scope)
    helpful = evidence.helpful_count

    def verdict(*, admitted: bool, reason: str) -> DemotionDecision:
        return DemotionDecision(
            item_id=item_id,
            admitted=admitted,
            reason=reason,
            **_counts(evidence, citation_scope),
        )

    if unhelpful <= 0:
        return verdict(admitted=False, reason=_nothing_counted_reason(evidence))
    if unhelpful < min_unhelpful_citations:
        return verdict(admitted=False, reason=REFUSED_INSUFFICIENT)
    if helpful >= unhelpful:
        # Graders disagreed about this item. Disagreement is a reason to
        # leave it alone, not a tiebreak in favour of removal.
        return verdict(admitted=False, reason=REFUSED_CONTESTED)
    return verdict(admitted=True, reason="")


def _nothing_counted_reason(evidence: DemotionEvidence) -> str:
    """Why no unhelpful citation was counted: none, all pre-lift, or scoped out."""
    if evidence.unhelpful_count <= 0:
        return REFUSED_NO_UNHELPFUL
    if evidence.unhelpful_count <= evidence.unhelpful_predate_noise_lift:
        return REFUSED_PREDATE_NOISE_LIFT
    return REFUSED_ALL_DISCOUNTED


def screen_noise_candidates(
    candidates: Iterable[str],
    evidence: (
        Mapping[str, DemotionEvidence]
        | Iterable[DemotionEvidence | Mapping[str, Any]]
        | None
    ),
    *,
    attributed_packs: int,
    min_unhelpful_citations: int = MIN_UNHELPFUL_CITATIONS,
    min_attributed_packs: int = MIN_ATTRIBUTED_PACKS,
    citation_scope: str = CITATION_SCOPE_ALL,
) -> NoiseDemotionScreen:
    """Screen proposed noise candidates against citation evidence.

    Args:
        candidates: Proposed item ids, e.g.
            ``EffectivenessReport.noise_candidates``.
        evidence: Either a mapping of ``item_id -> DemotionEvidence`` or
            an iterable of ``item_scores`` rows (which are converted via
            :meth:`DemotionEvidence.from_score_row`). ``None`` means no
            evidence was gathered at all — every candidate is refused.
        attributed_packs: Packs in the analysis window whose feedback
            carried at least one per-item verdict. This is the coverage
            the batch is judged on, and it is *not* the count of packs
            served: a served-but-ungraded pack contributes no evidence.
        min_unhelpful_citations: Override for
            :data:`MIN_UNHELPFUL_CITATIONS`.
        min_attributed_packs: Override for :data:`MIN_ATTRIBUTED_PACKS`.
        citation_scope: :data:`CITATION_SCOPE_ALL` (default) or
            :data:`CITATION_SCOPE_OWN_PROJECT`; callers resolve it with
            :func:`resolve_citation_scope`. Any other value is refused
            with ``ValueError`` (a resolver never produces one).

    Returns:
        A :class:`NoiseDemotionScreen`. ``admitted`` is the list a caller
        should write; ``decisions`` explains every candidate either way.
    """
    if citation_scope not in CITATION_SCOPES:
        msg = f"unknown citation_scope; expected one of {CITATION_SCOPES}"
        raise ValueError(msg)
    ids = list(candidates)

    evidence_by_id: dict[str, DemotionEvidence] = {}
    if isinstance(evidence, Mapping):
        evidence_by_id = dict(evidence)
    elif evidence is not None:
        for row in evidence:
            record = (
                row
                if isinstance(row, DemotionEvidence)
                else DemotionEvidence.from_score_row(row)
            )
            if record.item_id:
                evidence_by_id[record.item_id] = record

    # Corpus coverage first: below the floor there is no population to
    # reason over, so per-item verdicts would be theatre.
    if attributed_packs < min_attributed_packs:
        decisions = [
            DemotionDecision(
                item_id=i,
                admitted=False,
                reason=REFUSED_THIN_CORPUS,
                **_counts(evidence_by_id.get(i), citation_scope),
            )
            for i in ids
        ]
        screen = NoiseDemotionScreen(
            candidates_considered=len(ids),
            admitted=[],
            decisions=decisions,
            refused_by_reason={REFUSED_THIN_CORPUS: len(ids)} if ids else {},
            attributed_packs=attributed_packs,
            min_attributed_packs=min_attributed_packs,
            min_unhelpful_citations=min_unhelpful_citations,
            suppressed=True,
            suppressed_reason=REFUSED_THIN_CORPUS,
            citation_scope=citation_scope,
            scope_comparison=_compare_scopes(
                ids,
                evidence_by_id,
                min_unhelpful_citations=min_unhelpful_citations,
                suppressed=True,
            ),
        )
        logger.info(
            "noise_demotion_suppressed",
            candidates=len(ids),
            attributed_packs=attributed_packs,
            min_attributed_packs=min_attributed_packs,
            reason=REFUSED_THIN_CORPUS,
        )
        return screen

    decisions = [
        _judge(
            evidence_by_id.get(i),
            i,
            min_unhelpful_citations=min_unhelpful_citations,
            citation_scope=citation_scope,
        )
        for i in ids
    ]

    admitted = [d.item_id for d in decisions if d.admitted]
    refused_by_reason: dict[str, int] = {}
    for d in decisions:
        if not d.admitted:
            refused_by_reason[d.reason] = refused_by_reason.get(d.reason, 0) + 1

    screen = NoiseDemotionScreen(
        candidates_considered=len(ids),
        admitted=admitted,
        decisions=decisions,
        refused_by_reason=refused_by_reason,
        attributed_packs=attributed_packs,
        min_attributed_packs=min_attributed_packs,
        min_unhelpful_citations=min_unhelpful_citations,
        citation_scope=citation_scope,
        scope_comparison=_compare_scopes(
            ids,
            evidence_by_id,
            min_unhelpful_citations=min_unhelpful_citations,
            suppressed=False,
        ),
    )
    logger.info(
        "noise_demotion_screened",
        candidates=len(ids),
        admitted=len(admitted),
        refused=screen.refused_count,
        refused_by_reason=refused_by_reason,
        attributed_packs=attributed_packs,
    )
    return screen


def _compare_scopes(
    ids: list[str],
    evidence_by_id: Mapping[str, DemotionEvidence],
    *,
    min_unhelpful_citations: int,
    suppressed: bool,
) -> CitationScopeComparison:
    """Judge ``ids`` under both scopes; a suppressed batch demotes nothing."""
    by_scope: dict[str, list[str]] = {}
    for scope in CITATION_SCOPES:
        by_scope[scope] = (
            []
            if suppressed
            else [
                i
                for i in ids
                if _judge(
                    evidence_by_id.get(i),
                    i,
                    min_unhelpful_citations=min_unhelpful_citations,
                    citation_scope=scope,
                ).admitted
            ]
        )
    under_all = by_scope[CITATION_SCOPE_ALL]
    under_own = by_scope[CITATION_SCOPE_OWN_PROJECT]
    own_set, all_set = set(under_own), set(under_all)
    total = foreign = unknown = predate = 0
    for i in ids:
        ev = evidence_by_id.get(i)
        if ev is None:
            continue
        total += ev.unhelpful_count
        foreign += ev.unhelpful_foreign_project
        unknown += ev.unhelpful_unknown_side
        predate += ev.unhelpful_predate_noise_lift
    return CitationScopeComparison(
        demoted_under_all=under_all,
        demoted_under_own_project=under_own,
        demoted_only_under_all=[i for i in under_all if i not in own_set],
        demoted_only_under_own_project=[i for i in under_own if i not in all_set],
        unhelpful_citations=total,
        unhelpful_same_project=total - foreign - unknown,
        unhelpful_foreign_project=foreign,
        unhelpful_unknown_side=unknown,
        unhelpful_predate_noise_lift=predate,
    )
