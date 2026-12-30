"""The gate's noise-lift cut-off on hand-built evidence (#1456)."""

from __future__ import annotations

import pytest

from trellis.classify.demotion_gate import (
    CITATION_SCOPE_ALL,
    CITATION_SCOPE_OWN_PROJECT,
    REFUSED_ALL_DISCOUNTED,
    REFUSED_CONTESTED,
    REFUSED_INSUFFICIENT,
    REFUSED_PREDATE_NOISE_LIFT,
    DemotionEvidence,
    screen_noise_candidates,
)


def _screen(evidence: DemotionEvidence, scope: str = CITATION_SCOPE_ALL):
    return screen_noise_candidates(
        [evidence.item_id], [evidence], attributed_packs=10, citation_scope=scope
    )


def _ev(**counts: int) -> DemotionEvidence:
    return DemotionEvidence(item_id="i", appearances=10, **counts)


@pytest.mark.parametrize("scope", [CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT])
def test_every_citation_predating_the_lift_refuses_under_both_scopes(
    scope: str,
) -> None:
    screen = _screen(_ev(unhelpful_count=4, unhelpful_predate_noise_lift=4), scope)
    (decision,) = screen.decisions
    assert decision.reason == REFUSED_PREDATE_NOISE_LIFT
    assert decision.unhelpful_counted == 0
    assert decision.unhelpful_predate_noise_lift == 4
    assert screen.scope_comparison.demoted_under_all == []
    assert screen.scope_comparison.demoted_under_own_project == []


def test_a_refusal_the_cut_off_alone_caused_names_the_lift() -> None:
    """One post-lift citation is below the floor; with the rest it would pass."""
    (decision,) = _screen(
        _ev(unhelpful_count=3, unhelpful_predate_noise_lift=2)
    ).decisions
    assert not decision.admitted
    assert decision.reason == REFUSED_PREDATE_NOISE_LIFT


def test_a_refusal_the_cut_off_did_not_cause_keeps_its_reason() -> None:
    """Contested with or without the pre-lift citations: not the lift's doing."""
    (decision,) = _screen(
        _ev(unhelpful_count=3, unhelpful_predate_noise_lift=1, helpful_count=5)
    ).decisions
    assert decision.reason == REFUSED_CONTESTED
    (insufficient,) = _screen(
        _ev(unhelpful_count=1, unhelpful_predate_noise_lift=0)
    ).decisions
    assert insufficient.reason == REFUSED_INSUFFICIENT


def test_post_lift_citations_admit() -> None:
    (decision,) = _screen(
        _ev(unhelpful_count=5, unhelpful_predate_noise_lift=3)
    ).decisions
    assert decision.admitted
    assert decision.unhelpful_counted == 2


def test_a_foreign_pre_lift_citation_is_not_subtracted_twice() -> None:
    """Under own_project a citation both foreign and pre-lift counts once out."""
    evidence = _ev(
        unhelpful_count=4,
        unhelpful_foreign_project=2,
        unhelpful_predate_noise_lift=2,
        unhelpful_predate_foreign_project=2,
    )
    (decision,) = _screen(evidence, CITATION_SCOPE_OWN_PROJECT).decisions
    assert decision.unhelpful_counted == 2
    assert decision.admitted


def test_scope_discounting_the_post_lift_rest_reads_as_discounted() -> None:
    evidence = _ev(
        unhelpful_count=3,
        unhelpful_foreign_project=3,
        unhelpful_predate_noise_lift=1,
        unhelpful_predate_foreign_project=1,
    )
    (decision,) = _screen(evidence, CITATION_SCOPE_OWN_PROJECT).decisions
    assert decision.reason == REFUSED_ALL_DISCOUNTED


def test_the_cut_off_only_ever_narrows() -> None:
    """For every small evidence shape, admitted with the cut-off => admitted without."""
    for total in range(5):
        for helpful in range(4):
            for predate in range(total + 1):
                for scope in (CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT):
                    cut = _ev(
                        unhelpful_count=total,
                        helpful_count=helpful,
                        unhelpful_predate_noise_lift=predate,
                    )
                    uncut = _ev(unhelpful_count=total, helpful_count=helpful)
                    if _screen(cut, scope).admitted:
                        assert _screen(uncut, scope).admitted


def test_all_pre_lift_reads_as_the_lift_even_when_too_few_to_admit() -> None:
    """One unhelpful citation, before the lift: not ``all_..._discounted`` under all."""
    (decision,) = _screen(
        _ev(unhelpful_count=1, unhelpful_predate_noise_lift=1)
    ).decisions
    assert decision.reason == REFUSED_PREDATE_NOISE_LIFT


def test_the_uncut_comparison_drops_the_foreign_pre_lift_count_too() -> None:
    """Two foreign pre-lift citations and one same-project one after the lift.

    Uncut under ``own_project`` the two foreign ones are discounted as foreign,
    leaving one: insufficient either way, so the lift did not cause the refusal.
    """
    evidence = _ev(
        unhelpful_count=3,
        unhelpful_foreign_project=2,
        unhelpful_predate_noise_lift=2,
        unhelpful_predate_foreign_project=2,
    )
    (decision,) = _screen(evidence, CITATION_SCOPE_OWN_PROJECT).decisions
    assert decision.unhelpful_counted == 1
    assert decision.reason == REFUSED_INSUFFICIENT
    assert decision.unhelpful_predate_foreign_project == 2
