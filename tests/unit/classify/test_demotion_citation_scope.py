"""``noise_demotion_citation_scope``: the gate's own-project discount.

Under ``own_project`` an unhelpful citation stops counting as evidence only
when the citing pack and the item both name a project and the two differ
(``unhelpful_foreign_project``). Everything else counts as under ``all``.
"""

from __future__ import annotations

import pytest
from structlog.testing import capture_logs

from trellis.classify.demotion_gate import (
    CITATION_SCOPE_ALL,
    CITATION_SCOPE_ENV,
    CITATION_SCOPE_OWN_PROJECT,
    CITATION_SCOPE_SETTING,
    REFUSED_ALL_DISCOUNTED,
    REFUSED_CONTESTED,
    REFUSED_INSUFFICIENT,
    REFUSED_NO_UNHELPFUL,
    REFUSED_THIN_CORPUS,
    DemotionEvidence,
    resolve_citation_scope,
    screen_noise_candidates,
)
from trellis.core.settings_registry import SETTINGS_REGISTRY, validate_value


@pytest.fixture(autouse=True)
def _no_scope_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CITATION_SCOPE_ENV, raising=False)


class TestResolveCitationScope:
    def test_unset_is_all(self) -> None:
        assert resolve_citation_scope(None) == CITATION_SCOPE_ALL
        assert resolve_citation_scope({}) == CITATION_SCOPE_ALL

    def test_env_own_project(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(CITATION_SCOPE_ENV, " Own_Project ")
        assert resolve_citation_scope(None) == CITATION_SCOPE_OWN_PROJECT

    def test_setting_own_project(self) -> None:
        settings = {CITATION_SCOPE_SETTING: "own_project"}
        assert resolve_citation_scope(settings) == CITATION_SCOPE_OWN_PROJECT

    def test_env_beats_setting(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(CITATION_SCOPE_ENV, "all")
        settings = {CITATION_SCOPE_SETTING: "own_project"}
        assert resolve_citation_scope(settings) == CITATION_SCOPE_ALL

    def test_bad_env_degrades_to_all_and_names_only_the_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CITATION_SCOPE_ENV, "zzz-not-a-scope")
        with capture_logs() as logs:
            # A bad env value wins over a good stored one, and degrades.
            scope = resolve_citation_scope({CITATION_SCOPE_SETTING: "own_project"})
        assert scope == CITATION_SCOPE_ALL
        events = [e for e in logs if e["event"].endswith("env_unrecognised")]
        assert len(events) == 1
        assert events[0]["var"] == CITATION_SCOPE_ENV
        assert "zzz-not-a-scope" not in repr(events)

    @pytest.mark.parametrize("stored", ["zzz-not-a-scope", 3, ["own_project"]])
    def test_bad_setting_degrades_to_all(self, stored: object) -> None:
        with capture_logs() as logs:
            scope = resolve_citation_scope({CITATION_SCOPE_SETTING: stored})
        assert scope == CITATION_SCOPE_ALL
        events = [e for e in logs if e["event"].endswith("settings_unrecognised")]
        assert len(events) == 1
        assert events[0]["setting"] == CITATION_SCOPE_SETTING

    def test_registry_entry_matches_the_resolver(self) -> None:
        spec = SETTINGS_REGISTRY[CITATION_SCOPE_SETTING]
        assert spec.env_var == CITATION_SCOPE_ENV
        assert spec.default == CITATION_SCOPE_ALL
        assert spec.enum == (CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT)
        assert spec.settings_live is True
        # The governed write path refuses what the resolver would degrade.
        with pytest.raises(ValueError):
            validate_value(spec, "zzz-not-a-scope")


def _ev(
    item_id: str,
    *,
    unhelpful: int,
    foreign: int = 0,
    unknown: int = 0,
    helpful: int = 0,
) -> DemotionEvidence:
    return DemotionEvidence(
        item_id=item_id,
        appearances=max(unhelpful, helpful, 2),
        helpful_count=helpful,
        unhelpful_count=unhelpful,
        unhelpful_foreign_project=foreign,
        unhelpful_unknown_side=unknown,
    )


def _screen(evidence: list[DemotionEvidence], scope: str, *, packs: int = 10):
    return screen_noise_candidates(
        [e.item_id for e in evidence],
        evidence,
        attributed_packs=packs,
        citation_scope=scope,
    )


class TestJudgeUnderScope:
    EVIDENCE: tuple[DemotionEvidence, ...] = (
        # Two foreign citations: evidence under all, none under own_project.
        _ev("all-foreign", unhelpful=2, foreign=2),
        # One foreign, one same-project: two under all, one under own.
        _ev("half-foreign", unhelpful=2, foreign=1),
        # Unknown sides count under both scopes.
        _ev("unknown", unhelpful=2, unknown=2),
        _ev("same", unhelpful=2),
        # Discounting can turn an admission into a contest: helpful is
        # compared with the counted figure, and helpful is never scoped.
        _ev("contested-after", unhelpful=4, foreign=2, helpful=2),
    )

    def _by_id(self, scope: str) -> dict[str, tuple[bool, str, int]]:
        screen = _screen(list(self.EVIDENCE), scope)
        return {
            d.item_id: (d.admitted, d.reason, d.unhelpful_counted)
            for d in screen.decisions
        }

    def test_all_counts_every_citation(self) -> None:
        got = self._by_id(CITATION_SCOPE_ALL)
        assert got == {
            "all-foreign": (True, "", 2),
            "half-foreign": (True, "", 2),
            "unknown": (True, "", 2),
            "same": (True, "", 2),
            "contested-after": (True, "", 4),
        }

    def test_own_project_discounts_foreign_only(self) -> None:
        got = self._by_id(CITATION_SCOPE_OWN_PROJECT)
        assert got == {
            # Cited unhelpful twice, both discounted (#1448): not the
            # nobody-cited-it reason.
            "all-foreign": (False, REFUSED_ALL_DISCOUNTED, 0),
            "half-foreign": (False, REFUSED_INSUFFICIENT, 1),
            "unknown": (True, "", 2),
            "same": (True, "", 2),
            "contested-after": (False, REFUSED_CONTESTED, 2),
        }

    @pytest.mark.parametrize("scope", [CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT])
    def test_never_cited_keeps_the_no_citation_reason(self, scope: str) -> None:
        """Zero unhelpful citations reads ``no_unhelpful_citation`` either way."""
        screen = _screen([_ev("never", unhelpful=0, helpful=1)], scope)
        assert screen.decisions[0].reason == REFUSED_NO_UNHELPFUL
        assert screen.refused_by_reason == {REFUSED_NO_UNHELPFUL: 1}

    def test_all_discounted_counts_under_its_own_reason(self) -> None:
        screen = _screen(list(self.EVIDENCE), CITATION_SCOPE_OWN_PROJECT)
        assert screen.refused_by_reason == {
            REFUSED_ALL_DISCOUNTED: 1,
            REFUSED_INSUFFICIENT: 1,
            REFUSED_CONTESTED: 1,
        }
        assert REFUSED_ALL_DISCOUNTED not in {
            d.reason for d in _screen(list(self.EVIDENCE), CITATION_SCOPE_ALL).decisions
        }

    @pytest.mark.parametrize("scope", [CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT])
    def test_decision_reports_raw_and_split_counts(self, scope: str) -> None:
        screen = _screen(list(self.EVIDENCE), scope)
        row = next(d for d in screen.decisions if d.item_id == "half-foreign")
        assert row.unhelpful_count == 2
        assert row.unhelpful_foreign_project == 1
        assert row.unhelpful_unknown_side == 0
        assert screen.citation_scope == scope

    @pytest.mark.parametrize("scope", [CITATION_SCOPE_ALL, CITATION_SCOPE_OWN_PROJECT])
    def test_comparison_is_the_same_whatever_scope_is_active(self, scope: str) -> None:
        cmp = _screen(list(self.EVIDENCE), scope).scope_comparison
        assert cmp.demoted_under_all == [
            "all-foreign",
            "half-foreign",
            "unknown",
            "same",
            "contested-after",
        ]
        assert cmp.demoted_under_own_project == ["unknown", "same"]
        assert cmp.demoted_only_under_all == [
            "all-foreign",
            "half-foreign",
            "contested-after",
        ]
        assert cmp.demoted_only_under_own_project == []
        assert cmp.unhelpful_citations == 12
        assert cmp.unhelpful_foreign_project == 5
        assert cmp.unhelpful_unknown_side == 2
        assert cmp.unhelpful_same_project == 5

    def test_active_admitted_equals_comparison_column(self) -> None:
        for scope, column in (
            (CITATION_SCOPE_ALL, "demoted_under_all"),
            (CITATION_SCOPE_OWN_PROJECT, "demoted_under_own_project"),
        ):
            screen = _screen(list(self.EVIDENCE), scope)
            assert screen.admitted == getattr(screen.scope_comparison, column)

    def test_thin_corpus_demotes_nothing_under_either(self) -> None:
        screen = _screen(list(self.EVIDENCE), CITATION_SCOPE_OWN_PROJECT, packs=1)
        assert screen.suppressed_reason == REFUSED_THIN_CORPUS
        cmp = screen.scope_comparison
        assert cmp.demoted_under_all == []
        assert cmp.demoted_under_own_project == []
        # The counts still describe the items.
        assert cmp.unhelpful_foreign_project == 5
        row = next(d for d in screen.decisions if d.item_id == "all-foreign")
        assert (row.unhelpful_counted, row.unhelpful_foreign_project) == (0, 2)

    def test_unknown_scope_is_refused(self) -> None:
        with pytest.raises(ValueError, match="citation_scope"):
            _screen(list(self.EVIDENCE), "everything")

    def test_default_scope_is_all(self) -> None:
        screen = screen_noise_candidates(
            ["all-foreign"], [self.EVIDENCE[0]], attributed_packs=10
        )
        assert screen.citation_scope == CITATION_SCOPE_ALL
        assert screen.admitted == ["all-foreign"]

    def test_score_row_without_split_reads_zero(self) -> None:
        ev = DemotionEvidence.from_score_row(
            {"item_id": "x", "appearances": 2, "unhelpful_count": 2}
        )
        assert (ev.unhelpful_foreign_project, ev.unhelpful_unknown_side) == (0, 0)
