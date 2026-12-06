"""The pure write-side domain resolver: each outcome, and what it never does."""

from __future__ import annotations

import pytest

from trellis.classify.domain_resolution import (
    MAX_SUGGESTIONS,
    DomainResolution,
    normalise_domain,
    resolve_domain,
)

_KNOWN = ["payments-service", "ledger", "ledger-ai", "search-indexer"]
_ALIASES = {"pay-svc": "payments-service"}


def _resolve(raw: str | None) -> DomainResolution:
    return resolve_domain(raw, aliases=_ALIASES, known=_KNOWN)


class TestNormalise:
    @pytest.mark.parametrize(
        ("raw", "form"),
        [
            ("Payments_Service", "payments-service"),
            ("  payments   service ", "payments-service"),
            ("payments--_ service", "payments-service"),
            ("_payments_", "payments"),
            ("PAYMENTS", "payments"),
            ("Straße", "strasse"),
            ("", ""),
            (" _- ", ""),
        ],
    )
    def test_forms(self, raw: str, form: str) -> None:
        assert normalise_domain(raw) == form


class TestHow:
    @pytest.mark.parametrize("raw", [None, "", "   ", "_-_"])
    def test_empty(self, raw: str | None) -> None:
        resolution = _resolve(raw)
        assert resolution.how == "empty"
        assert resolution.resolved is None
        assert resolution.suggestions == ()

    def test_exact(self) -> None:
        resolution = _resolve("ledger-ai")
        assert (resolution.how, resolution.resolved) == ("exact", "ledger-ai")
        assert resolution.suggestions == ()

    def test_exact_keeps_a_known_name_that_is_not_in_normal_form(self) -> None:
        resolution = resolve_domain("Ledger_AI", aliases={}, known=["Ledger_AI"])
        assert (resolution.how, resolution.resolved) == ("exact", "Ledger_AI")

    def test_normalised(self) -> None:
        resolution = _resolve(" Payments_Service ")
        assert (resolution.how, resolution.resolved) == (
            "normalised",
            "payments-service",
        )
        assert resolution.raw == " Payments_Service "
        assert resolution.suggestions == ()

    def test_normalised_prefers_the_known_name_already_in_normal_form(self) -> None:
        resolution = resolve_domain(
            "PAYMENTS SERVICE",
            aliases={},
            known=["Payments_Service", "payments-service", "PAYMENTS-SERVICE"],
        )
        assert resolution.resolved == "payments-service"

    def test_alias_applies_to_the_normalised_form(self) -> None:
        resolution = _resolve("Pay_Svc")
        assert (resolution.how, resolution.resolved) == ("alias", "payments-service")
        assert resolution.suggestions == ()

    def test_alias_key_is_matched_by_its_normal_form(self) -> None:
        resolution = resolve_domain(
            "pay-svc", aliases={"Pay_Svc": "payments-service"}, known=[]
        )
        assert (resolution.how, resolution.resolved) == ("alias", "payments-service")

    def test_ambiguous_alias_forms_resolve_through_neither(self) -> None:
        aliases = {"pay-svc": "payments-service", "Pay_Svc": "payouts"}
        # A third spelling reaches the colliding form only by normalising.
        resolution = resolve_domain("PAY SVC", aliases=aliases, known=[])
        assert resolution.how == "new"
        # Each key, sent exactly, is an exact alias hit and resolves to its own
        # target.
        exact = resolve_domain("pay-svc", aliases=aliases, known=[])
        assert (exact.how, exact.resolved) == ("alias", "payments-service")

    def test_known_name_wins_over_alias(self) -> None:
        resolution = resolve_domain(
            "ledger", aliases={"ledger": "ledger-ai"}, known=["ledger"]
        )
        assert resolution.how == "exact"

    def test_exact_alias_key_wins_over_a_normalised_stored_spelling(self) -> None:
        # The gate's repro: a stored ``ledger`` must not shadow the approved
        # alias ``Ledger``, which the alias rewrite maps to ``ledger-ai``.
        resolution = resolve_domain(
            "Ledger", aliases={"Ledger": "ledger-ai"}, known=["ledger"]
        )
        assert (resolution.how, resolution.resolved) == ("alias", "ledger-ai")

    def test_new_resolves_to_the_normalised_spelling(self) -> None:
        resolution = _resolve("Fraud_Scoring")
        assert (resolution.how, resolution.resolved) == ("new", "fraud-scoring")

    def test_record_shape(self) -> None:
        assert _resolve("Pay_Svc").to_record() == {
            "raw": "Pay_Svc",
            "resolved": "payments-service",
            "how": "alias",
        }


class TestSuggestions:
    def test_prefix_and_suffix_relations_are_suggested_never_resolved(self) -> None:
        for raw, related in (("ledger-ai", "ledger"), ("ledger", "ledger-ai")):
            known = [related]
            resolution = resolve_domain(raw, aliases={}, known=known)
            assert resolution.how == "new"
            assert resolution.resolved == raw
            assert resolution.suggestions == (related,)

    def test_suffix_relation_is_suggested(self) -> None:
        resolution = resolve_domain("indexer", aliases={}, known=["search-indexer"])
        assert (resolution.how, resolution.suggestions) == ("new", ("search-indexer",))

    def test_nearest_first(self) -> None:
        resolution = _resolve("ledger-a")
        assert resolution.how == "new"
        assert resolution.suggestions[:2] == ("ledger-ai", "ledger")

    def test_typo_is_suggested(self) -> None:
        resolution = _resolve("payments-servce")
        assert resolution.suggestions == ("payments-service",)

    def test_unrelated_name_gets_no_suggestions(self) -> None:
        assert _resolve("weather-station").suggestions == ()

    def test_a_short_affix_is_not_enough(self) -> None:
        resolution = resolve_domain("ai", aliases={}, known=["ledger-ai"])
        assert (resolution.how, resolution.suggestions) == ("new", ())

    def test_a_three_letter_affix_is_suggested(self) -> None:
        resolution = resolve_domain("api", aliases={}, known=["api-gateway"])
        assert resolution.suggestions == ("api-gateway",)

    def test_capped(self) -> None:
        known = [f"ledger-{n}" for n in range(10)]
        resolution = resolve_domain("ledger", aliases={}, known=known)
        assert len(resolution.suggestions) == MAX_SUGGESTIONS

    def test_deterministic(self) -> None:
        known = [f"ledger-{n}" for n in range(10)]
        first = resolve_domain("ledger", aliases={}, known=known)
        again = resolve_domain("ledger", aliases={}, known=list(reversed(known)))
        assert first == again

    @pytest.mark.parametrize(
        "raw", ["ledger-ai", "Payments_Service", "Pay_Svc", "", "   "]
    )
    def test_only_on_new(self, raw: str) -> None:
        resolution = _resolve(raw)
        assert resolution.how != "new"
        assert resolution.suggestions == ()
