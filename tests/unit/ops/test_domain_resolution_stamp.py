"""The write-path stamp: vocabulary, caching, never-overwrite, fail-open."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import trellis.ops.domain_resolution as stamp_mod
from trellis.classify.domain_resolution import DomainResolution
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
    describe_new_domain,
    domain_vocabulary,
    read_domain_vocabulary,
    stamp_domain_resolution,
)
from trellis.schemas.enums import TraceSource
from trellis.schemas.trace import Trace, TraceContext
from trellis.stores.registry import StoreRegistry


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    clear_domain_vocabulary_cache()
    reg = StoreRegistry(
        stores_dir=tmp_path / "stores",
        classify_config={"domain_aliases": {"pay-svc": "payments-service"}},
    )
    yield reg
    reg.close()
    clear_domain_vocabulary_cache()


def _trace(domain: str | None, metadata: dict[str, Any] | None = None) -> Trace:
    return Trace(
        source=TraceSource.AGENT,
        intent="probe",
        context=TraceContext(agent_id="a", domain=domain),
        metadata=metadata or {},
    )


class TestVocabulary:
    def test_union_of_alias_targets_classifier_domains_and_stored_traces(
        self, registry: StoreRegistry
    ) -> None:
        registry.operational.trace_store.append(_trace("ledger-ai"))
        vocabulary = read_domain_vocabulary(registry)
        assert "payments-service" in vocabulary.known
        assert set(registry.domain_keyword_map()) <= vocabulary.known
        assert "ledger-ai" in vocabulary.known
        assert vocabulary.aliases == {"pay-svc": "payments-service"}

    def test_a_stored_alias_key_is_not_a_known_name(
        self, registry: StoreRegistry
    ) -> None:
        registry.operational.trace_store.append(_trace("pay-svc"))
        assert "pay-svc" not in read_domain_vocabulary(registry).known
        _, resolution = stamp_domain_resolution(registry, _trace("pay-svc"))
        assert resolution is not None
        assert (resolution.how, resolution.resolved) == ("alias", "payments-service")

    def test_a_stored_spelling_of_an_alias_key_does_not_shadow_it(
        self, tmp_path: Path
    ) -> None:
        reg = StoreRegistry(
            stores_dir=tmp_path / "alias-stores",
            classify_config={"domain_aliases": {"Ledger": "ledger-ai"}},
        )
        try:
            reg.operational.trace_store.append(_trace("ledger"))
            assert "ledger" not in read_domain_vocabulary(reg).known
            for sent in ("Ledger", "LEDGER", "ledger"):
                _, resolution = stamp_domain_resolution(reg, _trace(sent))
                assert resolution is not None
                assert (resolution.how, resolution.resolved) == (
                    "alias",
                    "ledger-ai",
                ), sent
        finally:
            reg.close()
            clear_domain_vocabulary_cache()

    @staticmethod
    def _resolve_under(
        tmp_path: Path, aliases: dict[str, str], sent: str
    ) -> DomainResolution:
        clear_domain_vocabulary_cache()
        reg = StoreRegistry(
            stores_dir=tmp_path / "target-stores",
            classify_config={"domain_aliases": aliases},
        )
        try:
            _, resolution = stamp_domain_resolution(reg, _trace(sent))
            assert resolution is not None
            return resolution
        finally:
            reg.close()
            clear_domain_vocabulary_cache()

    def test_an_alias_target_sharing_a_keys_form_is_exact(self, tmp_path: Path) -> None:
        """The key ``Payments_Service`` normalises to its own target.

        The target is still a destination, so sending it is an exact hit,
        not an alias hop onto itself.
        """
        aliases = {"Payments_Service": "payments-service"}
        resolution = self._resolve_under(tmp_path, aliases, "payments-service")
        assert (resolution.how, resolution.resolved) == ("exact", "payments-service")

    def test_an_alias_target_is_exact_even_when_another_key_shares_its_form(
        self, tmp_path: Path
    ) -> None:
        """``ledger`` is the target of ``ldgr`` and the form of key ``Ledger``.

        The operator named ``ledger`` as a destination, so an exact match on
        it wins: hopping it on to ``ledger-ai`` would record a merge nobody
        approved for that spelling. The key ``Ledger`` sent as typed still
        takes its own alias.
        """
        aliases = {"ldgr": "ledger", "Ledger": "ledger-ai"}
        resolution = self._resolve_under(tmp_path, aliases, "ledger")
        assert (resolution.how, resolution.resolved) == ("exact", "ledger")
        resolution = self._resolve_under(tmp_path, aliases, "ldgr")
        assert (resolution.how, resolution.resolved) == ("alias", "ledger")
        resolution = self._resolve_under(tmp_path, aliases, "Ledger")
        assert (resolution.how, resolution.resolved) == ("alias", "ledger-ai")

    def test_cached_within_the_ttl(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[StoreRegistry] = []
        real = stamp_mod.read_domain_vocabulary

        def counting(reg: StoreRegistry) -> Any:
            calls.append(reg)
            return real(reg)

        monkeypatch.setattr(stamp_mod, "read_domain_vocabulary", counting)
        domain_vocabulary(registry)
        domain_vocabulary(registry)
        assert len(calls) == 1
        monkeypatch.setattr(stamp_mod, "VOCABULARY_TTL_SECONDS", -1.0)
        clear_domain_vocabulary_cache()
        domain_vocabulary(registry)
        domain_vocabulary(registry)
        assert len(calls) == 3


class TestCacheWindows:
    """A success is reused for the long window, a failure only the short one."""

    def test_the_failure_window_is_shorter_than_the_success_window(self) -> None:
        assert 0 < stamp_mod.VOCABULARY_FAILURE_TTL_SECONDS
        assert (
            stamp_mod.VOCABULARY_FAILURE_TTL_SECONDS
            < stamp_mod.VOCABULARY_TTL_SECONDS
        )

    def test_a_success_is_reused_until_the_success_window_ends(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[StoreRegistry] = []
        real = stamp_mod.read_domain_vocabulary

        def counting(reg: StoreRegistry) -> Any:
            calls.append(reg)
            return real(reg)

        clock = [1000.0]
        monkeypatch.setattr(stamp_mod, "read_domain_vocabulary", counting)
        monkeypatch.setattr(stamp_mod.time, "monotonic", lambda: clock[0])
        domain_vocabulary(registry)
        clock[0] += stamp_mod.VOCABULARY_TTL_SECONDS - 1
        domain_vocabulary(registry)
        assert len(calls) == 1
        clock[0] += 2
        domain_vocabulary(registry)
        assert len(calls) == 2

    def test_a_failure_is_retried_after_the_failure_window(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from structlog.testing import capture_logs

        calls: list[StoreRegistry] = []

        def boom(reg: StoreRegistry) -> Any:
            calls.append(reg)
            msg = "vocabulary exploded"
            raise RuntimeError(msg)

        clock = [1000.0]
        monkeypatch.setattr(stamp_mod, "read_domain_vocabulary", boom)
        monkeypatch.setattr(stamp_mod.time, "monotonic", lambda: clock[0])
        with capture_logs() as logs:
            for _ in range(3):
                with pytest.raises(stamp_mod.VocabularyUnavailableError):
                    domain_vocabulary(registry)
            assert len(calls) == 1
            clock[0] += stamp_mod.VOCABULARY_FAILURE_TTL_SECONDS - 1
            with pytest.raises(stamp_mod.VocabularyUnavailableError):
                domain_vocabulary(registry)
            assert len(calls) == 1
            clock[0] += 2
            for _ in range(3):
                with pytest.raises(stamp_mod.VocabularyUnavailableError):
                    domain_vocabulary(registry)
        assert len(calls) == 2
        warnings = [e["event"] for e in logs if e["log_level"] == "warning"]
        assert warnings == ["domain_resolution.vocabulary_read_failed"] * 2


class TestStamp:
    def test_records_resolution_and_leaves_context_domain_alone(
        self, registry: StoreRegistry
    ) -> None:
        sent = _trace("Pay_Svc", {"repo": "x"})
        stamped, resolution = stamp_domain_resolution(registry, sent)
        assert stamped.context.domain == "Pay_Svc"
        assert stamped.context == sent.context
        assert stamped.metadata == {
            "repo": "x",
            DOMAIN_RESOLUTION_KEY: {
                "raw": "Pay_Svc",
                "resolved": "payments-service",
                "how": "alias",
            },
        }
        assert sent.metadata == {"repo": "x"}
        assert resolution == DomainResolution(
            raw="Pay_Svc", resolved="payments-service", how="alias"
        )

    def test_absent_domain_is_skipped(self, registry: StoreRegistry) -> None:
        sent = _trace(None)
        assert stamp_domain_resolution(registry, sent) == (sent, None)

    def test_caller_supplied_key_is_never_overwritten(
        self, registry: StoreRegistry
    ) -> None:
        sent = _trace("ledger", {DOMAIN_RESOLUTION_KEY: "mine"})
        assert stamp_domain_resolution(registry, sent) == (sent, None)

    @pytest.mark.parametrize("target", ["read_domain_vocabulary", "resolve_domain"])
    def test_a_raising_resolver_returns_the_trace_unchanged(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        target: str,
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "resolver exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(stamp_mod, target, boom)
        sent = _trace("ledger")
        assert stamp_domain_resolution(registry, sent) == (sent, None)


class TestDescribe:
    def test_new_with_suggestions(self) -> None:
        line = describe_new_domain(
            DomainResolution(
                raw="ledger-a",
                resolved="ledger-a",
                how="new",
                suggestions=("ledger-ai", "ledger"),
            )
        )
        assert line == (
            'domain "ledger-a" is new here; existing names close to it: '
            "ledger-ai, ledger. If one is the same project, use it next time."
        )

    @pytest.mark.parametrize(
        "resolution",
        [
            None,
            DomainResolution(raw="x", resolved="x", how="new"),
            DomainResolution(raw="x", resolved="x", how="exact"),
        ],
    )
    def test_nothing_otherwise(self, resolution: DomainResolution | None) -> None:
        assert describe_new_domain(resolution) is None
