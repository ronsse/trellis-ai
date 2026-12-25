"""The two completion budgets on the MCP surfaces (#1419).

* ``TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS`` reaches the request the
  ``save_memory`` extractor sends; an invalid value is a ``build_failed``
  extractor state, never a silently defaulted budget.
* ``TRELLIS_RECONCILE_COMPLETION_TOKENS`` reaches the judge's request, and a
  verdict the client reports as cut off at it is ``MAX_TOKENS_REACHED``.

With neither variable set, both requests are the pre-knob ones.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

import trellis.mcp.server as server_mod
import trellis.mcp.tools.memory as memory_tools_mod
import trellis.mcp.wiring as wiring_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.core.write_config import (
    MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV,
    RECONCILE_COMPLETION_TOKENS_ENV,
)
from trellis.extract.context import ExtractionContext
from trellis.extract.save_memory import build_save_memory_extractor
from trellis.llm.types import LLMResponse, Message
from trellis.mcp.reconcile import (
    JUDGE_FAILURE_REASONS,
    ReconcileCandidate,
    ReconcileFallbackReason,
    judge_reconcile,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)

_BASE = "The staging gateway listens on port 9450 for inbound sync jobs."
_NEAR = "The staging gateway listens on port 9451 for inbound sync jobs."


class _RecordingClient:
    def __init__(self, content: str, stop_reason: str | None = None) -> None:
        self.content = content
        self.stop_reason = stop_reason
        self.requests: list[dict[str, Any]] = []

    async def generate(
        self,
        *,
        messages: list[Message],
        temperature: float = 0.3,
        max_tokens: int = 500,
        model: str | None = None,
    ) -> LLMResponse:
        self.requests.append(
            {
                "messages": [m.model_dump() for m in messages],
                "temperature": temperature,
                "max_tokens": max_tokens,
                "model": model,
            }
        )
        return LLMResponse(
            content=self.content, model="fake-model", stop_reason=self.stop_reason
        )


def _reset_extractor_cache() -> None:
    wiring_mod._memory_extractor = None
    wiring_mod._memory_extractor_attempted = False
    wiring_mod._memory_extractor_retry_at = None
    wiring_mod._memory_extractor_reported = None
    wiring_mod._memory_extractor_reported_at = 0.0


@pytest.fixture(autouse=True)
def _fresh_extractor_cache() -> Any:
    _reset_extractor_cache()
    yield
    _reset_extractor_cache()


@pytest.fixture(autouse=True)
def _no_budget_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, raising=False)
    monkeypatch.delenv(RECONCILE_COMPLETION_TOKENS_ENV, raising=False)


_EXTRACT_INPUT = {"doc_id": "mem-1", "text": "@nobody-known filed the ledger"}


async def _extract_requests(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> list[dict[str, Any]]:
    client = _RecordingClient('{"entities": [], "edges": []}')
    monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
    monkeypatch.setattr(wiring_mod, "_build_llm_client", lambda _r, _c: client)
    extractor = server_mod._get_memory_extractor(registry)
    assert extractor is not None
    await extractor.extract(
        dict(_EXTRACT_INPUT), context=ExtractionContext(allow_llm_fallback=True)
    )
    return client.requests


class TestSaveMemoryExtractorBudget:
    async def test_the_knob_reaches_the_request_sent(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, "3000")
        requests = await _extract_requests(temp_registry, monkeypatch)
        assert [r["max_tokens"] for r in requests] == [3000]

    async def test_unset_sends_the_pre_knob_request_byte_for_byte(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        requests = await _extract_requests(temp_registry, monkeypatch)
        baseline = _RecordingClient('{"entities": [], "edges": []}')
        await build_save_memory_extractor(
            alias_resolver=lambda _alias: [], llm_client=baseline
        ).extract(
            dict(_EXTRACT_INPUT), context=ExtractionContext(allow_llm_fallback=True)
        )
        assert requests == baseline.requests
        assert requests[0]["max_tokens"] == 1000

    def test_an_invalid_budget_is_a_build_failure_not_a_default(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, "-5")
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
        client = _RecordingClient("{}")
        monkeypatch.setattr(wiring_mod, "_build_llm_client", lambda _r, _c: client)

        assert server_mod._get_memory_extractor(temp_registry) is None
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_EXTRACTION_STATE, limit=10
        )
        assert [e.payload for e in events] == [
            {
                "state": "unavailable",
                "reason": "build_failed",
                "error_type": "ConfigError",
            }
        ]


_CANDIDATE = ReconcileCandidate(doc_id="doc-1", content=_BASE, similarity=0.9)
_VERDICT = json.dumps({"decision": "supersede", "confidence": 0.9})


def _judge(client: _RecordingClient, **kwargs: Any) -> Any:
    return judge_reconcile(
        client,  # type: ignore[arg-type]
        new_content=_NEAR,
        candidate=_CANDIDATE,
        timeout=5.0,
        model_id="fake-model",
        **kwargs,
    )


class TestJudgeBudget:
    def test_default_request_is_the_pre_knob_one(self) -> None:
        client = _RecordingClient(_VERDICT)
        _judge(client)
        (request,) = client.requests
        assert request["max_tokens"] == 200
        assert request["temperature"] == 0.0
        assert request["model"] is None

    def test_the_budget_argument_is_sent(self) -> None:
        client = _RecordingClient(_VERDICT)
        _judge(client, max_tokens=900)
        assert [r["max_tokens"] for r in client.requests] == [900]

    def test_an_unusable_verdict_cut_off_at_the_cap_is_max_tokens_reached(
        self,
    ) -> None:
        outcome = _judge(
            _RecordingClient('{"decision": "sup', stop_reason="max_tokens")
        )
        assert outcome.fallback is True
        assert outcome.fallback_reason is ReconcileFallbackReason.MAX_TOKENS_REACHED

    @pytest.mark.parametrize("stop_reason", [None, "end_turn"])
    def test_any_other_stop_reason_stays_malformed(
        self, stop_reason: str | None
    ) -> None:
        outcome = _judge(_RecordingClient("x" * 5000, stop_reason=stop_reason))
        assert outcome.fallback_reason is ReconcileFallbackReason.MALFORMED_RESPONSE

    def test_a_usable_verdict_cut_off_at_the_cap_is_still_judged(self) -> None:
        outcome = _judge(_RecordingClient(_VERDICT, stop_reason="max_tokens"))
        assert outcome.fallback is False

    def test_the_cut_off_counts_as_a_judge_failure(self) -> None:
        assert ReconcileFallbackReason.MAX_TOKENS_REACHED in JUDGE_FAILURE_REASONS


def _enable_reconcile(
    monkeypatch: pytest.MonkeyPatch, client: _RecordingClient
) -> None:
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    monkeypatch.setattr(
        memory_tools_mod, "_build_llm_client", lambda _registry, _consumer: client
    )


def _degraded_reasons(registry: StoreRegistry) -> list[str]:
    return [
        e.payload["reason"]
        for e in registry.operational.event_log.get_events(
            event_type=EventType.RECONCILE_DEGRADED, limit=10
        )
    ]


class TestSaveMemoryReconcileBudget:
    def test_the_knob_reaches_the_judge_request(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_memory(_BASE)
        monkeypatch.setenv(RECONCILE_COMPLETION_TOKENS_ENV, "640")
        client = _RecordingClient(json.dumps({"decision": "add", "confidence": 0.9}))
        _enable_reconcile(monkeypatch, client)
        save_memory(_NEAR)
        assert [r["max_tokens"] for r in client.requests] == [640]

    def test_unset_sends_200(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_memory(_BASE)
        client = _RecordingClient(json.dumps({"decision": "add", "confidence": 0.9}))
        _enable_reconcile(monkeypatch, client)
        save_memory(_NEAR)
        assert [r["max_tokens"] for r in client.requests] == [200]

    def test_a_cut_off_verdict_is_recorded_as_max_tokens_reached(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_memory(_BASE)
        _enable_reconcile(monkeypatch, _RecordingClient("{", stop_reason="max_tokens"))
        assert save_memory(_NEAR).startswith("Memory saved:")
        assert _degraded_reasons(temp_registry) == ["max_tokens_reached"]

    def test_an_invalid_budget_sends_nothing_and_adds(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_memory(_BASE)
        monkeypatch.setenv(RECONCILE_COMPLETION_TOKENS_ENV, "abc")
        client = _RecordingClient(_VERDICT)
        _enable_reconcile(monkeypatch, client)
        assert save_memory(_NEAR).startswith("Memory saved:")
        assert client.requests == []
        assert temp_registry.knowledge.document_store.count() == 2
        assert _degraded_reasons(temp_registry) == ["model_unavailable"]
        (event,) = temp_registry.operational.event_log.get_events(
            event_type=EventType.RECONCILE_DEGRADED, limit=10
        )
        # Names the variable, so the operator is not sent to the model; never
        # the value.
        assert event.payload["setting"] == RECONCILE_COMPLETION_TOKENS_ENV
        assert "abc" not in json.dumps(event.payload)

    def test_a_model_caused_fallback_names_no_setting(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        save_memory(_BASE)
        _enable_reconcile(monkeypatch, _RecordingClient("{", stop_reason="max_tokens"))
        save_memory(_NEAR)
        (event,) = temp_registry.operational.event_log.get_events(
            event_type=EventType.RECONCILE_DEGRADED, limit=10
        )
        assert "setting" not in event.payload
