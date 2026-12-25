"""The memory-extraction completion budget and the cut-off failure kind (#1419).

Two things are pinned here:

* ``TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS`` reaches the request the
  model is actually sent on the ingest hook, and with the knob unset that
  request is the one the pre-knob call sent (byte-identical defaults).
* ``LLMExtractor`` reports ``max_tokens_reached`` for an unparseable reply
  only when the client's stop reason says the reply was cut off at the cap,
  and never from the reply's length.

The MCP ``save_memory`` path is pinned beside the reconcile judge in
``tests/unit/mcp/test_completion_budget.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from trellis.core.write_config import MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV
from trellis.extract.context import ExtractionContext
from trellis.extract.llm import LLMExtractor
from trellis.extract.memory_ingest_hook import (
    MEMORY_EXTRACTION_FLAG,
    build_memory_extractor,
)
from trellis.extract.save_memory import build_save_memory_extractor
from trellis.extract.telemetry import (
    ExtractionFailureError,
    reset_extraction_failure_state,
)
from trellis.llm.types import LLMResponse, Message, TokenUsage
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis.stores.sqlite.event_log import SQLiteEventLog

_EMPTY_REPLY = '{"entities": [], "edges": []}'
#: Residue the alias stage cannot resolve, so the LLM stage always runs.
_INPUT = {"doc_id": "mem-1", "text": "@nobody-known filed the quarterly ledger"}


class _RecordingClient:
    """An ``LLMClient`` that records every request it receives."""

    def __init__(
        self, content: str = _EMPTY_REPLY, stop_reason: str | None = None
    ) -> None:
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
            content=self.content,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            stop_reason=self.stop_reason,
        )


async def _run(extractor: Any) -> None:
    await extractor.extract(
        dict(_INPUT), context=ExtractionContext(allow_llm_fallback=True)
    )


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


def _hook_extractor(
    registry: StoreRegistry,
    monkeypatch: pytest.MonkeyPatch,
    client: _RecordingClient,
) -> Any:
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    monkeypatch.setattr(registry, "build_llm_client", lambda **_kw: client)
    return build_memory_extractor(registry, opt_in=True)


class TestIngestHookBudget:
    async def test_the_knob_reaches_the_request_sent(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, "4096")
        client = _RecordingClient()
        extractor = _hook_extractor(registry, monkeypatch, client)
        assert extractor is not None
        await _run(extractor)
        assert [r["max_tokens"] for r in client.requests] == [4096]

    async def test_unset_sends_the_pre_knob_request_byte_for_byte(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, raising=False)
        client = _RecordingClient()
        await _run(_hook_extractor(registry, monkeypatch, client))

        # The pre-knob call site passed no ``max_tokens`` at all.
        baseline = _RecordingClient()
        await _run(
            build_save_memory_extractor(
                alias_resolver=lambda _alias: [], llm_client=baseline
            )
        )
        assert client.requests == baseline.requests
        assert client.requests[0]["max_tokens"] == 1000

    def test_an_invalid_budget_skips_extraction_and_says_why(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV, "0")
        client = _RecordingClient()
        with capture_logs() as logs:
            assert _hook_extractor(registry, monkeypatch, client) is None
        assert "memory_extractor_build_failed" in [e["event"] for e in logs]
        assert client.requests == []


@pytest.fixture
def event_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Any]:
    reset_extraction_failure_state()
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    log = SQLiteEventLog(tmp_path / "events.db")
    yield log
    log.close()
    reset_extraction_failure_state()


def _failure_kinds(log: Any) -> list[str]:
    return [
        e.payload["failure_kind"]
        for e in log.get_events(event_type=EventType.EXTRACTION_FAILED)
    ]


async def _failure_kind(log: Any, client: _RecordingClient) -> str:
    extractor = LLMExtractor(llm_client=client, event_log=log, max_tokens=50)
    with pytest.raises(ExtractionFailureError) as excinfo:
        await extractor.extract("the quarterly ledger was filed")
    assert _failure_kinds(log) == [excinfo.value.failure_kind]
    return excinfo.value.failure_kind


class TestCutOffFailureKind:
    async def test_an_unparseable_reply_stopped_at_the_cap_is_max_tokens_reached(
        self, event_log: Any
    ) -> None:
        client = _RecordingClient(
            content='{"entities": [{"na', stop_reason="max_tokens"
        )
        assert await _failure_kind(event_log, client) == "max_tokens_reached"

    @pytest.mark.parametrize("stop_reason", [None, "end_turn", "stop"])
    async def test_any_other_stop_reason_stays_a_parse_error(
        self, event_log: Any, stop_reason: str | None
    ) -> None:
        client = _RecordingClient(content="not json at all", stop_reason=stop_reason)
        assert await _failure_kind(event_log, client) == "parse_error"

    async def test_length_never_decides(self, event_log: Any) -> None:
        """A long unparseable reply with no stop reason is not a cut-off."""
        client = _RecordingClient(content="x" * 10_000, stop_reason=None)
        assert await _failure_kind(event_log, client) == "parse_error"

    async def test_a_cut_off_reply_that_parses_is_not_a_failure(
        self, event_log: Any
    ) -> None:
        client = _RecordingClient(content=_EMPTY_REPLY, stop_reason="max_tokens")
        extractor = LLMExtractor(llm_client=client, event_log=event_log)
        await extractor.extract("the quarterly ledger was filed")
        assert _failure_kinds(event_log) == []

    async def test_a_cut_off_reply_that_fails_validation_stays_validation_error(
        self, event_log: Any
    ) -> None:
        client = _RecordingClient(content=_EMPTY_REPLY, stop_reason="max_tokens")
        validation_exc = ValidationError.from_exception_data(
            "EntityDraft", [{"type": "string_type", "loc": ("name",), "input": 42}]
        )
        with patch("trellis.extract.llm._to_drafts", side_effect=validation_exc):
            assert await _failure_kind(event_log, client) == "validation_error"

    async def test_the_failure_log_line_names_the_kind_and_the_budget(
        self, event_log: Any
    ) -> None:
        client = _RecordingClient(content="{", stop_reason="max_tokens")
        with capture_logs() as logs:
            await _failure_kind(event_log, client)
        (line,) = [e for e in logs if e["event"] == "llm_extractor_parse_failed"]
        assert line["failure_kind"] == "max_tokens_reached"
        assert line["max_tokens"] == 50
