"""#1439: an extraction LLM call that raises writes an ``extraction.failed`` row.

Before, ``LLMExtractor`` let the client's exception escape with no row, and
``run_memory_extraction`` logged and returned ``(0, 0)``: the memory was stored
with nothing extracted and ``analyze health`` could not see it. The row is
kind ``model_error``, names the document, and carries the exception class but
never its message, which can quote the request.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trellis.extract.llm import LLMExtractor
from trellis.extract.memory_ingest_hook import (
    MEMORY_EXTRACTION_FLAG,
    build_memory_extractor,
    run_memory_extraction,
)
from trellis.extract.telemetry import reset_extraction_failure_state
from trellis.llm.types import LLMResponse
from trellis.ops.memory_extraction_health import summarize_memory_extraction
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

#: Text the raised error quotes; it must never reach the row.
_LEAKY = "upstream said: Zorvath Quellmire owes 40"


class _RaisingLLM:
    """A client whose call raises, the way a timeout or a 5xx does."""

    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        raise TimeoutError(_LEAKY)


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    return StoreRegistry(stores_dir=stores)


@pytest.fixture(autouse=True)
def _unsampled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    reset_extraction_failure_state()
    yield
    reset_extraction_failure_state()


def _install(registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch) -> _RaisingLLM:
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    llm = _RaisingLLM()
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
    return llm


def _failures(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.EXTRACTION_FAILED
    )


def _assert_one_model_error(registry: StoreRegistry, doc_id: str) -> None:
    (event,) = _failures(registry)
    payload = event.payload
    assert payload["failure_kind"] == "model_error"
    assert payload["source_hint"] == "save_memory"
    assert payload["extractor_tier"] == "llm"
    assert payload["document_id"] == doc_id
    assert payload["error_class"] == "TimeoutError"
    assert payload["prompt_hash"]
    assert payload["source_excerpt_hash"]
    assert "Zorvath" not in repr(payload)
    assert "Quellmire" not in repr(payload)


class TestTheExtractor:
    async def test_the_call_s_own_exception_propagates_after_the_row(
        self, registry: StoreRegistry
    ) -> None:
        extractor = LLMExtractor(
            llm_client=_RaisingLLM(), event_log=registry.operational.event_log
        )

        with pytest.raises(TimeoutError):
            await extractor.extract({"doc_id": "doc-x", "text": "a note"})

        (event,) = _failures(registry)
        assert event.payload["failure_kind"] == "model_error"
        assert event.payload["document_id"] == "doc-x"
        assert event.payload["error_excerpt"] == (
            "the LLM call raised (input length 6)"
        )

    async def test_a_broken_telemetry_step_never_replaces_the_error(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis.extract import llm as llm_mod

        def _boom(*args: Any, **kwargs: Any) -> str:
            msg = "hash broke"
            raise RuntimeError(msg)

        # A fault before the emit (the prompt hash), not only inside it.
        monkeypatch.setattr(llm_mod, "_prompt_hash", _boom)
        extractor = LLMExtractor(
            llm_client=_RaisingLLM(), event_log=registry.operational.event_log
        )

        with pytest.raises(TimeoutError):
            await extractor.extract({"doc_id": "doc-x", "text": "a note"})
        assert _failures(registry) == []


class TestTheHook:
    def test_a_raised_call_writes_one_row_and_counts_as_lost(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(registry, monkeypatch)
        extractor = build_memory_extractor(registry, opt_in=True)

        assert run_memory_extraction(
            registry, extractor, "doc-raise", "A short note.", requested_by="test"
        ) == (0, 0)

        _assert_one_model_error(registry, "doc-raise")
        report = summarize_memory_extraction(registry.operational.event_log, days=7)
        assert report.lost_extractions == 1
        assert report.lost_by_kind == {"model_error": 1}
        assert report.lost_document_ids == ["doc-raise"]

    def test_a_raising_event_log_never_fails_the_pass(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _install(registry, monkeypatch)
        extractor = build_memory_extractor(registry, opt_in=True)

        def _boom(*args: Any, **kwargs: Any) -> Any:
            msg = "event log down"
            raise OSError(msg)

        monkeypatch.setattr(registry.operational.event_log, "emit", _boom)

        assert run_memory_extraction(
            registry, extractor, "doc-raise", "A short note.", requested_by="test"
        ) == (0, 0)


class TestEveryCaller:
    """The three save paths that call ``run_memory_extraction``."""

    def test_ingest_corpus(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from trellis.ingest_corpus.sync import sync_corpus

        llm = _install(registry, monkeypatch)
        root = tmp_path / "notes"
        root.mkdir()
        (root / "note.md").write_text("The Brisket Valve was replaced.\n")

        report = sync_corpus(registry, root, source_system="synthetic", extract=True)

        assert report.counts()["ingested"] == 1
        assert llm.calls == 1
        (stored,) = registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED
        )
        _assert_one_model_error(registry, stored.entity_id)

    def test_ingest_conversations(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from trellis.ingest_corpus.conversations import (
            conversation_doc_id,
            sync_conversations,
        )

        llm = _install(registry, monkeypatch)
        export = tmp_path / "conversations.json"
        export.write_text(
            json.dumps(
                [
                    {
                        "uuid": "conv-9",
                        "name": "Valves",
                        "chat_messages": [
                            {"sender": "human", "text": "Which valve fits?"},
                            {"sender": "assistant", "text": "The Brisket Valve."},
                        ],
                    }
                ]
            )
        )

        report = sync_conversations(
            registry, export, source_system="synthetic", extract=True
        )

        assert report.counts()["ingested"] == 1
        assert llm.calls == 1
        _assert_one_model_error(registry, conversation_doc_id("synthetic", "conv-9"))
