"""Tests for build_save_memory_extractor — the save_memory pipeline factory."""

from __future__ import annotations

from pathlib import Path

from trellis.extract.alias_match import AliasMatchExtractor
from trellis.extract.base import ExtractorTier
from trellis.extract.context import ExtractionContext
from trellis.extract.hybrid import HybridJSONExtractor
from trellis.extract.llm import LLMExtractor
from trellis.extract.prompts.extraction import MEMORY_EXTRACTION_V1
from trellis.extract.save_memory import build_save_memory_extractor
from trellis.llm.types import LLMResponse, Message, TokenUsage


class _FakeLLMClient:
    """Minimal LLMClient stub that returns a preconfigured response."""

    def __init__(self, response_text: str = '{"entities": [], "edges": []}') -> None:
        self.response_text = response_text
        self.calls: list[dict] = []

    async def generate(
        self,
        *,
        messages: list[Message],
        temperature: float = 0.3,
        max_tokens: int = 500,
        model: str | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "model": model,
            }
        )
        return LLMResponse(
            content=self.response_text,
            model=model,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )


def _resolver(mapping: dict[str, list[str]]):
    def lookup(alias: str) -> list[str]:
        return list(mapping.get(alias, []))

    return lookup


class TestFactoryStructure:
    def test_returns_hybrid_with_alias_and_llm_stages(self) -> None:
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
        )
        assert isinstance(ext, HybridJSONExtractor)
        assert ext.tier == ExtractorTier.HYBRID
        assert ext.supported_sources == ["save_memory"]
        assert ext.name == "save_memory"

    def test_inner_deterministic_is_alias_match(self) -> None:
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
        )
        assert isinstance(ext._deterministic, AliasMatchExtractor)
        assert ext._deterministic.tier == ExtractorTier.DETERMINISTIC
        assert ext._deterministic.supported_sources == ["save_memory"]

    def test_inner_llm_uses_memory_prompt(self) -> None:
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
        )
        assert isinstance(ext._llm, LLMExtractor)
        assert ext._llm._prompt is MEMORY_EXTRACTION_V1
        assert ext._llm.tier == ExtractorTier.LLM
        assert ext._llm.supported_sources == ["save_memory"]

    def test_custom_name_and_version(self) -> None:
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
            name="custom_memory",
            version="9.9",
        )
        assert ext.name == "custom_memory"
        assert ext.version == "9.9"

    def test_model_and_max_tokens_passed_to_llm(self) -> None:
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
            model="fast-tiny",
            max_tokens=123,
        )
        assert ext._llm._model == "fast-tiny"
        assert ext._llm._max_tokens == 123

    def test_default_cap_is_shared_with_the_ingest_hook(self) -> None:
        # A 400 cap truncated a complete Claude reply (~420 tokens) into a
        # JSON parse failure that wrote nothing; both paths read one constant.
        from trellis.extract import memory_ingest_hook
        from trellis.extract.save_memory import (
            MEMORY_EXTRACT_MAX_TOKENS,
        )

        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}), llm_client=_FakeLLMClient()
        )
        assert ext._llm._max_tokens == MEMORY_EXTRACT_MAX_TOKENS == 1000
        assert memory_ingest_hook._MAX_EXTRACT_TOKENS == MEMORY_EXTRACT_MAX_TOKENS


class TestEndToEnd:
    async def test_fully_resolved_skips_llm(self) -> None:
        """All mentions resolve → deterministic wins, LLM never called.

        DELIBERATE, and load-bearing now that the resolver actually
        resolves: before, no mention ever matched, so this branch was dead
        and every save_memory paid for an LLM call. The accepted cost is
        that free-text entities in a memory whose mentions *all* resolve
        ("@alice found it in the payments-worker retry loop") are not
        mined — ``payments-worker`` never becomes a node. Firing the LLM
        anyway would make every extraction-enabled save_memory an
        unconditional LLM call, which is a per-operator cost decision, not
        a default. Any unresolved mention still routes to the LLM, which
        is the case that matters for a name the graph has not seen.
        """
        llm = _FakeLLMClient()
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({"alice": ["ent-alice"]}),
            llm_client=llm,
        )
        result = await ext.extract(
            {"doc_id": "mem-1", "text": "status from @alice"},
            context=ExtractionContext(allow_llm_fallback=True),
        )
        assert llm.calls == []
        assert len(result.edges) == 1
        assert result.edges[0].source_id == "mem-1"
        assert result.edges[0].target_id == "ent-alice"
        assert result.edges[0].edge_kind == "mentions"
        assert result.llm_calls == 0
        # Provenance names the composite
        assert result.extractor_used.startswith("hybrid(alias_match+llm_memory)")

    async def test_partial_match_fires_llm_with_residue(self) -> None:
        """Unresolved mention → LLM stage sees the residue."""
        llm = _FakeLLMClient(
            response_text=(
                '{"entities": ['
                '{"entity_type":"person","name":"Ghost","confidence":0.9}'
                '], "edges": []}'
            )
        )
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({"alice": ["ent-alice"]}),
            llm_client=llm,
        )
        result = await ext.extract(
            {"doc_id": "mem-1", "text": "@alice pinged @ghost"},
            context=ExtractionContext(allow_llm_fallback=True),
        )
        assert len(llm.calls) == 1
        # Hybrid merges edges (from alias) + entities (from LLM), on top of
        # the document node AliasMatch emits to anchor its edge.
        assert {e.target_id for e in result.edges} == {"ent-alice"}
        assert {e.name for e in result.entities} == {"Ghost", "@alice pinged @ghost"}
        assert result.llm_calls == 1

    async def test_no_context_skips_llm_stage(self) -> None:
        """Without explicit opt-in, the LLM stage never fires."""
        llm = _FakeLLMClient()
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=llm,
        )
        result = await ext.extract(
            {"doc_id": "mem-1", "text": "untagged text"},
            # no context → LLM gate blocks
        )
        assert llm.calls == []
        assert result.llm_calls == 0


class TestGovernedWritePath:
    """The whole pipeline, end to end, against a real registry.

    Nothing used to route AliasMatch's output through the executor, which
    is how a ``mentions`` edge that the FK pre-flight rejects on every
    single memory went unnoticed: ``BatchStrategy.CONTINUE_ON_ERROR``
    keeps going and both callers wrap the pass in ``except Exception``,
    so a total write failure looked exactly like success.
    """

    def _registry(self, tmp_path: Path):
        from trellis.stores.registry import StoreRegistry

        stores = tmp_path / "stores"
        stores.mkdir()
        return StoreRegistry(stores_dir=stores)

    async def test_resolved_mention_lands_a_mentions_edge(self, tmp_path: Path) -> None:
        from trellis.extract.commands import result_to_batch
        from trellis.extract.entity_resolution import build_name_alias_resolver
        from trellis.mutate import build_curate_executor
        from trellis.mutate.commands import CommandStatus

        registry = self._registry(tmp_path)
        graph = registry.knowledge.graph_store
        graph.upsert_node(
            node_id="ent-alice", node_type="person", properties={"name": "Alice"}
        )

        ext = AliasMatchExtractor(alias_resolver=build_name_alias_resolver(graph))
        result = await ext.extract(
            {"doc_id": "mem-1", "text": "shipped it with @Alice"},
            source_hint="save_memory",
        )
        results = build_curate_executor(registry, clearance="restricted").execute_batch(
            result_to_batch(result, requested_by="mcp:save_memory")
        )

        assert [r.status for r in results] == [
            CommandStatus.SUCCESS,
            CommandStatus.SUCCESS,
        ]
        edges = graph.get_edges("ent-alice")
        assert [(e["source_id"], e["edge_type"]) for e in edges] == [
            ("mem-1", "mentions")
        ]
        # ...and the document is reachable from the entity as a real node.
        doc_node = graph.get_node("mem-1")
        assert doc_node is not None
        assert doc_node["node_type"] == "CreativeWork"


class TestEventLogWiring:
    """#1424: the factory hands its event log to the LLM stage."""

    def test_event_log_reaches_the_llm_stage(self) -> None:
        from unittest.mock import MagicMock

        event_log = MagicMock()
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(),
            event_log=event_log,
        )
        assert isinstance(ext._llm, LLMExtractor)
        assert ext._llm._event_log is event_log

    def test_a_raising_emit_keeps_the_typed_failure(self) -> None:
        """A broken event log must not replace the extractor's own failure.

        The hook catches whatever escapes, so the save survives either way;
        what the helper's wrap protects is the ``ExtractionFailureError`` the
        extractor's callers (the eval harness among them) classify by kind.
        """
        import asyncio
        from unittest.mock import MagicMock

        import pytest

        from trellis.extract.telemetry import ExtractionFailureError

        event_log = MagicMock()
        event_log.emit.side_effect = RuntimeError("event log down")
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(response_text='{"entities": [{"na'),
            event_log=event_log,
        )
        with pytest.raises(ExtractionFailureError) as info:
            asyncio.run(
                ext.extract(
                    {"doc_id": "doc-x", "text": "a note"},
                    source_hint="save_memory",
                    context=ExtractionContext(allow_llm_fallback=True),
                )
            )
        assert info.value.failure_kind == "parse_error"
        assert event_log.emit.called


class TestValidationFailureNamesTheDocument:
    """#1424: the validation-error site stamps ``document_id`` as well."""

    def test_validation_error_carries_document_id(self, tmp_path: Path) -> None:
        import asyncio
        from unittest.mock import patch

        import pytest
        from pydantic import ValidationError

        from trellis.extract.telemetry import (
            ExtractionFailureError,
            reset_extraction_failure_state,
        )
        from trellis.stores.base.event_log import EventType
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        reset_extraction_failure_state()
        log = SQLiteEventLog(tmp_path / "events.db")
        ext = build_save_memory_extractor(
            alias_resolver=_resolver({}),
            llm_client=_FakeLLMClient(response_text='{"entities": [], "edges": []}'),
            event_log=log,
        )
        invalid = ValidationError.from_exception_data(
            "EntityDraft",
            [{"type": "string_type", "loc": ("name",), "input": 42}],
        )
        with (
            patch("trellis.extract.llm._to_drafts", side_effect=invalid),
            pytest.raises(ExtractionFailureError) as info,
        ):
            asyncio.run(
                ext.extract(
                    {"doc_id": "doc-v", "text": "a note"},
                    source_hint="save_memory",
                    context=ExtractionContext(allow_llm_fallback=True),
                )
            )
        reset_extraction_failure_state()

        assert info.value.failure_kind == "validation_error"
        (event,) = log.get_events(event_type=EventType.EXTRACTION_FAILED)
        assert event.payload["failure_kind"] == "validation_error"
        assert event.payload["document_id"] == "doc-v"
        log.close()
