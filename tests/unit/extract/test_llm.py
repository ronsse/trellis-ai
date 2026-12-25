"""Tests for LLMExtractor — tier=LLM JSON extraction."""

from __future__ import annotations

import json

import pytest

from trellis.extract.base import ExtractorTier
from trellis.extract.context import ExtractionContext
from trellis.extract.llm import LLMExtractor
from trellis.llm.types import LLMResponse, Message, TokenUsage
from trellis.schemas.enums import NodeRole


class FakeLLMClient:
    """Programmable fake implementing the :class:`LLMClient` protocol.

    Records calls for assertions and returns a preconfigured
    ``LLMResponse``.  ``response_text`` may be overridden per-call via
    ``next_response``.
    """

    def __init__(
        self,
        response_text: str = '{"entities": [], "edges": []}',
        usage: TokenUsage | None = None,
        model: str = "fake-model",
    ) -> None:
        self.response_text = response_text
        self.usage = usage
        self.model = model
        self.calls: list[dict] = []
        self.next_response: str | None = None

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
        text = (
            self.next_response if self.next_response is not None else self.response_text
        )
        self.next_response = None
        return LLMResponse(content=text, model=model or self.model, usage=self.usage)


# ---------------------------------------------------------------------------
# Contract / config
# ---------------------------------------------------------------------------


class TestExtractorContract:
    async def test_tier_and_defaults(self) -> None:
        ext = LLMExtractor(llm_client=FakeLLMClient())
        assert ext.tier == ExtractorTier.LLM
        assert ext.name == "llm_extractor"
        assert ext.supported_sources == []
        assert ext.version == "0.1.0"

    async def test_custom_config(self) -> None:
        ext = LLMExtractor(
            "custom",
            llm_client=FakeLLMClient(),
            entity_type_hints=["person"],
            edge_kind_hints=["owns"],
            model="gpt-x",
            temperature=0.1,
            max_tokens=500,
            supported_sources=["free-text"],
            version="2.0",
        )
        assert ext.name == "custom"
        assert ext.supported_sources == ["free-text"]
        assert ext.version == "2.0"


# ---------------------------------------------------------------------------
# Happy paths
# ---------------------------------------------------------------------------


class TestHappyPath:
    async def test_parses_clean_json(self) -> None:
        payload = {
            "entities": [
                {
                    "entity_id": "alice",
                    "entity_type": "person",
                    "name": "Alice",
                    "properties": {"team": "platform"},
                    "confidence": 0.9,
                },
                {
                    "entity_id": None,
                    "entity_type": "pipeline",
                    "name": "orders",
                    "confidence": 0.7,
                },
            ],
            "edges": [
                {
                    "source_id": "alice",
                    "target_id": "orders",
                    "edge_kind": "deployed",
                    "confidence": 0.8,
                }
            ],
        }
        fake = FakeLLMClient(
            response_text=json.dumps(payload),
            usage=TokenUsage(prompt_tokens=100, completion_tokens=50, total_tokens=150),
        )
        ext = LLMExtractor(llm_client=fake)

        result = await ext.extract("Alice deployed orders pipeline")

        assert len(result.entities) == 2
        assert result.entities[0].entity_id == "alice"
        assert result.entities[0].name == "Alice"
        # ADR Phase 1: legacy ``entity_type="person"`` is canonicalised
        # to ``Person`` and stamped with the schema_alignment URI.
        assert result.entities[0].entity_type == "Person"
        assert result.entities[0].properties == {
            "team": "platform",
            "schema_alignment": "schema.org/Person",
        }
        assert result.entities[0].node_role == NodeRole.SEMANTIC
        # Open-string types (``"pipeline"``) pass through unchanged.
        assert result.entities[1].entity_type == "pipeline"
        assert result.entities[1].properties == {}
        assert result.entities[1].entity_id is None  # null in JSON → None
        assert len(result.edges) == 1
        # Open-string edge kind is preserved verbatim — no canonical alias
        # exists for ``"deployed"``.
        assert result.edges[0].edge_kind == "deployed"
        assert result.edges[0].properties == {}
        assert result.llm_calls == 1
        assert result.tokens_used == 150
        assert 0.7 <= result.overall_confidence <= 0.9
        assert result.unparsed_residue is None
        assert len(result.judged_drafts) == 1
        judged = result.judged_drafts[0]
        assert judged.entity_type == "pipeline"
        assert judged.name == "orders"
        assert judged.confidence == 0.7
        assert judged.model_id == "fake-model"
        assert judged.input_hash
        assert judged.input_length == len("Alice deployed orders pipeline")

    async def test_prebound_entities_are_not_judged_drafts(self) -> None:
        payload = {
            "entities": [
                {
                    "entity_id": "person:alice",
                    "entity_type": "Person",
                    "name": "Alice",
                    "confidence": 0.9,
                }
            ],
            "edges": [],
        }
        result = await LLMExtractor(
            llm_client=FakeLLMClient(response_text=json.dumps(payload))
        ).extract("Alice")

        assert result.judged_drafts == []

    async def test_missing_model_identity_emits_failure_without_judged_rows(
        self, tmp_path, monkeypatch
    ) -> None:
        from trellis.stores.base.event_log import EventType
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        class ModelLessLLM(FakeLLMClient):
            async def generate(self, **kwargs) -> LLMResponse:
                return LLMResponse(
                    content=(
                        '{"entities": [{"entity_type": "Person", "name": "Bob", '
                        '"confidence": 0.8}], "edges": []}'
                    ),
                    model=None,
                )

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        log = SQLiteEventLog(tmp_path / "events.db")
        result = await LLMExtractor(
            llm_client=ModelLessLLM(),
            event_log=log,
        ).extract("Bob")

        assert result.entities[0].name == "Bob"
        assert result.judged_drafts == []
        events = log.get_events(event_type=EventType.EXTRACTION_FAILED)
        assert len(events) == 1
        assert events[0].payload["failure_kind"] == "model_identity_missing"
        log.close()

    async def test_an_event_log_answering_none_keeps_the_entities(self) -> None:
        """#1424: telemetry on a pass that goes on to write cannot cost it."""
        from unittest.mock import MagicMock

        class ModelLessLLM(FakeLLMClient):
            async def generate(self, **kwargs) -> LLMResponse:
                return LLMResponse(
                    content=(
                        '{"entities": [{"entity_type": "Person", "name": "Bob", '
                        '"confidence": 0.8}], "edges": []}'
                    ),
                    model=None,
                )

        log = MagicMock()
        log.emit.return_value = None
        result = await LLMExtractor(
            llm_client=ModelLessLLM(),
            event_log=log,
        ).extract("Bob")

        assert [entity.name for entity in result.entities] == ["Bob"]
        assert log.emit.call_count == 1

    async def test_usage_absent_tokens_zero(self) -> None:
        fake = FakeLLMClient(
            response_text=(
                '{"entities": [{"entity_type": "x", "name": "y", '
                '"confidence": 0.8}], "edges": []}'
            ),
            usage=None,
        )
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("text")
        assert result.tokens_used == 0
        assert result.llm_calls == 1

    async def test_passes_model_and_params_to_llm(self) -> None:
        fake = FakeLLMClient()
        ext = LLMExtractor(
            llm_client=fake,
            model="gpt-5",
            temperature=0.05,
            max_tokens=777,
        )
        await ext.extract("hi")
        call = fake.calls[0]
        assert call["model"] == "gpt-5"
        assert call["temperature"] == 0.05
        assert call["max_tokens"] == 777

    async def test_prompt_receives_hints_and_domain(self) -> None:
        fake = FakeLLMClient()
        ext = LLMExtractor(
            llm_client=fake,
            entity_type_hints=["person", "system"],
            edge_kind_hints=["owns"],
        )
        await ext.extract(
            "text",
            context=ExtractionContext(
                allow_llm_fallback=True,
                domain="data_eng",
                source_system="dbt",
            ),
        )
        user_msg = fake.calls[0]["messages"][1].content
        assert "Prefer these entity types: person, system" in user_msg
        assert "Prefer these edge kinds: owns" in user_msg
        assert "Domain: data_eng" in user_msg
        assert "Source system: dbt" in user_msg


# ---------------------------------------------------------------------------
# Tolerant JSON parsing
# ---------------------------------------------------------------------------


class TestJsonTolerance:
    async def test_strips_code_fences(self) -> None:
        fake = FakeLLMClient(
            response_text=(
                "```json\n"
                '{"entities": [{"entity_type":"p","name":"A","confidence":0.9}], '
                '"edges": []}\n'
                "```"
            )
        )
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert len(result.entities) == 1
        assert result.entities[0].name == "A"

    async def test_strips_bare_code_fences(self) -> None:
        fake = FakeLLMClient(response_text='```\n{"entities": [], "edges": []}\n```')
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert result.entities == []
        assert result.unparsed_residue is None or result.unparsed_residue == "x"
        # Parse succeeded even though no drafts were produced — confidence reflects that
        assert result.overall_confidence == 0.0

    async def test_recovers_from_prose_wrapper(self) -> None:
        """Some LLMs emit prose around the JSON despite instructions."""
        fake = FakeLLMClient(
            response_text=(
                "Sure, here's the JSON:\n"
                '{"entities": [{"entity_type":"p","name":"B","confidence":0.8}], '
                '"edges": []}\n'
                "Let me know if you need more."
            )
        )
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert len(result.entities) == 1
        assert result.entities[0].name == "B"

    async def test_bare_array_lifted_to_entities(self) -> None:
        fake = FakeLLMClient(
            response_text='[{"entity_type":"p","name":"C","confidence":0.9}]'
        )
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert len(result.entities) == 1
        assert result.entities[0].name == "C"

    async def test_malformed_json_raises_extraction_failure(self) -> None:
        """ADR-extraction-failure-telemetry: parse errors emit + raise,
        no silent ``return []`` masking the failure from analytics."""
        from trellis.extract.telemetry import ExtractionFailureError

        fake = FakeLLMClient(response_text="not json at all")
        ext = LLMExtractor(llm_client=fake)
        with pytest.raises(ExtractionFailureError) as excinfo:
            await ext.extract("x")
        assert excinfo.value.failure_kind == "parse_error"
        assert excinfo.value.extractor_id == "LLMExtractor"

    async def test_empty_response_raises_extraction_failure(self) -> None:
        """Empty / whitespace-only LLM responses are parse_error failures."""
        from trellis.extract.telemetry import ExtractionFailureError

        fake = FakeLLMClient(response_text="")
        ext = LLMExtractor(llm_client=fake)
        with pytest.raises(ExtractionFailureError) as excinfo:
            await ext.extract("x")
        assert excinfo.value.failure_kind == "parse_error"


# ---------------------------------------------------------------------------
# Robustness against bad LLM output
# ---------------------------------------------------------------------------


class TestDraftRobustness:
    async def test_skips_entity_without_name(self) -> None:
        payload = {
            "entities": [
                {"entity_type": "p", "name": "Good", "confidence": 0.9},
                {"entity_type": "p"},  # missing name
                {"name": "no-type", "confidence": 0.9},  # missing type
                {"entity_type": "p", "name": "", "confidence": 0.9},  # blank name
            ],
            "edges": [],
        }
        fake = FakeLLMClient(response_text=json.dumps(payload))
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert len(result.entities) == 1
        assert result.entities[0].name == "Good"

    async def test_skips_edge_with_missing_fields(self) -> None:
        payload = {
            "entities": [
                {"entity_type": "p", "name": "A", "confidence": 0.9},
                {"entity_type": "p", "name": "B", "confidence": 0.9},
            ],
            "edges": [
                {
                    "source_id": "A",
                    "target_id": "B",
                    "edge_kind": "e",
                    "confidence": 0.9,
                },
                {"source_id": "A", "target_id": "B"},  # no edge_kind
                {"source_id": "", "target_id": "B", "edge_kind": "e"},  # blank source
            ],
        }
        fake = FakeLLMClient(response_text=json.dumps(payload))
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert len(result.edges) == 1

    async def test_confidence_out_of_range_clamped(self) -> None:
        payload = {
            "entities": [
                {"entity_type": "p", "name": "X", "confidence": 1.5},
                {"entity_type": "p", "name": "Y", "confidence": -0.3},
                {"entity_type": "p", "name": "Z", "confidence": "not-a-number"},
            ],
            "edges": [],
        }
        fake = FakeLLMClient(response_text=json.dumps(payload))
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        confs = [e.confidence for e in result.entities]
        assert confs == [1.0, 0.0, 0.5]  # clamped / defaulted

    async def test_a_boolean_confidence_reads_as_a_number(self) -> None:
        # bool is an int subclass, and ``coerce_finite_float`` sets no bool
        # policy: the extractor reads true as 1.0 and false as 0.0, as it did
        # before the helper.
        payload = {
            "entities": [
                {"entity_type": "p", "name": "X", "confidence": True},
                {"entity_type": "p", "name": "Y", "confidence": False},
            ],
            "edges": [],
        }
        fake = FakeLLMClient(response_text=json.dumps(payload))
        result = await LLMExtractor(llm_client=fake).extract("x")
        assert [e.confidence for e in result.entities] == [1.0, 0.0]

    async def test_properties_not_dict_defaulted(self) -> None:
        payload = {
            "entities": [
                {
                    "entity_type": "p",
                    "name": "X",
                    "properties": "not-a-dict",
                    "confidence": 0.9,
                }
            ],
            "edges": [],
        }
        fake = FakeLLMClient(response_text=json.dumps(payload))
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert result.entities[0].properties == {}

    async def test_entities_not_list_treated_as_empty(self) -> None:
        payload = {"entities": "oops", "edges": "oops"}
        fake = FakeLLMClient(response_text=json.dumps(payload))
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract("x")
        assert result.entities == []
        assert result.edges == []


# ---------------------------------------------------------------------------
# Budget + context
# ---------------------------------------------------------------------------


class TestBudget:
    async def test_zero_budget_short_circuits(self) -> None:
        fake = FakeLLMClient()
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract(
            "some text",
            context=ExtractionContext(allow_llm_fallback=True, max_llm_calls=0),
        )
        assert fake.calls == []  # no LLM call
        assert result.llm_calls == 0
        assert result.tokens_used == 0
        assert result.overall_confidence == 0.0
        assert result.unparsed_residue == "some text"


# ---------------------------------------------------------------------------
# Input shape handling
# ---------------------------------------------------------------------------


class TestInputShapes:
    async def test_dict_input(self) -> None:
        fake = FakeLLMClient(
            response_text=(
                '{"entities": [{"entity_type":"p","name":"A",'
                '"confidence":0.9}], "edges": []}'
            )
        )
        ext = LLMExtractor(llm_client=fake)
        result = await ext.extract({"doc_id": "mem-1", "text": "hi"})
        user_msg = fake.calls[0]["messages"][1].content
        assert "hi" in user_msg
        assert len(result.entities) == 1

    async def test_rejects_non_str_text(self) -> None:
        ext = LLMExtractor(llm_client=FakeLLMClient())
        with pytest.raises(TypeError, match="'text' field"):
            await ext.extract({"text": 42})

    async def test_rejects_non_str_doc_id(self) -> None:
        ext = LLMExtractor(llm_client=FakeLLMClient())
        with pytest.raises(TypeError, match="'doc_id' must be"):
            await ext.extract({"text": "x", "doc_id": 42})

    async def test_rejects_invalid_type(self) -> None:
        ext = LLMExtractor(llm_client=FakeLLMClient())
        with pytest.raises(TypeError, match="str or dict"):
            await ext.extract(123)


# ---------------------------------------------------------------------------
# Result metadata
# ---------------------------------------------------------------------------


class TestResultMetadata:
    async def test_provenance(self) -> None:
        ext = LLMExtractor(
            "custom-llm",
            llm_client=FakeLLMClient(),
            version="2.3.4",
        )
        result = await ext.extract("x", source_hint="free-text")
        assert result.extractor_used == "custom-llm"
        assert result.tier == ExtractorTier.LLM.value
        assert result.provenance.extractor_name == "custom-llm"
        assert result.provenance.extractor_version == "2.3.4"
        assert result.provenance.source_hint == "free-text"
        assert result.provenance.model_id == "fake-model"


# ---------------------------------------------------------------------------
# Phase 1 — EXTRACTION_FAILED telemetry replaces silent parse fallback.
# See docs/design/adr-extraction-failure-telemetry.md
# ---------------------------------------------------------------------------


class TestExtractionFailureTelemetry:
    """Verify the emit-then-raise contract replaces the old silent fallback."""

    async def test_parse_error_emits_event_then_raises(self, tmp_path) -> None:
        from pathlib import Path

        from trellis.extract.telemetry import (
            ExtractionFailureError,
            reset_extraction_failure_state,
        )
        from trellis.stores.base.event_log import EventType
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        reset_extraction_failure_state()
        # Force EXTRACTION_FAILURE_NO_SAMPLE so we get the full event
        # without sampling state interfering across test ordering.
        import os

        os.environ["EXTRACTION_FAILURE_NO_SAMPLE"] = "1"
        try:
            log = SQLiteEventLog(Path(tmp_path) / "events.db")
            fake = FakeLLMClient(response_text="not json at all")
            ext = LLMExtractor(llm_client=fake, event_log=log, model="m-1")
            with pytest.raises(ExtractionFailureError) as excinfo:
                await ext.extract("input text", source_hint="freetext")

            assert excinfo.value.failure_kind == "parse_error"

            events = log.get_events(event_type=EventType.EXTRACTION_FAILED)
            assert len(events) == 1
            payload = events[0].payload
            assert payload["extractor_id"] == "LLMExtractor"
            assert payload["extractor_tier"] == "llm"
            assert payload["failure_kind"] == "parse_error"
            assert payload["source_hint"] == "freetext"
            assert payload["error_class"] == "JSONDecodeError"
            assert isinstance(payload["error_excerpt"], str)
            # Bounded — never exceeds 200 chars (POC directive).
            assert len(payload["error_excerpt"]) <= 200
            assert payload["prompt_hash"]
            assert payload["source_excerpt_hash"]
            log.close()
        finally:
            os.environ.pop("EXTRACTION_FAILURE_NO_SAMPLE", None)
            reset_extraction_failure_state()

    async def test_validation_error_emits_validation_kind(self, tmp_path) -> None:
        from pathlib import Path
        from unittest.mock import patch

        from pydantic import ValidationError

        from trellis.extract.telemetry import (
            ExtractionFailureError,
            reset_extraction_failure_state,
        )
        from trellis.stores.base.event_log import EventType
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        reset_extraction_failure_state()
        import os

        os.environ["EXTRACTION_FAILURE_NO_SAMPLE"] = "1"
        try:
            log = SQLiteEventLog(Path(tmp_path) / "events.db")
            payload = {
                "entities": [
                    {
                        "entity_type": "Person",
                        "name": "Alice",
                        "confidence": 0.9,
                    }
                ],
                "edges": [],
            }
            fake = FakeLLMClient(response_text=json.dumps(payload))
            ext = LLMExtractor(llm_client=fake, event_log=log)

            # Force a ValidationError from _to_drafts by patching the
            # internal helper to raise. This exercises the Pydantic-error
            # branch without trying to coax pydantic into rejecting a
            # valid draft (the extractor's own clamping makes that hard).
            validation_exc = ValidationError.from_exception_data(
                "EntityDraft",
                [
                    {
                        "type": "string_type",
                        "loc": ("name",),
                        "input": 42,
                    }
                ],
            )
            with (
                patch(
                    "trellis.extract.llm._to_drafts",
                    side_effect=validation_exc,
                ),
                pytest.raises(ExtractionFailureError) as excinfo,
            ):
                await ext.extract("input")

            assert excinfo.value.failure_kind == "validation_error"
            events = log.get_events(event_type=EventType.EXTRACTION_FAILED)
            assert len(events) == 1
            assert events[0].payload["failure_kind"] == "validation_error"
            assert events[0].payload["error_class"] == "ValidationError"
            log.close()
        finally:
            os.environ.pop("EXTRACTION_FAILURE_NO_SAMPLE", None)
            reset_extraction_failure_state()

    async def test_dispatcher_catches_failure_and_emits_tier_fallback(
        self, tmp_path
    ) -> None:
        """End-to-end: LLMExtractor under the dispatcher degrades to an
        empty result + emits BOTH EXTRACTION_FAILED (tier_fallback) and
        EXTRACTOR_FALLBACK (empty_result) events."""
        from pathlib import Path

        from trellis.extract.context import ExtractionContext
        from trellis.extract.dispatcher import ExtractionDispatcher
        from trellis.extract.registry import ExtractorRegistry
        from trellis.extract.telemetry import reset_extraction_failure_state
        from trellis.stores.base.event_log import EventType
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        reset_extraction_failure_state()
        import os

        os.environ["EXTRACTION_FAILURE_NO_SAMPLE"] = "1"
        try:
            log = SQLiteEventLog(Path(tmp_path) / "events.db")
            fake = FakeLLMClient(response_text="not json")
            ext = LLMExtractor(
                llm_client=fake,
                event_log=log,
                supported_sources=["free-text"],
            )
            registry = ExtractorRegistry()
            registry.register(ext)
            dispatcher = ExtractionDispatcher(registry, event_log=log)

            result = await dispatcher.dispatch(
                "x",
                source_hint="free-text",
                context=ExtractionContext(allow_llm_fallback=True),
            )

            # Dispatcher returned empty result — POC directive satisfied
            # only because the EXTRACTION_FAILED event captured the
            # original failure.
            assert result.entities == []
            assert result.edges == []
            assert isinstance(result.unparsed_residue, dict)
            assert result.unparsed_residue["extraction_failure"]["failure_kind"] == (
                "parse_error"
            )

            # Two EXTRACTION_FAILED events: the original parse_error
            # from LLMExtractor + the tier_fallback from the dispatcher.
            failed_events = log.get_events(event_type=EventType.EXTRACTION_FAILED)
            kinds = sorted(e.payload["failure_kind"] for e in failed_events)
            assert kinds == ["parse_error", "tier_fallback"]

            # EXTRACTOR_FALLBACK fires for graduation tracking.
            fallback_events = log.get_events(event_type=EventType.EXTRACTOR_FALLBACK)
            assert any(e.payload["reason"] == "empty_result" for e in fallback_events)
            log.close()
        finally:
            os.environ.pop("EXTRACTION_FAILURE_NO_SAMPLE", None)
            reset_extraction_failure_state()


# ---------------------------------------------------------------------------
# Parse-salvage count (#514): the brace-span slice and the bare-list lift both
# rescue a response that is not the requested object. Each rescue is counted,
# so ``extraction.failed`` stops being a floor with nothing above it.
# ---------------------------------------------------------------------------

_SALVAGE_OBJECT = json.dumps(
    {
        "entities": [
            {"entity_type": "p", "name": "SentinelEntityName", "confidence": 0.8},
            {"entity_type": "p", "name": "Second", "confidence": 0.7},
        ],
        # Non-empty so a salvage path that rebuilt or dropped part of the
        # object could not pass the equality test by coincidence.
        "edges": [
            {
                "source_id": "sentinelentityname",
                "target_id": "second",
                "edge_kind": "relates",
                "confidence": 0.6,
            }
        ],
    }
)
_SALVAGE_LIST = json.dumps(
    [{"entity_type": "p", "name": "SentinelEntityName", "confidence": 0.9}]
)
_SALVAGE_SENTINELS = ("SENTINEL_PREFACE", "SentinelEntityName")

#: Mixed shapes, deliberately not a population of one: ``salvaged`` is the
#: expected ``salvage_kind`` (``None`` = must not be counted) and ``failed``
#: whether the response is unrecoverable and must raise + emit
#: ``extraction.failed`` instead.
_EXTRACT_SHAPES = [
    pytest.param(_SALVAGE_OBJECT, None, False, id="clean"),
    pytest.param(f"```json\n{_SALVAGE_OBJECT}\n```", None, False, id="fenced"),
    pytest.param(
        f"SENTINEL_PREFACE here you go: {_SALVAGE_OBJECT} done",
        "brace_span",
        False,
        id="prose-wrapped",
    ),
    pytest.param(_SALVAGE_LIST, "list_lift", False, id="bare-list"),
    pytest.param(
        f"```json\n{_SALVAGE_LIST}\n```", "list_lift", False, id="fenced-list"
    ),
    pytest.param("[]", "list_lift", False, id="empty-list"),
    pytest.param("SENTINEL_PREFACE not json at all", None, True, id="no-braces"),
    pytest.param(
        "SENTINEL_PREFACE {entities: bad} tail", None, True, id="broken-braces"
    ),
    pytest.param("", None, True, id="empty"),
]


@pytest.fixture
def salvage_event_log(tmp_path, monkeypatch):
    from trellis.extract.telemetry import reset_extraction_failure_state
    from trellis.stores.sqlite.event_log import SQLiteEventLog

    reset_extraction_failure_state()
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    log = SQLiteEventLog(tmp_path / "events.db")
    yield log
    log.close()
    reset_extraction_failure_state()


def _comparable_result(result) -> dict:
    """Result fields that are a function of the response, not the clock."""
    return result.model_dump(exclude={"provenance": {"extracted_at"}})


class TestParseSalvageCount:
    @pytest.mark.parametrize(("response", "salvaged", "failed"), _EXTRACT_SHAPES)
    async def test_only_a_successful_salvage_is_counted(
        self,
        salvage_event_log,
        response: str,
        salvaged: str | None,
        failed: bool,
    ) -> None:
        from trellis.core.hashing import content_hash
        from trellis.extract.llm import _prompt_hash
        from trellis.extract.telemetry import ExtractionFailureError
        from trellis.stores.base.event_log import EventType

        fake = FakeLLMClient(response_text=response)
        ext = LLMExtractor(llm_client=fake, event_log=salvage_event_log, model="m-1")
        source = f"input text {len(response)}"
        if failed:
            with pytest.raises(ExtractionFailureError):
                await ext.extract(source, source_hint="freetext")
        else:
            await ext.extract(source, source_hint="freetext")

        salvage_events = salvage_event_log.get_events(
            event_type=EventType.EXTRACTION_PARSE_SALVAGED
        )
        failed_events = salvage_event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        assert len(failed_events) == (1 if failed else 0)
        if salvaged is None:
            assert salvage_events == []
            return

        assert len(salvage_events) == 1
        payload = salvage_events[0].payload
        assert payload == {
            "extractor_id": "LLMExtractor",
            "extractor_tier": "llm",
            "salvage_kind": salvaged,
            "source_hint": "freetext",
            "prompt_hash": _prompt_hash(fake.calls[0]["messages"]),
            "source_excerpt_hash": content_hash(source),
            "model": "m-1",
            "raw_length": len(response),
        }
        serialized = json.dumps(payload)
        for sentinel in _SALVAGE_SENTINELS:
            assert sentinel not in serialized

    @pytest.mark.parametrize(
        ("rescued", "clean"),
        [
            pytest.param(
                f"SENTINEL_PREFACE here you go: {_SALVAGE_OBJECT} done",
                _SALVAGE_OBJECT,
                id="brace-span",
            ),
            pytest.param(
                _SALVAGE_LIST,
                json.dumps({"entities": json.loads(_SALVAGE_LIST), "edges": []}),
                id="list-lift",
            ),
        ],
    )
    async def test_salvage_changes_nothing_about_the_parse(
        self, salvage_event_log, rescued: str, clean: str
    ) -> None:
        """Counting is observation only.

        A rescued response yields exactly what its clean equivalent yields, and
        wiring an event log changes nothing about the result either.
        """
        from trellis.stores.base.event_log import EventType

        from_clean = await LLMExtractor(llm_client=FakeLLMClient(clean)).extract("x")
        rescued_logged = await LLMExtractor(
            llm_client=FakeLLMClient(rescued), event_log=salvage_event_log
        ).extract("x")
        rescued_unlogged = await LLMExtractor(
            llm_client=FakeLLMClient(rescued)
        ).extract("x")

        assert rescued_logged.entities
        assert _comparable_result(rescued_logged) == _comparable_result(from_clean)
        assert _comparable_result(rescued_unlogged) == _comparable_result(from_clean)
        assert (
            len(
                salvage_event_log.get_events(
                    event_type=EventType.EXTRACTION_PARSE_SALVAGED
                )
            )
            == 1
        )

    async def test_broken_event_log_does_not_fail_a_salvaged_parse(self) -> None:
        class ExplodingLog:
            def emit(self, *_args, **_kwargs):
                msg = "event log down"
                raise RuntimeError(msg)

        ext = LLMExtractor(
            llm_client=FakeLLMClient(f"prose {_SALVAGE_OBJECT} prose"),
            event_log=ExplodingLog(),
        )
        result = await ext.extract("x")
        assert [e.name for e in result.entities] == ["SentinelEntityName", "Second"]

    async def test_counted_at_the_parse_not_after_draft_validation(
        self, salvage_event_log
    ) -> None:
        """A rescued response that then fails validation is still counted.

        The salvage event records that the JSON needed rescuing; the
        validation failure reports through ``extraction.failed``. Moving the
        salvage emit below ``_to_drafts`` makes the first count disappear
        exactly when the second fires, so the two would stop answering
        different questions. ``_to_drafts`` skips malformed entries on its
        own, so the ``ValidationError`` is forced the way
        ``test_validation_error_emits_validation_kind`` forces it.
        """
        from unittest.mock import patch

        from pydantic import ValidationError

        from trellis.extract.telemetry import ExtractionFailureError
        from trellis.stores.base.event_log import EventType

        ext = LLMExtractor(
            llm_client=FakeLLMClient(f"prose {_SALVAGE_OBJECT} prose"),
            event_log=salvage_event_log,
        )
        validation_exc = ValidationError.from_exception_data(
            "EntityDraft",
            [{"type": "string_type", "loc": ("name",), "input": 42}],
        )
        with (
            patch("trellis.extract.llm._to_drafts", side_effect=validation_exc),
            pytest.raises(ExtractionFailureError) as excinfo,
        ):
            await ext.extract("x")

        assert excinfo.value.failure_kind == "validation_error"
        salvage_events = salvage_event_log.get_events(
            event_type=EventType.EXTRACTION_PARSE_SALVAGED
        )
        failed_events = salvage_event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        assert [e.payload["salvage_kind"] for e in salvage_events] == ["brace_span"]
        assert [e.payload["failure_kind"] for e in failed_events] == [
            "validation_error"
        ]


# ---------------------------------------------------------------------------
# ``json.loads`` accepts NaN and ±Infinity, and an integer past float range
# decodes to an ``int`` that ``float()`` cannot convert. None of them is a
# usable confidence, so each takes the non-numeric default: not a clamp to a
# bound, not a draft that fails validation and discards the whole extraction,
# and not an ``OverflowError`` out of ``extract()``.
# ---------------------------------------------------------------------------

_NON_FINITE_CONFIDENCES = [
    pytest.param(float("nan"), id="nan"),
    pytest.param(float("inf"), id="inf"),
    pytest.param(float("-inf"), id="neg-inf"),
    pytest.param(10**310, id="int-past-float-range"),
    pytest.param("nan", id="nan-string"),
    pytest.param("inf", id="inf-string"),
]


class TestNonFiniteConfidence:
    @pytest.mark.parametrize("bad", _NON_FINITE_CONFIDENCES)
    async def test_entity_confidence_takes_the_default(self, bad: object) -> None:
        payload = {
            "entities": [
                {"entity_type": "p", "name": "X", "confidence": bad},
                {"entity_type": "p", "name": "Y", "confidence": 0.8},
            ],
            "edges": [
                {
                    "source_id": "X",
                    "target_id": "Y",
                    "edge_kind": "e",
                    "confidence": 0.7,
                }
            ],
        }
        ext = LLMExtractor(llm_client=FakeLLMClient(json.dumps(payload)))
        result = await ext.extract("x")
        assert [e.confidence for e in result.entities] == [0.5, 0.8]
        assert [e.confidence for e in result.edges] == [0.7]

    @pytest.mark.parametrize("bad", _NON_FINITE_CONFIDENCES)
    async def test_edge_confidence_takes_the_default(self, bad: object) -> None:
        payload = {
            "entities": [
                {"entity_type": "p", "name": "X", "confidence": 0.9},
                {"entity_type": "p", "name": "Y", "confidence": 0.8},
            ],
            "edges": [
                {
                    "source_id": "X",
                    "target_id": "Y",
                    "edge_kind": "e",
                    "confidence": bad,
                }
            ],
        }
        ext = LLMExtractor(llm_client=FakeLLMClient(json.dumps(payload)))
        result = await ext.extract("x")
        assert [e.confidence for e in result.entities] == [0.9, 0.8]
        assert [e.confidence for e in result.edges] == [0.5]


# ---------------------------------------------------------------------------
# The brace-span fallback decodes a second time, outside the shared parser, and
# that decode can fail in two ways ``json.JSONDecodeError`` does not cover.
# Both are malformed replies: reported and raised as a parse error, not an
# exception out of ``extract()`` that no ``extraction.failed`` row records.
# ---------------------------------------------------------------------------

_BRACE_SPAN_ESCAPES = [
    pytest.param(
        'Result: {"entities": ' + "[" * 100_000 + "]" * 100_000 + "}",
        "RecursionError",
        id="deep-nest",
    ),
    pytest.param(
        'Result: {"entities": [], "n": ' + "1" * 4301 + "}",
        "ValueError",
        id="int-digit-limit",
    ),
]


class TestBraceSpanDecodeEscape:
    @pytest.mark.parametrize(("response", "error_class"), _BRACE_SPAN_ESCAPES)
    async def test_a_brace_span_decode_failure_is_a_parse_error(
        self, salvage_event_log, response: str, error_class: str
    ) -> None:
        from trellis.extract.telemetry import ExtractionFailureError
        from trellis.stores.base.event_log import EventType

        ext = LLMExtractor(
            llm_client=FakeLLMClient(response), event_log=salvage_event_log
        )
        with pytest.raises(ExtractionFailureError) as excinfo:
            await ext.extract("input text", source_hint="freetext")

        assert excinfo.value.failure_kind == "parse_error"
        failed = salvage_event_log.get_events(event_type=EventType.EXTRACTION_FAILED)
        assert [e.payload["error_class"] for e in failed] == [error_class]
        assert (
            salvage_event_log.get_events(event_type=EventType.EXTRACTION_PARSE_SALVAGED)
            == []
        )
