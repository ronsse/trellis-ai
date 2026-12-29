"""Tests for the shared flag-gated memory-extraction ingest hook."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

from trellis.extract.memory_ingest_hook import (
    MEMORY_EXTRACTION_FLAG,
    _emit_judged_extractions,
    build_memory_extractor,
    memory_extraction_env_enabled,
    run_memory_extraction,
)
from trellis.llm.routing import LLMConsumer
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.schemas.extraction import (
    EntityDraft,
    ExtractionProvenance,
    ExtractionResult,
    LLMJudgedDraftRecord,
)
from trellis.schemas.memory_op import JudgedOpType, MemoryOpJudgedPayload
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry


class _FakeExtractor:
    """Async extractor double returning a preset result (or raising)."""

    def __init__(self, result: ExtractionResult | None = None, *, boom: bool = False):
        self.name = "fake"
        self._result = result
        self._boom = boom

    async def extract(self, raw, *, source_hint, context):
        if self._boom:
            msg = "extractor exploded"
            raise RuntimeError(msg)
        return self._result


class _CapturingLLM:
    """LLM double that records the messages the extractor hands it."""

    def __init__(self) -> None:
        self.messages: list[Any] = []

    async def generate(self, **kwargs: Any) -> LLMResponse:
        self.messages = list(kwargs["messages"])
        return LLMResponse(
            content='{"entities": [], "edges": []}',
            model="fake",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _result_with(entities: list[EntityDraft]) -> ExtractionResult:
    return ExtractionResult(
        entities=entities,
        edges=[],
        extractor_used="fake",
        tier="deterministic",
        provenance=ExtractionProvenance(extractor_name="fake"),
    )


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    return StoreRegistry(stores_dir=stores)


class TestEnvFlag:
    def test_disabled_by_default(self, monkeypatch):
        monkeypatch.delenv(MEMORY_EXTRACTION_FLAG, raising=False)
        assert memory_extraction_env_enabled() is False

    @pytest.mark.parametrize("val", ["1", "true", "on", "YES"])
    def test_truthy(self, monkeypatch, val):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, val)
        assert memory_extraction_env_enabled() is True


class TestBuildMemoryExtractor:
    def test_none_without_opt_in(self, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        assert build_memory_extractor(MagicMock(), opt_in=False) is None

    def test_none_without_env_flag(self, monkeypatch):
        monkeypatch.delenv(MEMORY_EXTRACTION_FLAG, raising=False)
        assert build_memory_extractor(MagicMock(), opt_in=True) is None

    def test_none_when_no_llm_client(self, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        reg = MagicMock()
        reg.build_llm_client.return_value = None
        assert build_memory_extractor(reg, opt_in=True) is None

    def test_builds_when_enabled_with_llm(self, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        reg = MagicMock()
        reg.build_llm_client.return_value = MagicMock()
        extractor = build_memory_extractor(reg, opt_in=True)
        assert extractor is not None

    def test_the_client_is_built_for_the_memory_extraction_consumer(self, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        reg = MagicMock()
        reg.build_llm_client.return_value = None
        build_memory_extractor(reg, opt_in=True)
        reg.build_llm_client.assert_called_once_with(
            consumer=LLMConsumer.MEMORY_EXTRACTION
        )

    def test_a_malformed_route_skips_extraction_and_names_the_setting(
        self, monkeypatch, tmp_path
    ):
        """A config defect logs its YAML path at error level, with no traceback.

        The generic ``except Exception`` beside it would also return None, so
        the log line is what separates "your config is wrong" from a crash.
        """
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        reg = StoreRegistry(
            stores_dir=tmp_path,
            llm_config={
                "provider": "openai",
                "api_key_env": "OPENAI_API_KEY",
                "routes": {"memory_extraction": "deep"},
            },
        )
        with capture_logs() as logs:
            assert build_memory_extractor(reg, opt_in=True) is None
        (event,) = [e for e in logs if e["event"].startswith("memory_extractor")]
        assert event["event"] == "memory_extractor_llm_routing_invalid"
        assert event["log_level"] == "error"
        assert event["setting"] == "llm.routes.memory_extraction"
        assert "exc_info" not in event


class TestRunMemoryExtraction:
    def test_none_extractor_is_noop(self, registry):
        assert run_memory_extraction(
            registry, None, "doc-1", "text", requested_by="test"
        ) == (0, 0)

    def test_routes_drafts_to_executor(self, registry):
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="person", name="Mira")])
        )
        entities, edges = run_memory_extraction(
            registry, extractor, "doc-1", "My daughter Mira is 7.", requested_by="test"
        )
        assert (entities, edges) == (1, 0)
        # The draft actually became a graph node via the governed executor.
        nodes = registry.knowledge.graph_store.query(limit=50)
        assert len(nodes) == 1
        assert nodes[0]["node_type"] == "person"

    def test_empty_result_is_zero(self, registry):
        extractor = _FakeExtractor(_result_with([]))
        assert run_memory_extraction(
            registry, extractor, "doc-1", "text", requested_by="test"
        ) == (0, 0)

    def test_extractor_exception_is_swallowed(self, registry):
        extractor = _FakeExtractor(boom=True)
        assert run_memory_extraction(
            registry, extractor, "doc-1", "text", requested_by="test"
        ) == (0, 0)

    def test_fresh_mints_carry_doc_link_and_claim_floor(self, registry):
        """#299/#300: every stored mint links its source doc and is unconfirmed."""
        from trellis.schemas.extraction import (
            EPISTEMIC_STATUS_PROPERTY,
            EXTRACTION_STATUS_PROPERTY,
        )

        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Oura ring")])
        )
        entities, _ = run_memory_extraction(
            registry, extractor, "doc-9", "Comparing ring options.", requested_by="test"
        )
        assert entities == 1
        (node,) = registry.knowledge.graph_store.query(limit=50)
        assert node["properties"][EXTRACTION_STATUS_PROPERTY] == "unconfirmed"
        assert node["properties"][EPISTEMIC_STATUS_PROPERTY] == "mentioned"
        assert node.get("document_ids") == ["doc-9"]

    def test_participant_drafts_never_reach_the_executor(self, registry):
        """#299: person-typed speaker drafts are dropped before the batch."""
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Person", name="You"),
                    EntityDraft(entity_type="Person", name="Nate"),
                ]
            )
        )
        entities, edges = run_memory_extraction(
            registry,
            extractor,
            "doc-2",
            "**You:** hi\n**Claude:** hello",
            requested_by="test",
            participant_names=["Nate"],
        )
        assert (entities, edges) == (0, 0)
        assert registry.knowledge.graph_store.query(limit=50) == []

    def test_emits_only_proven_llm_fresh_mints(self, registry) -> None:
        from trellis.extract.base import ExtractorTier
        from trellis.extract.hybrid import HybridJSONExtractor
        from trellis.extract.llm import LLMExtractor

        content = "Alice introduced Acme to Bob."
        deterministic = _FakeExtractor(
            ExtractionResult(
                entities=[EntityDraft(entity_type="Person", name="Alice")],
                extractor_used="alias",
                tier="deterministic",
                overall_confidence=0.5,
                unparsed_residue=content,
                provenance=ExtractionProvenance(extractor_name="alias"),
            )
        )
        deterministic.name = "alias"
        deterministic.tier = ExtractorTier.DETERMINISTIC

        class MixedLLM:
            async def generate(self, **kwargs: Any) -> LLMResponse:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "entities": [
                                {
                                    "entity_type": "Organization",
                                    "name": "Acme",
                                    "confidence": 0.9,
                                },
                                {
                                    "entity_type": "Person",
                                    "name": "Bob",
                                    "confidence": 0.8,
                                },
                            ],
                            "edges": [],
                        }
                    ),
                    model="test-model-v1",
                )

        llm = LLMExtractor(name="llm", llm_client=MixedLLM())
        extractor = HybridJSONExtractor(
            deterministic=deterministic,
            llm=llm,
            confidence_threshold=0.7,
        )

        assert run_memory_extraction(
            registry,
            extractor,
            "doc-264",
            content,
            requested_by="test",
        ) == (3, 0)

        events = registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED
        )
        payloads = [
            MemoryOpJudgedPayload.model_validate(event.payload) for event in events
        ]
        assert len(payloads) == 2
        assert {payload.op_type for payload in payloads} == {JudgedOpType.EXTRACTION}
        assert {payload.decision for payload in payloads} == {
            "Organization",
            "Person",
        }
        assert {payload.model_id for payload in payloads} == {"test-model-v1"}
        assert {event.source for event in events} == {"save_memory.extract"}
        assert all(payload.subject_ref.ref_id for payload in payloads)

    def test_failed_mint_emits_correlation_failure_not_judged(self, registry) -> None:
        from trellis.mutate.commands import (
            Command,
            CommandBatch,
            CommandResult,
            CommandStatus,
            Operation,
        )

        record = LLMJudgedDraftRecord(
            entity_type="Person",
            name="Bob",
            confidence=0.8,
            model_id="test-model-v1",
            input_hash="input-hash",
            input_length=10,
        )
        result = ExtractionResult(
            entities=[EntityDraft(entity_type="Person", name="Bob")],
            extractor_used="llm",
            tier="llm",
            judged_drafts=[record],
            provenance=ExtractionProvenance(extractor_name="llm"),
        )
        command = Command(
            operation=Operation.ENTITY_CREATE,
            args={"entity_type": "Person", "name": "Bob"},
        )
        batch = CommandBatch(commands=[command])
        command_result = CommandResult(
            command_id=command.command_id,
            operation=Operation.ENTITY_CREATE,
            status=CommandStatus.FAILED,
        )

        _emit_judged_extractions(
            registry,
            result=result,
            batch=batch,
            results=[command_result],
            doc_id="doc-264",
        )

        assert (
            registry.operational.event_log.get_events(
                event_type=EventType.MEMORY_OP_JUDGED
            )
            == []
        )
        failures = registry.operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        assert len(failures) == 1
        assert failures[0].payload["failure_kind"] == "judged_op_correlation_failed"
        # #1424: the row names the document, so a reader can find it.
        assert failures[0].payload["document_id"] == "doc-264"


class TestSkipDisciplineOnTheWire:
    """#311: the prompt this path *sends* carries the skip-discipline rules.

    The hook has no prompt of its own — it reaches ``MEMORY_EXTRACTION_V1``
    through ``build_save_memory_extractor``, the same factory the MCP
    ``save_memory`` path uses. Asserting the constant's text (in
    ``tests/unit/extract/prompts``) would stay green if this path later
    grew a prompt of its own, so pin the rendered system message instead.
    """

    def test_ingest_hook_transmits_skip_discipline(self, registry, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        llm = _CapturingLLM()
        monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)

        extractor = build_memory_extractor(registry, opt_in=True)
        assert extractor is not None
        # The @mention resolves against an empty graph, so the residue
        # reaches the LLM stage and its rendered prompt is observable.
        assert run_memory_extraction(
            registry,
            extractor,
            "doc-311",
            "Rotated the DSN on @nightly-job and the run went green.",
            requested_by="test",
        ) == (0, 0)

        assert llm.messages[0].role == "system"
        # Normalize wrapping — the clauses matter, not the reflow.
        system = " ".join(llm.messages[0].content.split())
        assert "Skip discipline" in system
        assert "never explain the skip in prose" in system
        assert "NEVER what you or the recording process are doing" in system


class TestSyncRecordsWiring:
    """The sync core threads an injected extractor and tallies counts."""

    def test_extractor_counts_flow_into_report(self, registry):
        from trellis.ingest_corpus.models import SyncRecord
        from trellis.ingest_corpus.sync import sync_records

        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="person", name="Theo")])
        )
        record = SyncRecord(
            doc_id="corpus:test:1",
            source_key="note.md",
            content="My son Theo is 4.",
        )
        report = sync_records(
            registry,
            [record],
            source_system="test",
            id_prefix="corpus:test:",
            root_label="test",
            requested_by="test",
            extractor=extractor,
        )
        assert report.counts()["ingested"] == 1
        assert report.counts()["entities_extracted"] == 1

    def test_a_labelled_record_is_not_extracted_and_is_counted(self, registry):
        """Entities minted from a labelled document land in an unlabelled graph."""
        from trellis.ingest_corpus.models import SyncRecord
        from trellis.ingest_corpus.sync import sync_records

        calls: list[str] = []

        class _Recording(_FakeExtractor):
            async def extract(self, raw, *, source_hint, context):
                calls.append(raw["text"])
                return await super().extract(
                    raw, source_hint=source_hint, context=context
                )

        extractor = _Recording(
            _result_with([EntityDraft(entity_type="person", name="Theo")])
        )
        records = [
            SyncRecord(
                doc_id="corpus:test:1",
                source_key="open.md",
                content="My son Theo is 4.",
            ),
            SyncRecord(
                doc_id="corpus:test:2",
                source_key="held.md",
                content="Another note about Theo.",
                handler_metadata={"data_classification": {"sensitivity": "restricted"}},
            ),
        ]
        report = sync_records(
            registry,
            records,
            source_system="test",
            id_prefix="corpus:test:",
            root_label="test",
            requested_by="test",
            extractor=extractor,
        )

        counts = report.counts()
        assert counts["ingested"] == 2
        assert counts["extraction_skipped_labelled"] == 1
        assert counts["entities_extracted"] == 1
        assert calls == ["My son Theo is 4."]

    def test_no_extractor_means_zero(self, registry):
        from trellis.ingest_corpus.models import SyncRecord
        from trellis.ingest_corpus.sync import sync_records

        record = SyncRecord(
            doc_id="corpus:test:1", source_key="note.md", content="Some text."
        )
        report = sync_records(
            registry,
            [record],
            source_system="test",
            id_prefix="corpus:test:",
            root_label="test",
            requested_by="test",
        )
        assert report.counts()["entities_extracted"] == 0


class _TruncatingLLM:
    """LLM double whose reply is cut off mid-object (#1424)."""

    async def generate(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content='{"entities": [{"entity_id": null, "na',
            model="fake",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


class TestExtractionFailureIsRecorded:
    """#1424: the ingest hook's extractor writes ``extraction.failed``.

    Before, ``build_memory_extractor`` built an extractor with no event log, so
    an unparseable reply raised, ``run_memory_extraction`` swallowed it, and
    nothing outside a log line nobody prints said the document lost its
    entities.
    """

    @pytest.fixture(autouse=True)
    def _unsampled(self, monkeypatch):
        from trellis.extract.telemetry import reset_extraction_failure_state

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        reset_extraction_failure_state()
        yield
        reset_extraction_failure_state()

    def _extractor(self, registry, monkeypatch):
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        llm = _TruncatingLLM()
        monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
        extractor = build_memory_extractor(registry, opt_in=True)
        assert extractor is not None
        return extractor

    def test_unparseable_reply_writes_extraction_failed(self, registry, monkeypatch):
        extractor = self._extractor(registry, monkeypatch)

        # Best-effort: the failure returns zero counts, it does not raise.
        assert run_memory_extraction(
            registry,
            extractor,
            "doc-1424",
            "Replaced the filter in the basement unit.",
            requested_by="test",
        ) == (0, 0)

        (event,) = registry.operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        assert event.payload["failure_kind"] == "parse_error"
        assert event.payload["source_hint"] == "save_memory"
        assert event.payload["document_id"] == "doc-1424"
        assert "basement" not in repr(event.payload)

    def test_a_raising_event_log_still_returns_zero(self, registry, monkeypatch):
        extractor = self._extractor(registry, monkeypatch)

        def _boom(*args: Any, **kwargs: Any) -> Any:
            msg = "event log down"
            raise RuntimeError(msg)

        monkeypatch.setattr(registry.operational.event_log, "emit", _boom)

        assert run_memory_extraction(
            registry,
            extractor,
            "doc-1424b",
            "Replaced the filter in the attic unit.",
            requested_by="test",
        ) == (0, 0)


class _MintingLLM:
    """LLM double whose valid reply mints one fresh entity."""

    def __init__(self, model: str = "fake-model") -> None:
        self._model = model

    async def generate(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=(
                '{"entities": [{"entity_id": null, "entity_type": "concept", '
                '"name": "Quillon Gasket", "confidence": 0.9}], "edges": []}'
            ),
            model=self._model,
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _break_graph_writes(registry: StoreRegistry, monkeypatch) -> None:
    """Every node write the entity handler can reach raises a store error."""
    from trellis.errors import StoreError

    graph = registry.knowledge.graph_store

    def _boom(*args: Any, **kwargs: Any) -> Any:
        msg = "graph unavailable"
        raise StoreError(msg)

    for name in ("upsert_node", "upsert_nodes_bulk", "create_node_if_absent"):
        monkeypatch.setattr(graph, name, _boom)


def _break_second_graph_write(registry: StoreRegistry, monkeypatch) -> None:
    """The first node write lands; the second raises a store error."""
    from trellis.errors import StoreError

    graph = registry.knowledge.graph_store
    calls: list[str] = []
    for name in ("upsert_node", "upsert_nodes_bulk", "create_node_if_absent"):
        real = getattr(graph, name)

        def _second_fails(*args: Any, _real: Any = real, **kwargs: Any) -> Any:
            calls.append("write")
            if len(calls) == 2:
                msg = "graph unavailable"
                raise StoreError(msg)
            return _real(*args, **kwargs)

        monkeypatch.setattr(graph, name, _second_fails)


def _deny_entity_creates(registry: StoreRegistry) -> None:
    """Install one enforced policy refusing every ``entity.create``."""
    from trellis.mutate.policy_source import POLICY_FILENAME
    from trellis.schemas.enums import Enforcement, PolicyType
    from trellis.schemas.policy import Policy, PolicyRule, PolicyScope

    policy = Policy(
        policy_type=PolicyType.MUTATION,
        scope=PolicyScope(level="global"),
        rules=[PolicyRule(operation="entity.create", action="deny")],
        enforcement=Enforcement.ENFORCE,
    )
    (registry.stores_dir / POLICY_FILENAME).write_text(
        json.dumps({"policies": [policy.model_dump(mode="json")]})
    )


def _failures(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.EXTRACTION_FAILED
    )


class TestNothingWrittenIsRecorded:
    """#1424: drafts that reached the write but left nothing are a loss.

    The executor turns a store error into a per-command FAILED result, so the
    pass returns ``(0, 0)`` without raising. The only other row such a pass
    can leave is ``judged_op_correlation_failed`` or ``model_identity_missing``,
    which do not by themselves mean a loss, so ``entities_not_written`` is
    what names it.
    """

    @pytest.fixture(autouse=True)
    def _unsampled(self, monkeypatch):
        from trellis.extract.telemetry import reset_extraction_failure_state

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        reset_extraction_failure_state()
        yield
        reset_extraction_failure_state()

    def test_drafts_whose_every_write_failed_emit_one_row(
        self, registry, monkeypatch
    ) -> None:
        _break_graph_writes(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        assert run_memory_extraction(
            registry,
            extractor,
            "doc-nw",
            "Swapped the Quillon Gasket for a Brisket Valve.",
            requested_by="test",
        ) == (0, 0)

        (event,) = _failures(registry)
        payload = event.payload
        assert payload["failure_kind"] == "entities_not_written"
        assert payload["source_hint"] == "save_memory"
        assert payload["document_id"] == "doc-nw"
        assert payload["error_class"] == "EntitiesNotWritten"
        assert payload["error_excerpt"] == (
            "2 entity and 0 edge draft(s) reached the write; "
            "0 of 2 command(s) succeeded (failed 2)"
        )
        # Counts only: nothing from the memory's text.
        assert "Quillon" not in repr(payload)
        assert "Brisket" not in repr(payload)

    def test_a_write_that_raises_emits_the_row_with_its_class(
        self, registry, monkeypatch
    ) -> None:
        from trellis import mutate

        class _RaisingExecutor:
            def execute_batch(self, batch: Any) -> Any:
                msg = "policy file unreadable"
                raise RuntimeError(msg)

        monkeypatch.setattr(
            mutate, "build_curate_executor", lambda *a, **k: _RaisingExecutor()
        )
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        assert run_memory_extraction(
            registry, extractor, "doc-raise", "text", requested_by="test"
        ) == (0, 0)

        (event,) = _failures(registry)
        assert event.payload["failure_kind"] == "entities_not_written"
        assert event.payload["document_id"] == "doc-raise"
        assert event.payload["error_class"] == "RuntimeError"
        assert event.payload["error_excerpt"] == (
            "1 entity and 0 edge draft(s) reached the write; it raised"
        )

    def test_a_successful_write_emits_nothing(self, registry) -> None:
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        assert run_memory_extraction(
            registry, extractor, "doc-ok", "text", requested_by="test"
        ) == (1, 0)
        assert _failures(registry) == []

    def test_no_drafts_emit_nothing(self, registry, monkeypatch) -> None:
        _break_graph_writes(registry, monkeypatch)
        extractor = _FakeExtractor(_result_with([]))

        assert run_memory_extraction(
            registry, extractor, "doc-empty", "text", requested_by="test"
        ) == (0, 0)
        assert _failures(registry) == []

    def test_drafts_all_dropped_by_the_draft_policy_emit_nothing(
        self, registry, monkeypatch
    ) -> None:
        _break_graph_writes(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Person", name="You"),
                    EntityDraft(entity_type="Person", name="Wendel"),
                ]
            )
        )

        assert run_memory_extraction(
            registry,
            extractor,
            "doc-speakers",
            "**You:** hi",
            requested_by="test",
            participant_names=["Wendel"],
        ) == (0, 0)
        assert _failures(registry) == []

    def test_an_extractor_that_raised_leaves_only_its_own_row(
        self, registry, monkeypatch
    ) -> None:
        """No drafts reached the write, so the parse failure is the only row."""
        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        llm = _TruncatingLLM()
        monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
        extractor = build_memory_extractor(registry, opt_in=True)

        run_memory_extraction(
            registry, extractor, "doc-trunc", "a short note", requested_by="test"
        )

        assert [e.payload["failure_kind"] for e in _failures(registry)] == [
            "parse_error"
        ]

    @pytest.mark.parametrize(
        ("model", "exempt_kind"),
        [
            ("fake-model", "judged_op_correlation_failed"),
            ("", "model_identity_missing"),
        ],
    )
    def test_an_exempt_kind_on_a_failed_write_is_reported_lost(
        self, registry, monkeypatch, model: str, exempt_kind: str
    ) -> None:
        """End to end through the real extractor and the health report."""
        from trellis.ops.write_health import summarize_backend_health

        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        llm = _MintingLLM(model=model)
        monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
        extractor = build_memory_extractor(registry, opt_in=True)
        _break_graph_writes(registry, monkeypatch)

        assert run_memory_extraction(
            registry,
            extractor,
            "doc-exempt",
            "The Quillon Gasket arrived.",
            requested_by="test",
        ) == (0, 0)

        kinds = sorted(e.payload["failure_kind"] for e in _failures(registry))
        assert kinds == sorted([exempt_kind, "entities_not_written"])
        report = summarize_backend_health(registry.operational.event_log, days=7)
        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-exempt"]
        assert report.status == "warn"

    def test_an_exempt_kind_on_a_good_write_stays_not_lost(
        self, registry, monkeypatch
    ) -> None:
        from trellis.ops.memory_extraction_health import summarize_memory_extraction

        monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
        llm = _MintingLLM(model="")
        monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
        extractor = build_memory_extractor(registry, opt_in=True)

        assert run_memory_extraction(
            registry, extractor, "doc-fine", "The Quillon Gasket.", requested_by="test"
        ) == (1, 0)

        report = summarize_memory_extraction(registry.operational.event_log, days=7)
        assert report.failures_by_kind == {"model_identity_missing": 1}
        assert report.lost_extractions == 0

    def test_a_partial_write_emits_the_partial_row_with_both_counts(
        self, registry, monkeypatch
    ) -> None:
        """#1438: some commands landed and some did not; both are counted."""
        _break_second_graph_write(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        assert run_memory_extraction(
            registry, extractor, "doc-part", "text", requested_by="test"
        ) == (1, 0)

        (event,) = _failures(registry)
        payload = event.payload
        assert payload["failure_kind"] == "entities_partially_written"
        assert payload["source_hint"] == "save_memory"
        assert payload["document_id"] == "doc-part"
        assert payload["error_class"] == "EntitiesPartiallyWritten"
        assert payload["commands_succeeded"] == 1
        assert payload["commands_refused"] == 1
        assert payload["error_excerpt"] == (
            "2 entity and 0 edge draft(s) reached the write; "
            "1 of 2 command(s) succeeded (failed 1, success 1)"
        )
        assert "Quillon" not in repr(payload)
        assert "Brisket" not in repr(payload)

    def test_a_partial_write_is_reported_beside_the_losses(
        self, registry, monkeypatch
    ) -> None:
        from trellis.ops.memory_extraction_health import summarize_memory_extraction

        _break_second_graph_write(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        run_memory_extraction(
            registry, extractor, "doc-part", "text", requested_by="test"
        )

        report = summarize_memory_extraction(registry.operational.event_log, days=7)
        assert report.failures_by_kind == {"entities_partially_written": 1}
        assert report.partial_extractions == 1
        assert report.lost_extractions == 0
        assert report.lost_document_ids == []
        assert len(_successes(registry)) == 1

    def test_a_partial_write_with_a_refusal_names_its_reason(
        self, registry, monkeypatch
    ) -> None:
        """A refused second command, not a failed one: the reason is printed."""
        from types import SimpleNamespace

        from trellis import mutate
        from trellis.mutate.commands import CommandStatus

        class _HalfRefusing:
            """The first command lands; every later one is refused."""

            def execute_batch(self, batch: Any) -> Any:
                return [
                    SimpleNamespace(
                        operation=c.operation,
                        status=CommandStatus.SUCCESS
                        if i == 0
                        else CommandStatus.REJECTED,
                        created_id="ent-1" if i == 0 else None,
                        metadata={} if i == 0 else {"rejection_reason": "validate"},
                    )
                    for i, c in enumerate(batch.commands)
                ]

        monkeypatch.setattr(
            mutate, "build_curate_executor", lambda *a, **k: _HalfRefusing()
        )
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        run_memory_extraction(
            registry, extractor, "doc-half", "text", requested_by="test"
        )

        (event,) = _failures(registry)
        assert event.payload["failure_kind"] == "entities_partially_written"
        assert event.payload["error_excerpt"].endswith(
            "1 of 2 command(s) succeeded (rejected 1, success 1); "
            "rejection_reason validate"
        )

    def test_a_batch_only_policy_denied_emits_policy_violation(self, registry) -> None:
        """#1440: a denial is a decision, not a lost extraction."""
        _deny_entity_creates(registry)
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        assert run_memory_extraction(
            registry, extractor, "doc-pol", "text", requested_by="test"
        ) == (0, 0)

        (event,) = _failures(registry)
        payload = event.payload
        assert payload["failure_kind"] == "policy_violation"
        assert payload["document_id"] == "doc-pol"
        assert payload["error_class"] == "PolicyDenied"
        assert payload["commands_succeeded"] == 0
        assert payload["commands_refused"] == 1
        assert payload["error_excerpt"] == (
            "1 entity and 0 edge draft(s) reached the write; "
            "0 of 1 command(s) succeeded (rejected 1); "
            "rejection_reason policy_violation"
        )

    def test_a_policy_denied_batch_is_not_lost(self, registry) -> None:
        from trellis.ops.memory_extraction_health import (
            memory_extraction_outcome,
            summarize_memory_extraction,
        )

        _deny_entity_creates(registry)
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        run_memory_extraction(
            registry, extractor, "doc-pol", "text", requested_by="test"
        )

        log = registry.operational.event_log
        report = summarize_memory_extraction(log, days=7)
        assert report.failures_by_kind == {"policy_violation": 1}
        assert report.policy_denied_extractions == 1
        assert report.lost_extractions == 0
        assert report.lost_document_ids == []
        assert memory_extraction_outcome(log, "doc-pol") == "none"

    def test_a_denial_mixed_with_a_failure_stays_entities_not_written(
        self, registry, monkeypatch
    ) -> None:
        from types import SimpleNamespace

        from trellis import mutate
        from trellis.mutate.commands import CommandStatus

        class _DenyThenFail:
            def execute_batch(self, batch: Any) -> Any:
                return [
                    SimpleNamespace(
                        operation=c.operation,
                        status=CommandStatus.REJECTED
                        if i == 0
                        else CommandStatus.FAILED,
                        created_id=None,
                        metadata={"rejection_reason": "policy_violation"}
                        if i == 0
                        else {},
                    )
                    for i, c in enumerate(batch.commands)
                ]

        monkeypatch.setattr(
            mutate, "build_curate_executor", lambda *a, **k: _DenyThenFail()
        )
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        run_memory_extraction(
            registry, extractor, "doc-mix", "text", requested_by="test"
        )

        (event,) = _failures(registry)
        assert event.payload["failure_kind"] == "entities_not_written"
        # The entities_not_written payload keeps exactly its old keys.
        assert "commands_succeeded" not in event.payload
        assert "commands_refused" not in event.payload
        assert event.payload["error_excerpt"] == (
            "2 entity and 0 edge draft(s) reached the write; "
            "0 of 2 command(s) succeeded (failed 1, rejected 1); "
            "rejection_reason policy_violation"
        )

    @pytest.mark.parametrize(
        "reason",
        ["validate", "degraded_store_write", "policy_scope_unresolved", None],
    )
    def test_a_batch_rejected_for_another_reason_is_still_a_loss(
        self, registry, monkeypatch, reason: str | None
    ) -> None:
        """Only a policy reason makes a rejection a decision (#1440)."""
        from types import SimpleNamespace

        from trellis import mutate
        from trellis.mutate.commands import CommandStatus
        from trellis.ops.memory_extraction_health import (
            summarize_memory_extraction,
        )

        class _RejectAll:
            def execute_batch(self, batch: Any) -> Any:
                return [
                    SimpleNamespace(
                        operation=c.operation,
                        status=CommandStatus.REJECTED,
                        created_id=None,
                        metadata={"rejection_reason": reason} if reason else {},
                    )
                    for c in batch.commands
                ]

        monkeypatch.setattr(
            mutate, "build_curate_executor", lambda *a, **k: _RejectAll()
        )
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        run_memory_extraction(
            registry, extractor, "doc-rej", "text", requested_by="test"
        )

        (event,) = _failures(registry)
        assert event.payload["failure_kind"] == "entities_not_written"
        report = summarize_memory_extraction(registry.operational.event_log, days=7)
        assert report.policy_denied_extractions == 0
        assert report.lost_extractions == 1
        assert report.lost_document_ids == ["doc-rej"]

    def test_the_counts_are_taken_after_the_draft_policy(
        self, registry, monkeypatch
    ) -> None:
        _break_graph_writes(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Person", name="You"),
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                ]
            )
        )

        run_memory_extraction(
            registry, extractor, "doc-post", "**You:** hi", requested_by="test"
        )

        (event,) = _failures(registry)
        assert event.payload["error_excerpt"].startswith(
            "1 entity and 0 edge draft(s) reached the write; 0 of 1 command(s)"
        )

    @pytest.mark.parametrize("branch", ["nothing_written", "write_raised"])
    def test_an_unreadable_sample_cap_still_records_the_row(
        self, registry, monkeypatch, branch: str
    ) -> None:
        monkeypatch.delenv("EXTRACTION_FAILURE_NO_SAMPLE")
        monkeypatch.setenv("EXTRACTION_FAILURE_SAMPLE_CAP", "not-a-number")
        self._fail_the_write(registry, monkeypatch, branch)

        assert run_memory_extraction(
            registry, self._one_draft(), "doc-cap", "text", requested_by="test"
        ) == (0, 0)
        assert [e.payload["failure_kind"] for e in _failures(registry)] == [
            "entities_not_written"
        ]

    @pytest.mark.parametrize("branch", ["nothing_written", "write_raised"])
    def test_a_raising_emit_never_raises_out(
        self, registry, monkeypatch, branch: str
    ) -> None:
        from trellis.extract import telemetry

        def _boom(**kwargs: Any) -> None:
            msg = "telemetry broke"
            raise RuntimeError(msg)

        monkeypatch.setattr(telemetry, "emit_extraction_failure", _boom)
        self._fail_the_write(registry, monkeypatch, branch)

        assert run_memory_extraction(
            registry, self._one_draft(), "doc-boom", "text", requested_by="test"
        ) == (0, 0)

    def test_the_whole_check_is_wrapped_not_only_its_emit(
        self, registry, monkeypatch
    ) -> None:
        """A fault before the emit (here the reason walk) stays inside."""
        from trellis.extract import memory_ingest_hook

        def _boom(results: Any) -> str:
            msg = "walk broke"
            raise RuntimeError(msg)

        monkeypatch.setattr(memory_ingest_hook, "_rejection_reasons", _boom)
        self._fail_the_write(registry, monkeypatch, "nothing_written")

        assert run_memory_extraction(
            registry, self._one_draft(), "doc-walk", "text", requested_by="test"
        ) == (0, 0)

    def test_a_reason_not_shaped_like_a_code_is_counted_not_printed(self) -> None:
        from types import SimpleNamespace

        from trellis.extract.memory_ingest_hook import _rejection_reasons

        results = [
            SimpleNamespace(metadata={"rejection_reason": "validate"}),
            SimpleNamespace(metadata={"rejection_reason": "validate"}),
            SimpleNamespace(metadata={"rejection_reason": "Free text: name=Zed"}),
            SimpleNamespace(metadata={"rejection_reason": 7}),
            SimpleNamespace(metadata={}),
        ]

        assert _rejection_reasons(results) == "validate, (other) 2"

    @staticmethod
    def _one_draft() -> _FakeExtractor:
        return _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

    @staticmethod
    def _fail_the_write(registry, monkeypatch, branch: str) -> None:
        if branch == "nothing_written":
            _break_graph_writes(registry, monkeypatch)
            return
        from trellis import mutate

        class _RaisingExecutor:
            def execute_batch(self, batch: Any) -> Any:
                msg = "executor broke"
                raise RuntimeError(msg)

        monkeypatch.setattr(
            mutate, "build_curate_executor", lambda *a, **k: _RaisingExecutor()
        )


def _successes(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.EXTRACTION_SUCCEEDED
    )


class TestSuccessIsRecorded:
    """#1446: one ``extraction.succeeded`` row per pass that wrote something.

    It is the only row that clears a document's loss in ``analyze health``, so
    it must name the document, appear when any command succeeded, and never
    appear on a pass that left nothing.
    """

    @pytest.fixture(autouse=True)
    def _unsampled(self, monkeypatch):
        from trellis.extract.telemetry import reset_extraction_failure_state

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        reset_extraction_failure_state()
        yield
        reset_extraction_failure_state()

    def test_a_successful_write_emits_one_row_with_the_documented_payload(
        self, registry
    ) -> None:
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        assert run_memory_extraction(
            registry, extractor, "doc-ok", "text", requested_by="mcp:save_memory"
        ) == (1, 0)

        (event,) = _successes(registry)
        assert event.entity_id == "doc-ok"
        assert event.payload == {
            "document_id": "doc-ok",
            "source_hint": "save_memory",
            "requested_by": "mcp:save_memory",
            "commands_succeeded": 1,
            "commands_refused": 0,
        }

    def test_a_partial_write_counts_succeeded_and_refused(
        self, registry, monkeypatch
    ) -> None:
        _break_second_graph_write(registry, monkeypatch)
        extractor = _FakeExtractor(
            _result_with(
                [
                    EntityDraft(entity_type="Device", name="Quillon Gasket"),
                    EntityDraft(entity_type="Device", name="Brisket Valve"),
                ]
            )
        )

        run_memory_extraction(
            registry, extractor, "doc-part", "text", requested_by="test"
        )

        (event,) = _successes(registry)
        assert event.payload["commands_succeeded"] == 1
        assert event.payload["commands_refused"] == 1

    @pytest.mark.parametrize("branch", ["nothing_written", "write_raised"])
    def test_a_pass_that_wrote_nothing_emits_no_success(
        self, registry, monkeypatch, branch: str
    ) -> None:
        TestNothingWrittenIsRecorded._fail_the_write(registry, monkeypatch, branch)

        run_memory_extraction(
            registry,
            TestNothingWrittenIsRecorded._one_draft(),
            "doc-nw",
            "text",
            requested_by="test",
        )

        assert _successes(registry) == []
        assert [e.payload["failure_kind"] for e in _failures(registry)] == [
            "entities_not_written"
        ]

    def test_a_policy_refused_batch_emits_no_success(self, registry) -> None:
        _deny_entity_creates(registry)
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        run_memory_extraction(
            registry, extractor, "doc-pol", "text", requested_by="test"
        )

        assert _successes(registry) == []

    def test_no_drafts_emit_no_success(self, registry) -> None:
        run_memory_extraction(
            registry,
            _FakeExtractor(_result_with([])),
            "doc-empty",
            "text",
            requested_by="test",
        )
        assert _successes(registry) == []

    def test_a_raising_emit_never_fails_the_save(self, registry, monkeypatch) -> None:
        log = registry.operational.event_log
        real_emit = log.emit

        def _emit(event_type: Any, *args: Any, **kwargs: Any) -> Any:
            if event_type is EventType.EXTRACTION_SUCCEEDED:
                msg = "event log down"
                raise OSError(msg)
            return real_emit(event_type, *args, **kwargs)

        monkeypatch.setattr(log, "emit", _emit)
        extractor = _FakeExtractor(
            _result_with([EntityDraft(entity_type="Device", name="Quillon Gasket")])
        )

        assert run_memory_extraction(
            registry, extractor, "doc-ok", "text", requested_by="test"
        ) == (1, 0)
