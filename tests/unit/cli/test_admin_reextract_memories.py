"""Tests for ``trellis admin reextract-memories``.

Real SQLite stores in a tmp config/data dir and the real save-memory extractor
built by ``build_memory_extractor``; only the LLM client is a fake, installed
through the registry instance's ``build_llm_client``. No real model is called.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.extract.memory_ingest_hook import MEMORY_EXTRACTION_FLAG
from trellis.extract.memory_reextract import REQUESTED_BY
from trellis.extract.telemetry import reset_extraction_failure_state
from trellis.llm.types import STOP_REASON_MAX_TOKENS, LLMResponse, TokenUsage
from trellis.ops.write_health import summarize_backend_health
from trellis.stores.base.event_log import Event, EventType
from trellis_cli.admin import admin_app
from trellis_cli.analyze import analyze_app
from trellis_cli.stores import _get_registry, _reset_registry

runner = CliRunner()

_ONE_PERSON = json.dumps(
    {
        "entities": [
            {"entity_type": "Person", "name": "Ada Example", "confidence": 0.9}
        ],
        "edges": [],
    }
)


class _FakeLLM:
    """Records every call; answers with a preset reply or raises."""

    def __init__(
        self,
        content: str = _ONE_PERSON,
        *,
        boom: bool = False,
        stop_reason: str | None = None,
    ) -> None:
        self.calls = 0
        self.texts: list[str] = []
        self._content = content
        self._boom = boom
        self._stop_reason = stop_reason

    async def generate(self, **kwargs: Any) -> LLMResponse:
        self.calls += 1
        self.texts.append(json.dumps([m.content for m in kwargs["messages"]]))
        if self._boom:
            msg = "fake transport down"
            raise RuntimeError(msg)
        return LLMResponse(
            content=self._content,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
            stop_reason=self._stop_reason,
        )


@pytest.fixture
def cli_env(tmp_path, monkeypatch) -> None:
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    reset_extraction_failure_state()
    init = runner.invoke(admin_app, ["init"])
    assert init.exit_code == 0, init.output
    _reset_registry()
    yield
    reset_extraction_failure_state()
    _reset_registry()


@pytest.fixture
def fake_llm(cli_env: None, monkeypatch) -> _FakeLLM:
    llm = _FakeLLM()
    _install(monkeypatch, llm)
    return llm


def _install(monkeypatch, llm: _FakeLLM | None) -> None:
    """Patch the CLI's cached registry instance, never the class (playbook 12)."""
    monkeypatch.setattr(
        _get_registry(), "build_llm_client", lambda *, consumer=None: llm
    )


def _seed(
    doc_id: str,
    content: str = "Met Ada Example about the widget plan.",
    *,
    metadata: dict[str, Any] | None = None,
    stored_event: bool = True,
    lost_kind: str | None = "max_tokens_reached",
    hours_ago: float = 1.0,
) -> None:
    """A stored memory, its MEMORY_STORED row, and (by default) a loss row."""
    registry = _get_registry()
    registry.knowledge.document_store.put(doc_id, content, metadata or {})
    log = registry.operational.event_log
    at = datetime.now(tz=UTC) - timedelta(hours=hours_ago)
    if stored_event:
        log.append(
            Event(
                event_type=EventType.MEMORY_STORED,
                source="mcp:save_memory",
                entity_id=doc_id,
                entity_type="document",
                occurred_at=at,
                payload={"doc_id": doc_id},
            )
        )
    if lost_kind is not None:
        log.append(
            Event(
                event_type=EventType.EXTRACTION_FAILED,
                source="extraction_failure_helper",
                occurred_at=at + timedelta(seconds=1),
                payload={
                    "failure_kind": lost_kind,
                    "source_hint": "save_memory",
                    "document_id": doc_id,
                },
            )
        )


def _invoke(*args: str) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(admin_app, ["reextract-memories", "--format", "json", *args])
    return result.exit_code, json.loads(result.stdout)


def _statuses(payload: dict[str, Any]) -> dict[str, str]:
    return {row["doc_id"]: row["status"] for row in payload["documents"]}


def _node_count() -> int:
    return _get_registry().knowledge.graph_store.count_nodes()


def _raw_row(doc_id: str) -> tuple[Any, ...]:
    store = _get_registry().knowledge.document_store
    return tuple(
        store._get_conn()
        .execute("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        .fetchone()
    )


class TestRegistration:
    def test_command_registered_on_admin_app(self) -> None:
        names = [cmd.name for cmd in admin_app.registered_commands]
        assert "reextract-memories" in names


class TestSelection:
    def test_no_selection_is_a_validation_error_in_both_formats(
        self, cli_env: None
    ) -> None:
        text = runner.invoke(admin_app, ["reextract-memories"])
        as_json = runner.invoke(admin_app, ["reextract-memories", "--format", "json"])
        assert text.exit_code == as_json.exit_code == 2
        assert json.loads(as_json.stdout)["status"] == "error"

    def test_lost_selects_exactly_what_analyze_health_reports(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", hours_ago=5)
        _seed("mem-b", hours_ago=3)
        _seed("mem-c", hours_ago=2)
        # Not a loss: an exempt kind alone, and another path's row.
        _seed("mem-ok", lost_kind="model_identity_missing")
        log = _get_registry().operational.event_log
        log.append(
            Event(
                event_type=EventType.EXTRACTION_FAILED,
                source="extraction_failure_helper",
                payload={
                    "failure_kind": "parse_error",
                    "source_hint": "trace",
                    "document_id": "trace-doc",
                },
            )
        )
        # Repaired earlier: its own success row after the loss clears it.
        log.append(
            Event(
                event_type=EventType.EXTRACTION_SUCCEEDED,
                source="memory_extraction",
                entity_id="mem-b",
                payload={
                    "document_id": "mem-b",
                    "source_hint": "save_memory",
                    "requested_by": "mcp:save_memory",
                    "commands_succeeded": 1,
                    "commands_refused": 0,
                },
            )
        )

        health = runner.invoke(
            analyze_app, ["health", "--format", "json", "--no-meta-trace"]
        )
        assert health.exit_code == 0, health.output
        reported = json.loads(health.stdout)["memory_extraction"]["lost_document_ids"]

        code, payload = _invoke("--lost")

        assert code == 0
        assert reported == ["mem-c", "mem-a"]
        assert [row["doc_id"] for row in payload["documents"]] == reported
        assert fake_llm.calls == 0

    def test_limit_caps_the_documents_considered(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        for name in ("mem-a", "mem-b", "mem-c"):
            _seed(name)
        code, payload = _invoke(
            "--doc-id",
            "mem-a",
            "--doc-id",
            "mem-b",
            "--doc-id",
            "mem-c",
            "--limit",
            "2",
        )
        assert code == 0
        assert list(_statuses(payload)) == ["mem-a", "mem-b"]
        assert payload["totals"]["not_considered"] == 1


class TestDryRun:
    def test_dry_run_sends_and_writes_nothing_and_states_the_basis(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", "x" * 30)
        _seed("mem-b", "y" * 12)
        before = _node_count()

        code, payload = _invoke("--doc-id", "mem-a", "--doc-id", "mem-b")

        assert code == 0
        assert payload["dry_run"] is True
        assert set(_statuses(payload).values()) == {"would_reextract"}
        assert payload["totals"]["eligible_documents"] == 2
        assert payload["totals"]["eligible_characters"] == 42
        assert fake_llm.calls == 0
        assert _node_count() == before


class TestApply:
    def test_reextracts_through_the_save_path_and_counts_what_it_wrote(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a")

        code, payload = _invoke("--doc-id", "mem-a", "--apply")

        assert code == 0
        (row,) = payload["documents"]
        assert row["status"] == "reextracted"
        assert row["entities_written"] == 1
        assert payload["totals"]["entities_written"] == 1
        assert fake_llm.calls == 1
        graph = _get_registry().knowledge.graph_store
        linked = [
            n
            for n in graph.query(limit=100)
            if "mem-a" in (n.get("document_ids") or [])
        ]
        assert len(linked) == 1
        # The draft policy's claim floor, so the save path ran.
        assert linked[0]["properties"]["extraction_status"] == "unconfirmed"
        executed = _get_registry().operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED, limit=100
        )
        # Through the governed executor, attributed to the repair.
        assert any(
            (e.payload or {}).get("requested_by") == REQUESTED_BY for e in executed
        )

    def test_a_second_apply_is_skipped_and_mints_nothing(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a")
        first_code, _ = _invoke("--doc-id", "mem-a", "--apply")
        after_first = _node_count()

        code, payload = _invoke("--doc-id", "mem-a", "--apply")

        assert first_code == 0
        assert code == 0
        assert _statuses(payload) == {"mem-a": "skipped_not_lost"}
        assert _node_count() == after_first
        assert fake_llm.calls == 1

    def test_force_reextracts_a_document_that_has_entities(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a")
        _invoke("--doc-id", "mem-a", "--apply")

        code, payload = _invoke("--doc-id", "mem-a", "--apply", "--force")

        assert code == 0
        assert _statuses(payload) == {"mem-a": "reextracted"}
        assert fake_llm.calls == 2

    def test_an_anchor_node_at_the_document_id_counts_as_extracted(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        # Not lost (no loss row), so a link means an earlier pass ran.
        _seed("mem-a", lost_kind=None)
        _get_registry().knowledge.graph_store.upsert_node(
            "mem-a", "CreativeWork", {"name": "anchor"}
        )
        code, payload = _invoke("--doc-id", "mem-a", "--apply")
        assert code == 0
        assert _statuses(payload) == {"mem-a": "skipped_has_entities"}
        assert fake_llm.calls == 0

    def test_the_document_row_is_byte_identical_after_apply(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", metadata={"title": "t", "content_tags": {"domain": ["demo"]}})
        before = _raw_row("mem-a")

        code, payload = _invoke("--doc-id", "mem-a", "--apply")

        assert code == 0
        assert _statuses(payload) == {"mem-a": "reextracted"}
        assert _raw_row("mem-a") == before

    def test_health_stops_counting_a_repaired_document(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", hours_ago=2)
        _seed("mem-b", hours_ago=1)
        log = _get_registry().operational.event_log
        assert summarize_backend_health(
            log, days=7
        ).memory_extraction.lost_document_ids == [
            "mem-b",
            "mem-a",
        ]

        code, _ = _invoke("--doc-id", "mem-a", "--apply")

        extraction = summarize_backend_health(log, days=7).memory_extraction
        assert code == 0
        assert extraction.lost_document_ids == ["mem-b"]
        assert extraction.lost_documents == 1
        assert extraction.lost_extractions == 1
        assert extraction.repaired_documents == 1
        assert extraction.lost_by_kind == {"max_tokens_reached": 1}

    def test_a_conversation_gets_the_conversation_participant_filter(
        self, cli_env: None, monkeypatch
    ) -> None:
        # "You" is a speaker label: dropped by the draft policy, never minted.
        llm = _FakeLLM(
            json.dumps(
                {
                    "entities": [
                        {"entity_type": "Person", "name": "You", "confidence": 0.9},
                        {
                            "entity_type": "Person",
                            "name": "Ada Example",
                            "confidence": 0.9,
                        },
                    ],
                    "edges": [],
                }
            )
        )
        _install(monkeypatch, llm)
        _seed("conversation:demo:c1", "**You:** hi\n\n**Claude:** hello Ada Example")

        code, payload = _invoke("--doc-id", "conversation:demo:c1", "--apply")

        assert code == 0
        (row,) = payload["documents"]
        assert row["status"] == "reextracted"
        assert row["entities_written"] == 1


class TestRefusals:
    @pytest.mark.parametrize(
        ("doc_id", "kwargs", "status"),
        [
            ("mem-none", None, "refused_not_found"),
            ("parent#chunk-0", {}, "refused_chunk"),
            ("capture:demo:abc", {}, "refused_capture"),
            ("doc-plain", {"stored_event": False}, "refused_not_a_memory"),
            (
                "mem-arch",
                {"metadata": {"lifecycle": {"state": "archived"}}},
                "refused_archived",
            ),
            (
                "mem-sup",
                {
                    "metadata": {
                        "lifecycle": {"state": "superseded", "superseded_by": "x"}
                    }
                },
                "refused_superseded",
            ),
            (
                "mem-lab",
                {"metadata": {"data_classification": {"sensitivity": "confidential"}}},
                "refused_labelled",
            ),
        ],
    )
    def test_each_refusal_has_its_reason_and_sends_nothing(
        self,
        cli_env: None,
        fake_llm: _FakeLLM,
        doc_id: str,
        kwargs: dict[str, Any] | None,
        status: str,
    ) -> None:
        if kwargs is not None:
            _seed(doc_id, **kwargs)
        before = _node_count()

        code, payload = _invoke("--doc-id", doc_id, "--apply")

        assert code == 0
        assert _statuses(payload) == {doc_id: status}
        assert fake_llm.calls == 0
        assert _node_count() == before

    def test_a_full_link_scan_cannot_prove_absence(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", lost_kind=None)
        _get_registry().knowledge.graph_store.upsert_node(
            "other", "Person", {"name": "o"}, document_ids=["elsewhere"]
        )
        code, payload = _invoke(
            "--doc-id", "mem-a", "--apply", "--graph-scan-limit", "1"
        )
        assert code == 0
        assert _statuses(payload) == {"mem-a": "refused_link_check_truncated"}
        assert fake_llm.calls == 0


class TestFailures:
    def _assert_failed(self, doc_id: str, status: str) -> None:
        text = runner.invoke(
            admin_app, ["reextract-memories", "--doc-id", doc_id, "--apply"]
        )
        code, payload = _invoke("--doc-id", doc_id, "--apply")
        assert code == 5
        assert text.exit_code == code
        assert payload["status"] == "partial"
        assert _statuses(payload) == {doc_id: status}
        assert payload["totals"]["failed"] == 1

    def test_extraction_flag_off(
        self, cli_env: None, fake_llm: _FakeLLM, monkeypatch
    ) -> None:
        monkeypatch.delenv(MEMORY_EXTRACTION_FLAG)
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_extraction_disabled")
        assert fake_llm.calls == 0

    def test_no_llm_client(self, cli_env: None, monkeypatch) -> None:
        _install(monkeypatch, None)
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_extractor_unavailable")

    def test_an_unparseable_reply_reports_the_hooks_kind_and_emits_it(
        self, cli_env: None, monkeypatch
    ) -> None:
        _install(monkeypatch, _FakeLLM('{"entities": [{"na'))
        _seed("mem-a", lost_kind=None)
        self._assert_failed("mem-a", "failed_parse_error")
        rows = _get_registry().operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED, limit=10
        )
        assert {(r.payload or {}).get("document_id") for r in rows} == {"mem-a"}

    def test_a_reply_cut_off_at_the_cap(self, cli_env: None, monkeypatch) -> None:
        _install(
            monkeypatch,
            _FakeLLM('{"entities": [{"na', stop_reason=STOP_REASON_MAX_TOKENS),
        )
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_max_tokens_reached")

    def test_a_client_that_raises(self, cli_env: None, monkeypatch) -> None:
        """The raised call writes its own ``model_error`` row (#1439)."""
        _install(monkeypatch, _FakeLLM(boom=True))
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_model_error")

    def test_an_extractor_that_raises_without_a_row(
        self, cli_env: None, monkeypatch
    ) -> None:
        """A raise no row records keeps the module's own kind."""
        from trellis.extract.hybrid import HybridJSONExtractor

        async def _raising(self: Any, raw: Any, **kwargs: Any) -> Any:
            msg = "resolver broke"
            raise RuntimeError(msg)

        llm = _FakeLLM()
        _install(monkeypatch, llm)
        monkeypatch.setattr(HybridJSONExtractor, "extract", _raising)
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_extractor_raised")
        assert llm.calls == 0

    def test_a_reply_with_no_drafts(self, cli_env: None, monkeypatch) -> None:
        _install(monkeypatch, _FakeLLM(json.dumps({"entities": [], "edges": []})))
        _seed("mem-a")
        self._assert_failed("mem-a", "failed_no_drafts")

    def test_one_failure_does_not_stop_the_rest(
        self, cli_env: None, monkeypatch
    ) -> None:
        llm = _FakeLLM()
        replies = iter(['{"entities": [{"na', _ONE_PERSON])

        async def generate(**kwargs: Any) -> LLMResponse:
            llm.calls += 1
            return LLMResponse(content=next(replies), model="fake-model")

        llm.generate = generate  # type: ignore[method-assign]
        _install(monkeypatch, llm)
        _seed("mem-a")
        _seed("mem-b")

        code, payload = _invoke("--doc-id", "mem-a", "--doc-id", "mem-b", "--apply")

        assert code == 5
        assert _statuses(payload) == {
            "mem-a": "failed_parse_error",
            "mem-b": "reextracted",
        }


class TestTextOutput:
    def test_text_names_each_document_and_the_totals(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-[a]")
        result = runner.invoke(admin_app, ["reextract-memories", "--doc-id", "mem-[a]"])
        assert result.exit_code == 0
        # Escaped: Rich would otherwise eat "[a]" as markup.
        out = plain(result.stdout)
        assert "mem-[a]" in out
        assert "would_reextract" in out


_TRUNCATED = '{"entities": [{"entity_ty'


def _save(doc_id: str, content: str, llm: _FakeLLM, monkeypatch) -> tuple[int, int]:
    """Store a memory and run the save path's own extraction over it."""
    from trellis.extract.memory_ingest_hook import (
        build_memory_extractor,
        run_memory_extraction,
    )

    registry = _get_registry()
    _install(monkeypatch, llm)
    registry.knowledge.document_store.put(doc_id, content, {})
    registry.operational.event_log.emit(
        EventType.MEMORY_STORED,
        source="mcp:save_memory",
        entity_id=doc_id,
        entity_type="document",
        payload={"doc_id": doc_id},
    )
    extractor = build_memory_extractor(registry, opt_in=True)
    assert extractor is not None
    return run_memory_extraction(
        registry, extractor, doc_id, content, requested_by="mcp:save_memory"
    )


def _lose(doc_id: str, monkeypatch) -> None:
    """A real loss: the save path's extraction over a reply cut off at the cap."""
    llm = _FakeLLM(_TRUNCATED, stop_reason=STOP_REASON_MAX_TOKENS)
    assert _save(doc_id, "Met Ada Example about the plan.", llm, monkeypatch) == (0, 0)
    assert llm.calls == 1
    assert doc_id in _lost_ids()


def _lost_ids() -> list[str]:
    log = _get_registry().operational.event_log
    return summarize_backend_health(log, days=7).memory_extraction.lost_document_ids


def _executor():
    from trellis.mutate import build_curate_executor

    return build_curate_executor(_get_registry(), clearance="restricted")


def _create(args: dict[str, Any], requested_by: str = "mcp:execute_mutation") -> None:
    from trellis.mutate.commands import Command, CommandStatus, Operation

    result = _executor().execute(
        Command(operation=Operation.ENTITY_CREATE, args=args, requested_by=requested_by)
    )
    assert result.status is CommandStatus.SUCCESS


class TestForeignWritesNeitherHideNorBlockALoss:
    """#1446 review: an entity linked by another writer is not a repair.

    Each case: a real loss, then a write that links an entity to the document
    without being its extraction. The document must stay lost, and the command
    must still repair it rather than skip it as already extracted.
    """

    def test_a_lost_document_with_a_link_is_flagged_in_the_dry_run(
        self, cli_env: None, monkeypatch
    ) -> None:
        _lose("mem-d", monkeypatch)
        _lose("mem-e", monkeypatch)
        _create({"entity_type": "Concept", "name": "x", "document_ids": ["mem-d"]})

        code, payload = _invoke("--lost")

        assert code == 0
        assert _statuses(payload) == {
            "mem-d": "would_reextract",
            "mem-e": "would_reextract",
        }
        flagged = {
            row["doc_id"]: row["linked_entities"] for row in payload["documents"]
        }
        assert flagged == {"mem-d": True, "mem-e": False}

    def _assert_still_lost_and_repairable(self, doc_id: str, monkeypatch) -> None:
        assert doc_id in _lost_ids()
        llm = _FakeLLM()
        _install(monkeypatch, llm)

        code, payload = _invoke("--doc-id", doc_id, "--apply")

        assert code == 0
        assert _statuses(payload) == {doc_id: "reextracted"}
        assert llm.calls == 1
        assert doc_id not in _lost_ids()

    def test_save_knowledge_with_the_memory_as_evidence(
        self, cli_env: None, monkeypatch
    ) -> None:
        import trellis.mcp.server as server_mod
        import trellis.mcp.wiring as wiring_mod
        from tests.unit.mcp.conftest import unwrap_tool

        _lose("mem-d", monkeypatch)
        monkeypatch.setattr(wiring_mod, "_registry", _get_registry())
        reply = unwrap_tool(server_mod.save_knowledge)(
            "Widget plan", evidence_ref="mem-d"
        )
        assert "mem-d" in reply

        self._assert_still_lost_and_repairable("mem-d", monkeypatch)

    def test_a_caller_entity_create_naming_the_memory(
        self, cli_env: None, monkeypatch
    ) -> None:
        _lose("mem-d", monkeypatch)
        _create({"entity_type": "Concept", "name": "x", "document_ids": ["mem-d"]})

        self._assert_still_lost_and_repairable("mem-d", monkeypatch)

    def test_another_memorys_reply_naming_it_as_an_entity_id(
        self, cli_env: None, monkeypatch
    ) -> None:
        _lose("mem-d", monkeypatch)
        reply = json.dumps(
            {
                "entities": [
                    {
                        "entity_id": "mem-d",
                        "entity_type": "CreativeWork",
                        "name": "the earlier note",
                        "confidence": 0.9,
                    }
                ],
                "edges": [],
            }
        )
        written = _save(
            "mem-m", "Follow-up to note mem-d.", _FakeLLM(reply), monkeypatch
        )
        assert written[0] >= 1

        self._assert_still_lost_and_repairable("mem-d", monkeypatch)

    def test_an_upsert_carrying_an_old_link_forward(
        self, cli_env: None, monkeypatch
    ) -> None:
        _create(
            {
                "entity_id": "ent-e",
                "entity_type": "Concept",
                "name": "e",
                "document_ids": ["mem-d"],
            },
            requested_by="test",
        )
        _lose("mem-d", monkeypatch)
        # A later upsert of E without document_ids carries the link forward.
        _create(
            {"entity_id": "ent-e", "entity_type": "Concept", "name": "e2"},
            requested_by="other",
        )

        self._assert_still_lost_and_repairable("mem-d", monkeypatch)


class TestIdempotenceRestsOnTheSuccessRow:
    def test_a_resolved_only_repair_clears_the_loss_and_is_not_resent(
        self, cli_env: None, monkeypatch
    ) -> None:
        # The reply only names an entity that already exists: an upsert, no
        # fresh mint and no new document link.
        _get_registry().knowledge.graph_store.upsert_node(
            "ent-x", "Person", {"name": "Ada Example"}
        )
        _seed("mem-a")
        reply = json.dumps(
            {
                "entities": [
                    {
                        "entity_id": "ent-x",
                        "entity_type": "Person",
                        "name": "Ada Example",
                        "confidence": 0.9,
                    }
                ],
                "edges": [],
            }
        )
        llm = _FakeLLM(reply)
        _install(monkeypatch, llm)

        first_code, first = _invoke("--doc-id", "mem-a", "--apply")
        code, second = _invoke("--doc-id", "mem-a", "--apply")
        lost_code, by_lost = _invoke("--lost", "--apply")

        assert first_code == code == lost_code == 0
        assert _statuses(first) == {"mem-a": "reextracted"}
        assert "mem-a" not in _lost_ids()
        assert _statuses(second) == {"mem-a": "skipped_not_lost"}
        assert by_lost["documents"] == []
        assert llm.calls == 1

    def test_a_fresh_mint_repair_is_not_resent_by_lost(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a")
        _invoke("--lost", "--apply")
        after_first = _node_count()

        code, payload = _invoke("--lost", "--apply")

        assert code == 0
        assert payload["documents"] == []
        assert _node_count() == after_first
        assert fake_llm.calls == 1

    def test_a_loss_after_a_repair_is_selected_and_repaired_again(
        self, cli_env: None, monkeypatch
    ) -> None:
        _lose("mem-d", monkeypatch)
        _install(monkeypatch, _FakeLLM())
        assert _statuses(_invoke("--doc-id", "mem-d", "--apply")[1]) == {
            "mem-d": "reextracted"
        }
        assert "mem-d" not in _lost_ids()
        # A later pass over the same document is lost again; its entities from
        # the repair do not hide it or block the next repair.
        log = _get_registry().operational.event_log
        log.append(
            Event(
                event_type=EventType.EXTRACTION_FAILED,
                source="extraction_failure_helper",
                payload={
                    "failure_kind": "parse_error",
                    "source_hint": "save_memory",
                    "document_id": "mem-d",
                },
            )
        )
        assert "mem-d" in _lost_ids()

        code, payload = _invoke("--lost")

        assert code == 0
        assert _statuses(payload) == {"mem-d": "would_reextract"}

    def test_a_document_never_extracted_is_eligible_by_doc_id(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        # A corpus document synced without --extract: no loss, no success,
        # no link.
        _seed("corpus:demo:notes.md", lost_kind=None)

        code, payload = _invoke("--doc-id", "corpus:demo:notes.md", "--apply")

        assert code == 0
        assert _statuses(payload) == {"corpus:demo:notes.md": "reextracted"}

    def test_a_lost_document_with_an_anchor_node_is_repaired(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a")
        _get_registry().knowledge.graph_store.upsert_node(
            "mem-a", "CreativeWork", {"name": "anchor"}
        )
        code, payload = _invoke(
            "--doc-id", "mem-a", "--apply", "--graph-scan-limit", "1"
        )
        assert code == 0
        assert _statuses(payload) == {"mem-a": "reextracted"}


class TestOptionsArePinned:
    def test_lost_honours_days(self, cli_env: None, fake_llm: _FakeLLM) -> None:
        _seed("mem-old", hours_ago=24 * 10)
        _seed("mem-new", hours_ago=1)

        _, week = _invoke("--lost")
        _, fortnight = _invoke("--lost", "--days", "14")
        _, one_day = _invoke("--lost", "--days", "1")

        assert list(_statuses(week)) == ["mem-new"]
        assert list(_statuses(fortnight)) == ["mem-new", "mem-old"]
        assert list(_statuses(one_day)) == ["mem-new"]

    def test_a_dry_run_refuses_a_labelled_document_and_leaves_it_out_of_the_basis(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed(
            "mem-lab",
            "x" * 50,
            metadata={"data_classification": {"sensitivity": "confidential"}},
        )
        _seed("mem-ok", "y" * 7)

        code, payload = _invoke("--doc-id", "mem-lab", "--doc-id", "mem-ok")

        assert code == 0
        assert _statuses(payload) == {
            "mem-lab": "refused_labelled",
            "mem-ok": "would_reextract",
        }
        assert payload["totals"]["eligible_documents"] == 1
        assert payload["totals"]["eligible_characters"] == 7


class TestSentCounts:
    def test_a_document_that_failed_before_the_send_is_not_counted_sent(
        self, cli_env: None, fake_llm: _FakeLLM, monkeypatch
    ) -> None:
        monkeypatch.delenv(MEMORY_EXTRACTION_FLAG)
        _seed("mem-a", "x" * 9)

        code, payload = _invoke("--doc-id", "mem-a", "--apply")
        text = runner.invoke(
            admin_app, ["reextract-memories", "--doc-id", "mem-a", "--apply"]
        )

        assert code == text.exit_code == 5
        assert _statuses(payload) == {"mem-a": "failed_extraction_disabled"}
        assert payload["totals"]["sent_documents"] == 0
        assert payload["totals"]["sent_characters"] == 0
        assert "Extraction sent: 0 document(s), 0 characters" in plain(text.stdout)

    def test_a_document_handed_to_the_extractor_is_counted_sent(
        self, cli_env: None, fake_llm: _FakeLLM
    ) -> None:
        _seed("mem-a", "Met Ada Example.")

        _, payload = _invoke("--doc-id", "mem-a", "--apply")
        _, dry = _invoke("--doc-id", "mem-a")

        assert payload["totals"]["sent_documents"] == 1
        assert payload["totals"]["sent_characters"] == len("Met Ada Example.")
        assert dry["totals"]["sent_documents"] == 0
