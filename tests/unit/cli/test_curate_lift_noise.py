"""``trellis curate lift-noise``: the governed way out of a noise demotion (#1456)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

import trellis.mutate.handlers.content_tags as ct_mod
from tests.cli_output import plain
from trellis.classify.feedback import apply_noise_tags
from trellis.ingest_corpus.models import chunk_doc_id
from trellis.mutate.commands import Operation
from trellis.mutate.immutable_core import (
    DESTRUCTIVE_OPERATIONS,
    requires_admin_scope,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli import curate as curate_cli
from trellis_cli.exit_codes import EXIT_OK, EXIT_STORE, EXIT_VALIDATION
from trellis_cli.main import app

runner = CliRunner()


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    reg = StoreRegistry(stores_dir=stores)
    monkeypatch.setattr(curate_cli, "_get_registry", lambda: reg)
    return reg


def _put(
    reg: StoreRegistry,
    doc_id: str,
    metadata: dict[str, Any] | None = None,
    *,
    vector: bool = True,
) -> None:
    reg.knowledge.document_store.put(doc_id, f"content of {doc_id}", metadata or {})
    if vector:
        reg.knowledge.vector_store.upsert(doc_id, [1.0, 0.0, 0.5], metadata or {})


def _demoted(reg: StoreRegistry, doc_id: str, **metadata: Any) -> dict[str, Any]:
    _put(reg, doc_id, {"content_tags": {"domain": ["orders-api"]}, **metadata})
    assert (
        apply_noise_tags(
            [doc_id], reg.knowledge.document_store, reg.knowledge.vector_store
        ).updated
        == 1
    )
    row = reg.knowledge.document_store.get(doc_id)
    assert row is not None
    return row


def _tags(reg: StoreRegistry, doc_id: str, plane: str = "doc") -> Any:
    store = (
        reg.knowledge.document_store if plane == "doc" else reg.knowledge.vector_store
    )
    row = store.get(doc_id)
    assert row is not None, doc_id
    return (row.get("metadata") or {}).get("content_tags")


def _events(reg: StoreRegistry) -> list[Any]:
    return reg.operational.event_log.get_events(
        event_type=EventType.CONTENT_TAGS_NOISE_LIFTED, limit=50
    )


def _text(*argv: str) -> Any:
    return runner.invoke(app, ["curate", "lift-noise", *argv])


def _json(*argv: str) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(app, ["curate", "lift-noise", *argv, "--format", "json"])
    return result.exit_code, json.loads(result.stdout.strip())


class TestLift:
    def test_lifts_both_planes_metadata_only_and_audits_the_reason(
        self, registry: StoreRegistry
    ) -> None:
        before = _demoted(registry, "doc-a")
        demoted_tags = before["metadata"]["content_tags"]

        code, body = _json("doc-a", "--reason", "author reviewed it")

        assert code == EXIT_OK, body
        assert body["status"] == "success"
        assert body["doc_id"] == "doc-a"
        assert body["signal_quality"] == "standard"
        assert body["lifted_chunk_ids"] == []
        assert body["vector_mirror"] == "synced"
        tags = _tags(registry, "doc-a")
        assert tags["signal_quality"] == "standard"
        assert tags["domain"] == ["orders-api"]  # every other facet is the row's
        for stamp in ("classified_at", "importance_scored_at"):
            assert tags[stamp] > demoted_tags[stamp]
        assert _tags(registry, "doc-a", "vec")["signal_quality"] == "standard"
        after = registry.knowledge.document_store.get("doc-a")
        assert after["updated_at"] == before["updated_at"]
        assert after["content"] == before["content"]

        events = _events(registry)
        assert len(events) == 1
        payload = events[0].payload
        assert payload["doc_id"] == "doc-a"
        assert payload["reason"] == "author reviewed it"
        assert payload["previous_signal_quality"] == "noise"
        assert payload["signal_quality"] == "standard"
        assert payload["requested_by"] == "cli:lift-noise"
        assert payload["command_id"] == body["command_id"]
        executed = registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED, limit=10
        )
        assert [e.payload["operation"] for e in executed] == ["content_tags.lift_noise"]

    def test_a_parent_lifts_its_demoted_chunks_with_it(
        self, registry: StoreRegistry
    ) -> None:
        _demoted(registry, "doc-p", chunk_count=3)
        c0, c1, c2 = (chunk_doc_id("doc-p", i) for i in range(3))
        _demoted(registry, c0)
        _put(registry, c1, {"content_tags": {"signal_quality": "low"}})
        _demoted(registry, c2)

        code, body = _json("doc-p", "--reason", "r")

        assert code == EXIT_OK, body
        assert body["lifted_chunk_ids"] == [c0, c2]
        assert body["doc_lifted"] is True
        assert body["unfinished_ids"] is None
        assert _tags(registry, c0)["signal_quality"] == "standard"
        assert _tags(registry, c2, "vec")["signal_quality"] == "standard"
        assert _tags(registry, c1) == {"signal_quality": "low"}  # not noise: untouched

    def test_a_part_way_failure_names_what_is_unfinished(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _demoted(registry, "doc-p", chunk_count=2)
        c0, c1 = chunk_doc_id("doc-p", 0), chunk_doc_id("doc-p", 1)
        _demoted(registry, c0)
        _demoted(registry, c1)
        real = ct_mod.put_document
        calls = {"n": 0}

        def flaky(*args: Any, **kwargs: Any) -> Any:
            calls["n"] += 1
            if calls["n"] == 2:
                msg = "store went away"
                raise RuntimeError(msg)
            return real(*args, **kwargs)

        monkeypatch.setattr(ct_mod, "put_document", flaky)
        code, body = _json("doc-p", "--reason", "r")
        assert code != EXIT_OK
        assert body["status"] == "failed"
        assert body["doc_lifted"] is True
        assert body["lifted_chunk_ids"] == []
        assert body["unfinished_ids"] == [c0, c1]

        monkeypatch.setattr(ct_mod, "put_document", real)
        code, body = _json("doc-p", "--reason", "r")
        assert code == EXIT_OK, body
        assert body["doc_lifted"] is False
        assert body["lifted_chunk_ids"] == [c0, c1]

    def test_a_chunk_id_lifts_that_chunk_alone(self, registry: StoreRegistry) -> None:
        _demoted(registry, "doc-p", chunk_count=2)
        c0, c1 = chunk_doc_id("doc-p", 0), chunk_doc_id("doc-p", 1)
        _demoted(registry, c0)
        _demoted(registry, c1)

        code, body = _json(c1, "--reason", "r")

        assert code == EXIT_OK, body
        assert body["lifted_chunk_ids"] == []
        assert _tags(registry, c1)["signal_quality"] == "standard"
        assert _tags(registry, c0)["signal_quality"] == "noise"
        assert _tags(registry, "doc-p")["signal_quality"] == "noise"

    @pytest.fixture
    def emit_fails(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The CONTENT_TAGS_NOISE_LIFTED emit raises; every other emit lands."""
        log_type = type(registry.operational.event_log)
        real_emit = log_type.emit

        def emit(self: Any, event_type: Any, *args: Any, **kwargs: Any) -> Any:
            if event_type == EventType.CONTENT_TAGS_NOISE_LIFTED:
                msg = "event log full"
                raise RuntimeError(msg)
            return real_emit(self, event_type, *args, **kwargs)

        monkeypatch.setattr(log_type, "emit", emit)

    @pytest.mark.usefixtures("emit_fails")
    def test_an_unrecorded_lift_exits_non_zero_in_json(
        self, registry: StoreRegistry
    ) -> None:
        _demoted(registry, "doc-a")
        code, body = _json("doc-a", "--reason", "r")
        assert code == EXIT_STORE, body
        assert body["status"] == "not_recorded"
        assert body["lift_recorded"] is False
        assert [w for w in body["warnings"] if w.startswith("noise_lift_not_recorded")]
        assert body["doc_lifted"] is None  # no event records it
        assert _tags(registry, "doc-a")["signal_quality"] == "standard"

    @pytest.mark.usefixtures("emit_fails")
    def test_an_unrecorded_lift_exits_non_zero_in_text(
        self, registry: StoreRegistry
    ) -> None:
        _demoted(registry, "doc-a")
        result = _text("doc-a", "--reason", "r")
        assert result.exit_code == EXIT_STORE, result.output
        out = plain(result.output)
        assert "Lift not recorded:" in out
        assert "noise_lift_not_recorded" in out

    def test_a_recorded_lift_says_so_in_json(self, registry: StoreRegistry) -> None:
        _demoted(registry, "doc-a")
        code, body = _json("doc-a", "--reason", "r")
        assert code == EXIT_OK, body
        assert body["status"] == "success"
        assert body["lift_recorded"] is True

    def test_text_output_names_the_lift(self, registry: StoreRegistry) -> None:
        _demoted(registry, "doc-[x]")
        result = _text("doc-[x]", "--reason", "r")
        assert result.exit_code == EXIT_OK, result.output
        assert "doc-[x]" in plain(result.output)


class TestRefusals:
    @pytest.mark.parametrize(
        "tags",
        [
            {"signal_quality": "standard"},
            {"signal_quality": "low"},
            {"domain": ["orders-api"]},
            None,
        ],
    )
    def test_a_document_that_is_not_noise_is_refused_in_both_formats(
        self, registry: StoreRegistry, tags: dict[str, Any] | None
    ) -> None:
        metadata = {} if tags is None else {"content_tags": tags}
        _put(registry, "doc-a", metadata)
        before = registry.knowledge.document_store.get("doc-a")

        text = _text("doc-a", "--reason", "r")
        code, body = _json("doc-a", "--reason", "r")

        assert text.exit_code == code == EXIT_VALIDATION, text.output
        assert body["status"] == "rejected"
        assert body["signal_quality"] is None
        assert registry.knowledge.document_store.get("doc-a") == before
        assert _events(registry) == []

    def test_a_missing_document_is_refused(self, registry: StoreRegistry) -> None:
        text = _text("doc-none", "--reason", "r")
        code, body = _json("doc-none", "--reason", "r")
        assert text.exit_code == code == EXIT_VALIDATION
        assert body["status"] == "rejected"
        assert _events(registry) == []

    def test_a_second_lift_is_refused(self, registry: StoreRegistry) -> None:
        _demoted(registry, "doc-a")
        assert _json("doc-a", "--reason", "r")[0] == EXIT_OK
        code, _ = _json("doc-a", "--reason", "again")
        assert code == EXIT_VALIDATION
        assert len(_events(registry)) == 1

    def test_an_empty_reason_is_refused(self, registry: StoreRegistry) -> None:
        _demoted(registry, "doc-a")
        code, _ = _json("doc-a", "--reason", "  ")
        assert code == EXIT_VALIDATION
        assert _tags(registry, "doc-a")["signal_quality"] == "noise"


def test_the_operation_needs_the_admin_scope_on_generic_surfaces() -> None:
    assert Operation.CONTENT_TAGS_LIFT_NOISE in DESTRUCTIVE_OPERATIONS
    assert requires_admin_scope(Operation.CONTENT_TAGS_LIFT_NOISE)
