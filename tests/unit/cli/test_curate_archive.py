"""``trellis curate archive``: one document by id, same exit in both formats."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.mutate.policy_source import POLICY_FILENAME
from trellis.retrieve.lifecycle import declared_successor, is_archived
from trellis.schemas.classification import LIFECYCLE_KEY, Lifecycle
from trellis.schemas.enums import Enforcement, PolicyType
from trellis.schemas.policy import Policy, PolicyRule, PolicyScope
from trellis.stores.registry import StoreRegistry
from trellis_cli import curate as curate_cli
from trellis_cli.exit_codes import EXIT_OK, EXIT_POLICY, EXIT_VALIDATION
from trellis_cli.main import app

runner = CliRunner()

#: Ids Rich would rewrite unescaped: ``[x]`` is deleted as a tag and
#: ``:smile:`` becomes an emoji.
MARKUP_IDS = ["doc-[x]", "doc-:smile:"]


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    reg = StoreRegistry(stores_dir=stores)
    monkeypatch.setattr(curate_cli, "_get_registry", lambda: reg)
    return reg


def _put(
    reg: StoreRegistry, doc_id: str, metadata: dict[str, Any] | None = None
) -> None:
    reg.knowledge.document_store.put(doc_id, f"content of {doc_id}", metadata or {})


def _stamp(reg: StoreRegistry, doc_id: str, successor: str) -> None:
    stamp = Lifecycle(state="superseded", superseded_by=successor)
    _put(reg, doc_id, {LIFECYCLE_KEY: stamp.model_dump(mode="json")})


def _text(*argv: str) -> Any:
    return runner.invoke(app, ["curate", "archive", *argv])


def _json(*argv: str) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(app, ["curate", "archive", *argv, "--format", "json"])
    return result.exit_code, json.loads(result.stdout.strip())


class TestExitParity:
    def test_success_exits_zero_in_both_formats(self, registry: StoreRegistry) -> None:
        _put(registry, "doc-a")
        _put(registry, "doc-b")
        _stamp(registry, "doc-old", "doc-a")

        text = _text("doc-a", "--reason", "withdrawn")
        code, body = _json("doc-b", "--reason", "withdrawn")

        assert text.exit_code == code == EXIT_OK, text.output
        assert "archived doc-a" in plain(text.output)
        assert "cleared the superseded stamp naming it on doc-old" in plain(text.output)
        assert body["status"] == "success"
        assert body["doc_id"] == "doc-b"
        assert body["outcome"] == "archived"
        assert body["unsuperseded_target_ids"] == []
        assert is_archived(registry.knowledge.document_store.get("doc-a")["metadata"])
        assert is_archived(registry.knowledge.document_store.get("doc-b")["metadata"])

    def test_the_json_names_the_unsuperseded_target(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, "doc-a")
        _stamp(registry, "doc-old", "doc-a")

        code, body = _json("doc-a", "--reason", "withdrawn")

        assert code == EXIT_OK
        assert body["unsuperseded_target_ids"] == ["doc-old"]
        old = registry.knowledge.document_store.get("doc-old")
        assert declared_successor(old["metadata"]) is None

    def test_a_rerun_is_a_no_op_in_both_formats(self, registry: StoreRegistry) -> None:
        _put(registry, "doc-a")
        assert _text("doc-a", "--reason", "first").exit_code == EXIT_OK
        stored = registry.knowledge.document_store.get("doc-a")

        text = _text("doc-a", "--reason", "again")
        code, body = _json("doc-a", "--reason", "again")

        assert text.exit_code == code == EXIT_OK
        assert "already archived; nothing changed" in plain(text.output)
        assert body["outcome"] == "already_archived"
        assert registry.knowledge.document_store.get("doc-a") == stored

    def test_a_missing_document_exits_validation_in_both_formats(
        self, registry: StoreRegistry
    ) -> None:
        text = _text("doc-absent", "--reason", "r")
        code, body = _json("doc-absent", "--reason", "r")

        assert text.exit_code == code == EXIT_VALIDATION
        assert "no document doc-absent" in plain(text.output)
        assert body["status"] == "rejected"
        assert "outcome" not in body

    def test_a_deny_policy_exits_policy_in_both_formats(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        _put(registry, "doc-a")
        policy = Policy(
            policy_id="pol-deny",
            policy_type=PolicyType.MUTATION,
            scope=PolicyScope(level="global"),
            rules=[PolicyRule(operation="*", condition="no", action="deny")],
            enforcement=Enforcement.ENFORCE,
        )
        (tmp_path / "stores" / POLICY_FILENAME).write_text(
            json.dumps({"policies": [policy.model_dump(mode="json")]}),
            encoding="utf-8",
        )

        text = _text("doc-a", "--reason", "r")
        code, body = _json("doc-a", "--reason", "r")

        assert text.exit_code == code == EXIT_POLICY, text.output
        assert body["status"] == "rejected"
        assert not is_archived(
            registry.knowledge.document_store.get("doc-a")["metadata"]
        )


@pytest.mark.parametrize("doc_id", MARKUP_IDS)
class TestMarkupIdsSurvive:
    def test_a_success_prints_the_id_verbatim(
        self, registry: StoreRegistry, doc_id: str
    ) -> None:
        _put(registry, doc_id)
        _stamp(registry, f"{doc_id}-old", doc_id)

        result = _text(doc_id, "--reason", "r")

        assert result.exit_code == EXIT_OK, result.output
        out = plain(result.output)
        assert f"archived {doc_id}" in out
        assert f"on {doc_id}-old" in out

    def test_a_refusal_prints_the_id_verbatim(
        self, registry: StoreRegistry, doc_id: str
    ) -> None:
        result = _text(doc_id, "--reason", "r")

        assert result.exit_code == EXIT_VALIDATION, result.output
        assert f"no document {doc_id}" in plain(result.output)
