"""``trellis curate archive``: one document by id, same exit in both formats."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.mutate.handlers import retention_handlers
from trellis.mutate.overwrite_record import content_digest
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
        (cleared,) = body["cleared_stamps"]
        assert cleared["target_id"] == "doc-old"
        assert cleared["lifecycle"]["superseded_by"] == "doc-a"
        assert cleared["content_sha256"] == content_digest("content of doc-old")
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
        # No audit event: every payload key is present and null (#1372).
        assert body["outcome"] is None
        assert body["unsuperseded_target_ids"] is None
        assert body["cleared_stamps"] is None

    def test_a_part_way_failure_reports_what_its_event_recorded(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, "doc-a")
        _stamp(registry, "doc-old", "doc-a")
        real = retention_handlers.write_document_lifecycle

        def clearing_fails(reg: Any, doc_id: str, doc: Any, lifecycle: Any) -> None:
            if lifecycle is None:
                message = "clear failed"
                raise OSError(message)
            real(reg, doc_id, doc, lifecycle)

        monkeypatch.setattr(
            retention_handlers, "write_document_lifecycle", clearing_fails
        )

        code, body = _json("doc-a", "--reason", "r")

        assert code != EXIT_OK
        assert body["status"] == "failed"
        assert body["outcome"] == "archived"
        assert body["unsuperseded_target_ids"] == []
        assert body["cleared_stamps"] == []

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
        assert body["cleared_stamps"] is None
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


def _restore_text(*argv: str) -> Any:
    return runner.invoke(app, ["curate", "restore", *argv])


def _restore_json(*argv: str) -> tuple[int, dict[str, Any]]:
    result = runner.invoke(app, ["curate", "restore", *argv, "--format", "json"])
    return result.exit_code, json.loads(result.stdout.strip())


class TestRestoreRestamps:
    """``curate restore`` re-stamps what ``curate archive`` cleared (#1372)."""

    def test_a_restamp_exits_zero_in_both_formats(
        self, registry: StoreRegistry
    ) -> None:
        for successor, target in (("doc-a", "doc-old-a"), ("doc-b", "doc-old-b")):
            _put(registry, successor)
            _stamp(registry, target, successor)
            assert _json(successor, "--reason", "withdrawn")[0] == EXIT_OK

        text = _restore_text("--item-id", "doc-a", "--reason", "undo")
        code, body = _restore_json("--item-id", "doc-b", "--reason", "undo")

        assert text.exit_code == code == EXIT_OK, text.output
        assert "re-stamped doc-old-a superseded again" in plain(text.output)
        assert body["status"] == "success"
        assert body["restamped"] == [
            {"target_id": "doc-old-b", "successor_id": "doc-b"}
        ]
        assert body["restamp_skipped"] == []
        assert body["restamp_notes"] == []
        store = registry.knowledge.document_store
        assert declared_successor(store.get("doc-old-a")["metadata"]) == "doc-a"
        assert declared_successor(store.get("doc-old-b")["metadata"]) == "doc-b"

    def test_a_skipped_restamp_still_exits_zero_in_both_formats(
        self, registry: StoreRegistry
    ) -> None:
        for successor, target in (("doc-a", "doc-old-a"), ("doc-b", "doc-old-b")):
            _put(registry, successor)
            _stamp(registry, target, successor)
            assert _json(successor, "--reason", "withdrawn")[0] == EXIT_OK
            registry.knowledge.document_store.delete(target)

        text = _restore_text("--item-id", "doc-a", "--reason", "undo")
        code, body = _restore_json("--item-id", "doc-b", "--reason", "undo")

        assert text.exit_code == code == EXIT_OK, text.output
        assert "did not re-stamp doc-old-a superseded by doc-a (target_missing)" in (
            plain(text.output)
        )
        assert body["restamped"] == []
        assert body["restamp_skipped"] == [
            {
                "target_id": "doc-old-b",
                "successor_id": "doc-b",
                "reason": "target_missing",
            }
        ]
        assert body["warnings"] == [
            (
                "retention.restore: did not re-stamp doc-old-b superseded by "
                "doc-b (target_missing)"
            )
        ]

    def test_no_archive_event_is_named_in_both_formats(
        self, registry: StoreRegistry
    ) -> None:
        archived = Lifecycle(
            state="archived", valid_until=datetime(2026, 1, 1, tzinfo=UTC)
        ).model_dump(mode="json")
        _put(registry, "doc-a", {LIFECYCLE_KEY: archived})
        _put(registry, "doc-b", {LIFECYCLE_KEY: archived})

        text = _restore_text("--item-id", "doc-a", "--reason", "undo")
        code, body = _restore_json("--item-id", "doc-b", "--reason", "undo")

        assert text.exit_code == code == EXIT_OK, text.output
        assert "had no stamps to re-stamp (no_archive_event)" in plain(text.output)
        assert body["restamp_notes"] == [
            {"doc_id": "doc-b", "note": "no_archive_event"}
        ]

    def test_a_batch_that_fails_part_way_reports_its_restamps(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failure JSON keeps what was re-stamped before the failure."""
        _put(registry, "doc-a")
        _stamp(registry, "doc-old-a", "doc-a")
        assert _json("doc-a", "--reason", "withdrawn")[0] == EXIT_OK
        handler = retention_handlers.RetentionRestoreHandler
        real_restore = handler._restore

        def failing_restore(self: Any, item_id: str, *args: Any) -> Any:
            if item_id == "doc-boom":
                message = "store went away"
                raise RuntimeError(message)
            return real_restore(self, item_id, *args)

        monkeypatch.setattr(handler, "_restore", failing_restore)

        code, body = _restore_json(
            "--item-id", "doc-a", "--item-id", "doc-boom", "--reason", "undo"
        )
        text = _restore_text("--item-id", "doc-boom", "--reason", "undo")

        assert code != EXIT_OK
        assert text.exit_code == code, text.output
        assert body["status"] == "failed"
        assert body["restamped"] == [
            {"target_id": "doc-old-a", "successor_id": "doc-a"}
        ]
        assert body["restamp_skipped"] == []
        assert body["restamp_notes"] == []

    def test_a_rejected_restore_carries_the_keys_as_null(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        """No audit event to read: the keys are still there, as null."""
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

        code, body = _restore_json("--item-id", "doc-a", "--reason", "undo")

        assert code == EXIT_POLICY
        assert body["status"] == "rejected"
        assert body["restamped"] is None
        assert body["restamp_skipped"] is None
        assert body["restamp_notes"] is None

    @pytest.mark.parametrize("target", MARKUP_IDS)
    def test_a_restamped_id_prints_verbatim(
        self, registry: StoreRegistry, target: str
    ) -> None:
        _put(registry, "doc-a")
        _stamp(registry, target, "doc-a")
        assert _json("doc-a", "--reason", "withdrawn")[0] == EXIT_OK

        text = _restore_text("--item-id", "doc-a", "--reason", "undo")

        assert text.exit_code == EXIT_OK, text.output
        assert f"re-stamped {target} superseded again" in plain(text.output)
