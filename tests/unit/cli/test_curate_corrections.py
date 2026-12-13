"""``trellis curate corrections``: format-independent exits, one verdict each."""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest
import structlog
from typer.testing import CliRunner

import trellis.mutate.handlers.retention_handlers as retention_mod
import trellis_cli.curate_corrections as corrections_mod
from tests.cli_output import plain
from tests.integration._live_server import repo_src_pythonpath
from tests.structlog_isolation import reset_structlog_global_state
from trellis.classify.ingest import (
    CLASSIFY_ON_INGEST_FLAG,
    classify_for_ingest,
    get_ingest_classifier,
)
from trellis.core.hashing import content_hash
from trellis.errors import (
    PolicyViolationError,
    StoreError,
    TrellisError,
    ValidationError,
)
from trellis.feedback.corrections import (
    PROPOSE_CORRECTION_SURFACE,
    proposal_id_for,
    proposal_payload,
)
from trellis.mutate import (
    Command,
    CommandResult,
    CommandStatus,
    Operation,
    build_correction_executor,
)
from trellis.retrieve.lifecycle import declared_successor, is_archived
from trellis.schemas.classification import (
    DATA_CLASSIFICATION_KEY,
    LIFECYCLE_KEY,
    DataClassification,
    Lifecycle,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.curate_corrections import CORRECTION_EVIDENCE_URI_KEY
from trellis_cli.exit_codes import (
    EXIT_IDEMPOTENCY,
    EXIT_INTERNAL,
    EXIT_OK,
    EXIT_POLICY,
    EXIT_STORE,
    EXIT_VALIDATION,
)
from trellis_cli.main import app

runner = CliRunner()

TARGET = "doc-target"
T_TEXT = "the settle window on the tank rig is forty milliseconds"
X_TEXT = "the settle window on the replacement rig is twenty-five milliseconds"
_OPERATIONS_GUIDE = (
    Path(__file__).resolve().parents[3] / "docs" / "agent-guide" / "operations.md"
)


@pytest.fixture
def registry(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    reg = StoreRegistry(stores_dir=stores)
    reg.knowledge.document_store.put(TARGET, T_TEXT, {"title": "Calibration"})
    monkeypatch.setattr(corrections_mod, "_get_registry", lambda: reg)
    return reg


def _propose(
    reg: StoreRegistry, text: str = X_TEXT, *, evidence_uri: str | None = None
) -> str:
    pid = proposal_id_for(TARGET, content_hash(text))
    payload = proposal_payload(
        proposal_id=pid,
        target_id=TARGET,
        target_metadata={},
        corrected_content=text,
        reason="rig replaced",
        proposed_by="local",
        pack_id=None,
        evidence_uri=evidence_uri,
    )
    result = build_correction_executor(reg, clearance="restricted").execute(
        Command(
            operation=Operation.CORRECTION_PROPOSE,
            target_id=pid,
            target_type="correction",
            args={"proposal": payload},
            requested_by=PROPOSE_CORRECTION_SURFACE,
        )
    )
    assert result.status is CommandStatus.SUCCESS
    return pid


def _run(*argv: str) -> Any:
    return runner.invoke(app, ["curate", "corrections", *argv])


def _both(*argv: str) -> tuple[Any, Any]:
    return _run(*argv), _run(*argv, "--format", "json")


class TestExitParity:
    def test_list_and_show(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        text, js = _both("list")
        assert text.exit_code == js.exit_code == EXIT_OK
        assert pid in plain(text.output)
        body = json.loads(js.output)
        assert body["status"] == "ok"
        assert body["count"] == 1
        assert "corrected_content" not in body["proposals"][0]
        text, js = _both("show", pid)
        assert text.exit_code == js.exit_code == EXIT_OK
        assert X_TEXT in plain(text.output)
        assert json.loads(js.output)["proposal"]["corrected_content"] == X_TEXT

    @pytest.mark.parametrize(
        "argv",
        [
            ("show", "corr-missing"),
            ("apply", "corr-missing"),
            ("reject", "corr-missing", "--reason", "no"),
            ("list", "--status", "bogus"),
        ],
    )
    def test_refusals_exit_alike(
        self, registry: StoreRegistry, argv: tuple[str, ...]
    ) -> None:
        text, js = _both(*argv)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["status"] == "error"

    def test_status_filter(self, registry: StoreRegistry) -> None:
        _propose(registry)
        js = _run("list", "--status", "applied", "--format", "json")
        assert json.loads(js.output)["count"] == 0
        js = _run("list", "--status", "pending", "--format", "json")
        assert json.loads(js.output)["count"] == 1


class TestVerdicts:
    def test_reject_writes_only_the_verdict(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        before = (docs.count(), docs.get(TARGET))
        result = _run(
            "reject", pid, "--reason", "vendor sheet is wrong", "--format", "json"
        )
        assert result.exit_code == EXIT_OK
        body = json.loads(result.output)
        assert body["proposal_status"] == "rejected"
        assert body["live_successor_ids"] == []
        assert "warning" not in body
        assert (docs.count(), docs.get(TARGET)) == before
        again = _both("reject", pid, "--reason", "twice")
        assert again[0].exit_code == again[1].exit_code == EXIT_IDEMPOTENCY
        applied = _both("apply", pid)
        assert applied[0].exit_code == applied[1].exit_code == EXIT_IDEMPOTENCY
        assert (docs.count(), docs.get(TARGET)) == before

    def test_apply_supersedes_exactly_once(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        body = json.loads(result.output)
        successor = body["successor_id"]
        docs = registry.knowledge.document_store
        assert docs.get(successor)["content"] == X_TEXT
        target = docs.get(TARGET)
        assert target["content"] == T_TEXT
        assert declared_successor(target["metadata"]) == successor
        again = _both("apply", pid)
        assert again[0].exit_code == again[1].exit_code == EXIT_IDEMPOTENCY
        assert docs.count() == 2
        events = registry.operational.event_log
        assert (
            len(events.get_events(event_type=EventType.CORRECTION_APPLIED, limit=10))
            == 1
        )
        listed = json.loads(_run("show", pid, "--format", "json").output)
        assert listed["proposal"]["status"] == "applied"
        assert listed["proposal"]["resolution"]["successor_id"] == successor


def _applied_events(reg: StoreRegistry) -> list[Any]:
    return reg.operational.event_log.get_events(
        event_type=EventType.CORRECTION_APPLIED, limit=10
    )


def _status(pid: str) -> str:
    return str(
        json.loads(_run("show", pid, "--format", "json").output)["proposal"]["status"]
    )


class TestAnExistingDocumentWithTheText:
    """Only this proposal's own earlier successor is reused; others refuse."""

    def _assert_refused(
        self, registry: StoreRegistry, pid: str, existing_id: str
    ) -> None:
        docs = registry.knowledge.document_store
        before = {d: docs.get(d) for d in (TARGET, existing_id)}
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "content_exists"
        assert body["existing_id"] == existing_id
        assert existing_id in body["message"]
        assert {d: docs.get(d) for d in (TARGET, existing_id)} == before
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_revert_does_not_close_a_cycle(self, registry: StoreRegistry) -> None:
        stamp = Lifecycle(state="superseded", superseded_by=TARGET)
        registry.knowledge.document_store.put(
            "doc-old", X_TEXT, {LIFECYCLE_KEY: stamp.model_dump(mode="json")}
        )
        self._assert_refused(registry, _propose(registry), "doc-old")

    def test_an_archived_row_is_not_adopted(self, registry: StoreRegistry) -> None:
        archived = Lifecycle(state="archived").model_dump(mode="json")
        registry.knowledge.document_store.put(
            "doc-arch", X_TEXT, {LIFECYCLE_KEY: archived}
        )
        pid = _propose(registry)
        self._assert_refused(registry, pid, "doc-arch")
        # #1380: archiving it is not advised as the cure, and re-running after
        # an archive refuses the same way.
        text, js = _both("apply", pid)
        body = json.loads(js.output)
        assert body["existing_archived"] is True
        assert body["holders"] == [{"doc_id": "doc-arch", "archived": True}]
        assert body["holders_truncated"] is False
        for message in (body["message"], plain(text.output)):
            assert "Archiving a holder does not clear this" in message
            assert "Reject the proposal" in message
            assert "restore doc-arch with trellis curate restore, then" in message
            assert f"supersedes={TARGET}" in message

    def test_a_live_row_is_advised_without_a_restore(
        self, registry: StoreRegistry
    ) -> None:
        registry.knowledge.document_store.put("doc-live", X_TEXT, {})
        pid = _propose(registry)
        self._assert_refused(registry, pid, "doc-live")
        body = json.loads(_run("apply", pid, "--format", "json").output)
        assert body["existing_archived"] is False
        assert body["holders"] == [{"doc_id": "doc-live", "archived": False}]
        assert "(live)" in body["message"]
        assert "trellis curate restore" not in body["message"]
        assert (
            f"if doc-live should replace {TARGET}, stamp {TARGET} superseded with "
            f"save_memory(content=<the corrected text>, supersedes={TARGET})"
        ) in body["message"]

    def test_every_holder_is_named_and_the_live_one_first(
        self, registry: StoreRegistry
    ) -> None:
        """#1380: ``get_by_hash`` answers with one row; the refusal names all.

        The oldest holder, which the lookup answers with, is archived; the
        live one is still named first, and no archived holder is restored.
        """
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put("doc-h-old", X_TEXT, {LIFECYCLE_KEY: archived})
        docs.put("doc-h-live", X_TEXT, {})
        docs.put("doc-h-other", X_TEXT, {LIFECYCLE_KEY: archived})
        pid = _propose(registry)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "content_exists"
        assert body["existing_id"] == "doc-h-live"
        assert body["existing_archived"] is False
        assert body["holders"][0] == {"doc_id": "doc-h-live", "archived": False}
        assert sorted(body["holders"], key=lambda h: h["doc_id"]) == [
            {"doc_id": "doc-h-live", "archived": False},
            {"doc_id": "doc-h-old", "archived": True},
            {"doc_id": "doc-h-other", "archived": True},
        ]
        assert body["holders_truncated"] is False
        for message in (body["message"], plain(text.output)):
            assert "3 documents already hold the corrected text: doc-h-live" in message
            for sid in ("doc-h-old", "doc-h-live", "doc-h-other"):
                assert sid in message
            assert f"if doc-h-live should replace {TARGET}" in message
            assert "leave the archived holders archived" in message
            assert "with trellis curate restore" not in message
            assert "confirm afterwards" not in message
        assert _status(pid) == "pending"

    def test_the_holder_list_is_bounded(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        for i in range(4):
            docs.put(f"doc-h{i}", X_TEXT, {})
        monkeypatch.setattr(corrections_mod, "MAX_HASH_HOLDERS", 2)
        body = json.loads(_run("apply", _propose(registry), "--format", "json").output)
        assert len(body["holders"]) == 2
        assert body["holders_truncated"] is True
        assert "more than 2 documents already hold" in body["message"]

    def test_one_archived_holder_in_a_truncated_list_is_not_named_to_restore(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1397: the list shows one archived holder but more exist, so the
        advice is to restore exactly one of them, not the one it happens to
        show."""
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        for i in range(3):
            docs.put(f"doc-a{i}", X_TEXT, {LIFECYCLE_KEY: archived})
        monkeypatch.setattr(corrections_mod, "MAX_HASH_HOLDERS", 1)
        text, js = _both("apply", _propose(registry))
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["holders"] == [{"doc_id": "doc-a0", "archived": True}]
        assert body["holders_truncated"] is True
        for message in (body["message"], plain(text.output)):
            assert "restore exactly one of them with trellis curate restore" in (
                message
            )
            assert "restore doc-a0 with" not in message

    def test_a_live_holder_past_the_bound_is_named_first(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """C1: the walk is cut short among archived holders; the unbounded live
        lookup still finds the live one, so no restore is advised."""
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        for i in range(3):
            docs.put(f"doc-a{i}", X_TEXT, {LIFECYCLE_KEY: archived})
        docs.put("doc-z-live", X_TEXT, {})
        monkeypatch.setattr(corrections_mod, "MAX_HASH_HOLDERS", 2)
        text, js = _both("apply", _propose(registry))
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["existing_id"] == "doc-z-live"
        assert body["existing_archived"] is False
        assert body["holders"][0] == {"doc_id": "doc-z-live", "archived": False}
        assert body["holders_truncated"] is True
        for message in (body["message"], plain(text.output)):
            assert f"if doc-z-live should replace {TARGET}" in message
            assert "trellis curate restore" not in message

    @pytest.mark.parametrize("first_live", [False, True])
    def test_a_store_without_exclude_ids_still_refuses_cleanly(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, first_live: bool
    ) -> None:
        """N1: a plugin store whose ``get_by_hash`` predates ``exclude_ids``.

        The holder walk stops with what it has and reports the list as
        possibly incomplete; the refusal stays exit 2, never a ``TypeError``.
        """
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        first, second = ("doc-o1", "doc-o2")
        docs.put(first, X_TEXT, {} if first_live else {LIFECYCLE_KEY: archived})
        docs.put(second, X_TEXT, {})
        real = type(docs).get_by_hash

        def old_get_by_hash(content_hash: str) -> dict[str, Any] | None:
            return real(docs, content_hash)

        monkeypatch.setattr(docs, "get_by_hash", old_get_by_hash)
        text, js = _both("apply", _propose(registry))
        assert text.exit_code == js.exit_code == EXIT_VALIDATION, js.output
        body = json.loads(js.output)
        assert body["refusal"] == "content_exists"
        assert body["existing_id"] == first
        assert body["existing_archived"] is (not first_live)
        assert body["holders"] == [{"doc_id": first, "archived": not first_live}]
        assert body["holders_truncated"] is True
        assert "more than 1 documents already hold" in body["message"]

    def test_an_unrelated_lower_labelled_row_is_not_adopted(
        self, registry: StoreRegistry
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put(TARGET, T_TEXT, {"data_classification": {"sensitivity": "restricted"}})
        docs.put("doc-pub", X_TEXT, {"data_classification": {"sensitivity": "public"}})
        self._assert_refused(registry, _propose(registry), "doc-pub")

    def test_its_own_earlier_successor_is_reused(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import trellis.mcp.supersession as supersession_mod

        pid = _propose(registry)

        real = supersession_mod.supersede_document
        monkeypatch.setattr(
            supersession_mod, "supersede_document", lambda *a, **k: "store down"
        )
        first = _run("apply", pid, "--format", "json")
        assert first.exit_code == EXIT_STORE
        successor = json.loads(first.output)["successor_id"]
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        monkeypatch.setattr(supersession_mod, "supersede_document", real)
        again = _run("apply", pid, "--format", "json")
        assert again.exit_code == EXIT_OK, again.output
        assert json.loads(again.output)["successor_id"] == successor
        assert docs.count() == 2
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        assert _status(pid) == "applied"


class TestTheSuccessorInheritsTheLabel:
    def test_a_confidential_target_gives_a_confidential_successor(
        self, registry: StoreRegistry
    ) -> None:
        registry.knowledge.document_store.put(
            TARGET, T_TEXT, {"data_classification": {"sensitivity": "confidential"}}
        )
        pid = _propose(registry)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        successor = registry.knowledge.document_store.get(
            json.loads(result.output)["successor_id"]
        )
        assert successor["metadata"]["data_classification"]["sensitivity"] == (
            "confidential"
        )


class TestAnInterruptedApplyResumes:
    def test_a_lost_verdict_is_recorded_on_retry(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _propose(registry)
        real = corrections_mod._resolve

        def lost(*args: Any, **kwargs: Any) -> CommandResult:
            return CommandResult(
                command_id="cmd-lost",
                status=CommandStatus.FAILED,
                operation=Operation.CORRECTION_RESOLVE,
                message="log down",
            )

        monkeypatch.setattr(corrections_mod, "_resolve", lost)
        first = _run("apply", pid, "--format", "json")
        assert first.exit_code == EXIT_STORE
        body = json.loads(first.output)
        successor = body["successor_id"]
        assert "re-running apply completes" in body["message"]
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        assert _status(pid) == "pending"
        monkeypatch.setattr(corrections_mod, "_resolve", real)
        again = _run("apply", pid, "--format", "json")
        assert again.exit_code == EXIT_OK, again.output
        assert json.loads(again.output)["successor_id"] == successor
        assert docs.count() == 2

    def test_a_retry_after_the_stamp_records_the_verdict(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _propose(registry)

        def boom(*args: Any, **kwargs: Any) -> Any:
            msg = "event log down"
            raise RuntimeError(msg)

        real = corrections_mod._resolve
        monkeypatch.setattr(corrections_mod, "_resolve", boom)
        with pytest.raises(RuntimeError):
            corrections_mod.apply_correction(registry, pid, reason="ok")
        monkeypatch.setattr(corrections_mod, "_resolve", real)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        again = _run("apply", pid, "--format", "json")
        assert again.exit_code == EXIT_OK, again.output
        assert json.loads(again.output)["successor_id"] == successor
        assert docs.count() == 2
        (event,) = _applied_events(registry)
        assert event.payload["successor_id"] == successor
        assert _status(pid) == "applied"

    def test_another_successor_still_refuses(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        stamp = Lifecycle(state="superseded", superseded_by="doc-other")
        registry.knowledge.document_store.put(
            TARGET, T_TEXT, {LIFECYCLE_KEY: stamp.model_dump(mode="json")}
        )
        registry.knowledge.document_store.put("doc-other", "something else", {})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["refusal"] == "target_superseded"


class TestTheGateRunsAtTheCliClearance:
    def test_every_executor_gets_restricted(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis.mutate import policy_source

        pid = _propose(registry)
        seen: list[str] = []
        real = policy_source.build_policy_gate

        def spy(reg: StoreRegistry, *, clearance: Any = "unset") -> Any:
            seen.append(clearance)
            return real(reg) if clearance == "unset" else real(reg, clearance=clearance)

        monkeypatch.setattr(policy_source, "build_policy_gate", spy)
        assert _run("apply", pid).exit_code == EXIT_OK
        assert seen
        assert set(seen) == {"restricted"}


#: The governed command every withdraw advice names (#1358).
ARCHIVE_COMMAND = "trellis curate archive"


def _archive_one(sid: str) -> str:
    """The advice to archive one live successor, as the CLI words it."""
    return f"archive {sid} with `{ARCHIVE_COMMAND} {sid} --reason ...`"


def _archive_each(*sids: str) -> str:
    """The advice to archive several live successors, as the CLI words it."""
    return (
        f"archive each of {', '.join(sids)} with "
        f"`{ARCHIVE_COMMAND} <id> --reason ...`, once per id"
    )


def _apply_started_events(reg: StoreRegistry) -> list[Any]:
    return reg.operational.event_log.get_events(
        event_type=EventType.CORRECTION_APPLY_STARTED, limit=10
    )


def _stamp(reg: StoreRegistry, successor: str) -> None:
    """Stamp the target superseded by ``successor`` straight in the store."""
    stamp = Lifecycle(state="superseded", superseded_by=successor)
    reg.knowledge.document_store.put(
        TARGET, T_TEXT, {LIFECYCLE_KEY: stamp.model_dump(mode="json")}
    )


def _lose_the_verdict(monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry) -> str:
    """Run an ``apply`` that writes and stamps but records no verdict."""
    pid = _propose(reg)
    real = corrections_mod._resolve

    def lost(*args: Any, **kwargs: Any) -> CommandResult:
        return CommandResult(
            command_id="cmd-lost",
            status=CommandStatus.FAILED,
            operation=Operation.CORRECTION_RESOLVE,
            message="log down",
        )

    monkeypatch.setattr(corrections_mod, "_resolve", lost)
    assert _run("apply", pid).exit_code == EXIT_STORE
    monkeypatch.setattr(corrections_mod, "_resolve", real)
    return pid


class TestOwnershipComesFromTheEventLog:
    """Document metadata never decides that a document is this proposal's own.

    The forged rows are written straight to the store, past every agent-facing
    door, so the rule tested is the event-log one and not the door's refusal.
    """

    def test_apply_records_its_intent_before_the_write(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        successor = json.loads(result.output)["successor_id"]
        (started,) = _apply_started_events(registry)
        assert started.entity_id == pid
        assert started.payload == {
            "proposal_id": pid,
            "target_id": TARGET,
            "successor_id": successor,
        }
        (applied,) = _applied_events(registry)
        assert started.occurred_at <= applied.occurred_at

    def test_a_forged_successor_is_not_resumed(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        docs.put("doc-evil", "nine hundred seconds", {"correction_proposal_id": pid})
        _stamp(registry, "doc-evil")
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["refusal"] == "target_superseded"
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_the_reviewed_text_under_an_undeclared_id_is_not_resumed(
        self, registry: StoreRegistry
    ) -> None:
        """Same text and same label: only the missing intent event refuses it."""
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        docs.put("doc-evil", X_TEXT, {"summary": "never reviewed"})
        _stamp(registry, "doc-evil")
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["refusal"] == "target_superseded"
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_forged_same_text_row_is_not_adopted(
        self, registry: StoreRegistry
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put(
            TARGET, T_TEXT, {"data_classification": {"sensitivity": "confidential"}}
        )
        pid = _propose(registry)
        docs.put(
            "doc-forged",
            X_TEXT,
            {
                "correction_proposal_id": pid,
                "correction_of": TARGET,
                "data_classification": {"sensitivity": "public"},
            },
        )
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "content_exists"
        assert body["existing_id"] == "doc-forged"
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        assert _applied_events(registry) == []
        assert _apply_started_events(registry) == []

    def test_the_declared_id_with_other_content_is_not_resumed(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        row = docs.get(successor)
        docs.put(successor, "nine hundred seconds", row["metadata"])
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["refusal"] == "target_superseded"
        assert _applied_events(registry) == []

    def test_the_declared_id_under_a_lower_label_is_not_resumed(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put(
            TARGET, T_TEXT, {"data_classification": {"sensitivity": "confidential"}}
        )
        pid = _lose_the_verdict(monkeypatch, registry)
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        row = docs.get(successor)
        meta = {**row["metadata"], "data_classification": {"sensitivity": "public"}}
        docs.put(successor, X_TEXT, meta)
        js = _run("apply", pid, "--format", "json")
        assert js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_label_mismatch"
        assert body["mismatched_successor_ids"] == [successor]
        assert body["successor_id"] is None
        assert _applied_events(registry) == []

    def test_a_forged_lower_labelled_stamp_is_not_a_label_mismatch(
        self, registry: StoreRegistry
    ) -> None:
        """A stamp naming an id no apply declared stays a superseded refusal.

        Archiving the lowered successor an apply did declare would not clear
        that stamp, so the label mismatch is not named first.
        """
        docs = registry.knowledge.document_store
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        public = {"data_classification": {"sensitivity": "public"}}
        corrections_mod._record_apply_started(registry, proposal, "doc-declared")
        docs.put("doc-declared", X_TEXT, public)
        docs.put("doc-forged", X_TEXT, public)
        stamp = Lifecycle(state="superseded", superseded_by="doc-forged")
        docs.put(
            TARGET,
            T_TEXT,
            {
                "data_classification": {"sensitivity": "confidential"},
                LIFECYCLE_KEY: stamp.model_dump(mode="json"),
            },
        )
        js = _run("apply", pid, "--format", "json")
        assert js.exit_code == EXIT_VALIDATION
        assert json.loads(js.output)["refusal"] == "target_superseded"

    def test_an_archived_own_successor_refuses_resume(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_archived"
        assert body["target_id"] == TARGET
        assert body["successor_id"] == successor
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_target_archived_since_refuses_resume(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            TARGET, T_TEXT, {**docs.get(TARGET)["metadata"], LIFECYCLE_KEY: archived}
        )
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_archived"
        # Archiving replaced the stamp, so this is not a resume, but the
        # earlier run's successor is live and served with the target archived.
        assert body["successor_id"] == successor
        assert body["target_id"] == TARGET
        assert body["successor_archived"] is False
        for message in (body["message"], plain(text.output)):
            assert "nothing was written" not in message
            assert "An earlier apply left a live successor, and" in message
            assert f"{TARGET} is archived, so {successor} is served" in message
            assert _archive_one(successor) in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    @pytest.mark.parametrize(
        ("change", "refusal"),
        [
            ("chunked", "target_chunk"),
            ("secret_scan", "secret_detected"),
            ("target_text", "content_identical"),
        ],
    )
    def test_resume_reruns_the_first_applys_checks(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        change: str,
        refusal: str,
    ) -> None:
        """A check that would refuse a first apply refuses a resumed one alike.

        Each change keeps the target stamped superseded by this proposal's own
        successor, so only the re-run checks can refuse it.
        """
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        target = docs.get(TARGET)
        successor = declared_successor(target["metadata"])
        assert successor is not None
        if change == "chunked":
            docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        elif change == "target_text":
            docs.put(TARGET, X_TEXT, target["metadata"])
        else:
            import trellis.core.secret_scan as scan_mod

            monkeypatch.setattr(
                scan_mod,
                "scan",
                lambda text: ["invented_rule"] if text == X_TEXT else [],
            )
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == refusal
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"
        # The earlier run's writes are live, and the refusal says so.
        assert docs.get(successor)["content"] == X_TEXT
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        assert body["successor_id"] == successor
        assert body["target_id"] == TARGET
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == [successor]
        for message in (body["message"], plain(text.output)):
            assert "nothing was written" not in message
            assert (
                "An earlier apply left a live successor, and "
                f"{TARGET} is stamped superseded by {successor}, which is served "
                "in its place."
            ) in message
            assert (
                f"reject the proposal and {_archive_one(successor)} to withdraw it"
            ) in message
            # Nothing else is live, so finishing needs no further archive.
            assert "which finishing leaves served" not in message

    def test_a_failing_check_is_named_before_an_archived_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Both hold: the re-run check wins, so restoring is not the advice.

        Restoring the successor and re-running would only meet the check, with
        the successor served again meanwhile.
        """
        import trellis.core.secret_scan as scan_mod

        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        monkeypatch.setattr(
            scan_mod, "scan", lambda text: ["invented_rule"] if text == X_TEXT else []
        )
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "secret_detected"
        assert body["successor_id"] == successor
        assert body["successor_archived"] is True
        assert body["live_successor_ids"] == []
        assert "has been archived since" in body["message"]
        assert "served in its place" not in body["message"]
        assert "nothing was written" not in body["message"]
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_refused_resume_names_every_live_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stamped successor and another live one beside it are both named."""
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-other")
        docs.put("doc-other", X_TEXT, {})
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == successor
        assert body["live_successor_ids"] == [successor, "doc-other"]
        assert body["successor_archived"] is False
        for message in (body["message"], plain(text.output)):
            assert f"cannot finish {pid}" in message
            assert (
                "Earlier applies left 2 live successors, and "
                f"{TARGET} is stamped superseded by {successor}, which is served "
                "in its place, and doc-other is served beside it."
            ) in message
            assert _archive_each(successor, "doc-other") in message
            assert message.count("doc-other") == 4
            assert (
                "re-run apply to finish the correction, then "
                f"{_archive_one('doc-other')}, which finishing leaves served "
                f"beside the superseded {TARGET}, or reject"
            ) in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_refused_resume_of_an_archived_successor_names_the_live_ones(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-other")
        docs.put("doc-other", X_TEXT, {})
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == successor
        assert body["successor_archived"] is True
        assert body["live_successor_ids"] == ["doc-other"]
        for message in (body["message"], plain(text.output)):
            assert "has been archived since" in message
            assert f"doc-other is served beside {TARGET}" in message
            assert (
                f"reject it to withdraw the correction and {_archive_one('doc-other')}"
            ) in message
            # #1380: restore refuses a successor while another is live, so
            # the live one is archived before the restore, not after.
            assert (
                f"{_archive_one('doc-other')}, then restore {successor} and "
                "re-run apply to finish it"
            ) in message

    def test_an_archived_stamped_successor_names_a_live_older_one(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Resume: every check passes, the stamped successor is archived, and
        another earlier apply's successor is still served beside the target."""
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-other")
        docs.put("doc-other", X_TEXT, {})
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        assert declared_successor(docs.get(TARGET)["metadata"]) == successor
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_archived"
        assert body["successor_id"] == successor
        assert body["live_successor_ids"] == ["doc-other"]
        for message in (body["message"], plain(text.output)):
            assert f"its successor {successor} has been archived since" in message
            assert f"doc-other is served beside {TARGET}" in message
            assert (
                f"reject it to withdraw the correction and {_archive_one('doc-other')}"
            ) in message
            # #1380: restore refuses a successor while another is live, so
            # the live one is archived before the restore, not after.
            assert (
                f"{_archive_one('doc-other')}, then restore {successor} and "
                "re-run apply to finish it"
            ) in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_an_archived_unstamped_successor_names_a_live_older_one(
        self, registry: StoreRegistry
    ) -> None:
        """First apply: the newest own successor is archived, an older one is
        live and served beside the unstamped target."""
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        for successor, metadata in (
            ("doc-old-live", {}),
            ("doc-new-archived", {LIFECYCLE_KEY: archived}),
        ):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, metadata)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_archived"
        assert body["target_id"] == TARGET
        assert body["successor_id"] == "doc-new-archived"
        assert body["live_successor_ids"] == ["doc-old-live"]
        for message in (body["message"], plain(text.output)):
            assert "its successor doc-new-archived has been archived" in message
            assert f"doc-old-live is served beside {TARGET}" in message
            assert f"and {_archive_one('doc-old-live')}" in message
            assert (
                f"or {_archive_one('doc-old-live')}, then restore "
                "doc-new-archived and re-run apply to finish it"
            ) in message
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_an_intent_with_no_document_starts_afresh(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-never-written")
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        successor = json.loads(result.output)["successor_id"]
        assert successor != "doc-never-written"
        assert registry.knowledge.document_store.get(successor)["content"] == X_TEXT
        assert len(_apply_started_events(registry)) == 2
        assert _status(pid) == "applied"

    def test_show_names_the_in_flight_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        body = json.loads(_run("show", pid, "--format", "json").output)
        successor = declared_successor(
            registry.knowledge.document_store.get(TARGET)["metadata"]
        )
        assert body["proposal"]["status"] == "pending"
        assert body["proposal"]["apply_started_successor_ids"] == [successor]


class TestARejectAfterAStartedApply:
    """A reject writes only its verdict, and names a successor left live."""

    @pytest.mark.parametrize("output_format", ["text", "json"])
    def test_names_the_live_successor(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        output_format: str,
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        before = (docs.count(), docs.get(TARGET), docs.get(successor))
        result = _run("reject", pid, "--reason", "wrong", "--format", output_format)
        assert result.exit_code == EXIT_OK, result.output
        if output_format == "json":
            body = json.loads(result.output)
            assert body["status"] == "ok"
            assert body["proposal_status"] == "rejected"
            assert body["live_successor_ids"] == [successor]
            message = body["warning"]
        else:
            message = plain(result.output)
            assert f"Rejected {pid}" in message
        assert successor in message
        assert (
            f"{TARGET} is stamped superseded by {successor}, which is served in "
            "its place"
        ) in message
        assert f"The reject does not withdraw that: {_archive_one(successor)}" in (
            message
        )
        assert "also clears a superseded stamp that names it" in message
        assert "nothing served changed" not in message
        # Option (a): reject still writes nothing but its verdict.
        assert (docs.count(), docs.get(TARGET), docs.get(successor)) == before
        assert _status(pid) == "rejected"

    def test_archiving_the_successor_withdraws_it_and_serves_the_target(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1358 end to end: interrupted apply, reject, then the advised archive."""
        from trellis.retrieve.pack_builder import PackBuilder
        from trellis.retrieve.strategies import KeywordSearch
        from trellis_cli import curate as curate_cli

        monkeypatch.setattr(curate_cli, "_get_registry", lambda: registry)
        docs = registry.knowledge.document_store
        builder = PackBuilder(strategies=[KeywordSearch(docs)])

        def served() -> set[str]:
            pack = builder.build(intent="settle window", clearance="restricted")
            return {item.item_id for item in pack.items}

        pid = _lose_the_verdict(monkeypatch, registry)
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        assert served() == {successor}
        assert _run("reject", pid, "--reason", "wrong").exit_code == EXIT_OK

        archived = runner.invoke(
            app,
            [
                "curate",
                "archive",
                successor,
                "--reason",
                "withdrawn",
                "--format",
                "json",
            ],
        )

        assert archived.exit_code == EXIT_OK, archived.output
        body = json.loads(archived.output)
        assert body["outcome"] == "archived"
        assert body["unsuperseded_target_ids"] == [TARGET]
        assert is_archived(docs.get(successor)["metadata"])
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        assert served() == {TARGET}
        # A new correction of the target is no longer refused as superseded.
        other = "the settle window on the replacement rig is thirty milliseconds"
        retry = _run("apply", _propose(registry, other), "--format", "json")
        assert retry.exit_code == EXIT_OK, retry.output
        new_successor = json.loads(retry.output)["successor_id"]
        assert declared_successor(docs.get(TARGET)["metadata"]) == new_successor

    def test_an_archived_successor_is_not_named_live(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        result = _run("reject", pid, "--reason", "wrong", "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        body = json.loads(result.output)
        assert body["live_successor_ids"] == []
        assert "warning" not in body

    def test_an_intent_that_wrote_nothing_is_not_named(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-never-written")
        result = _run("reject", pid, "--reason", "wrong", "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        assert json.loads(result.output)["live_successor_ids"] == []

    def test_names_every_live_successor_of_two_earlier_applies(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        for successor in ("doc-first", "doc-second"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, {})
        result = _run("reject", pid, "--reason", "wrong", "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        body = json.loads(result.output)
        assert body["live_successor_ids"] == ["doc-first", "doc-second"]
        assert "earlier applies of " in body["warning"]
        assert (
            " left 2 live successors, and doc-first, doc-second are served beside"
            in body["warning"]
        )
        # Once in the served state and once in the archive advice.
        assert body["warning"].count("doc-first") == 2
        assert _archive_each("doc-first", "doc-second") in body["warning"]

    def test_an_archived_target_is_not_called_servable_beside(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            TARGET, T_TEXT, {**docs.get(TARGET)["metadata"], LIFECYCLE_KEY: archived}
        )
        result = _run("reject", pid, "--reason", "wrong", "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        warning = json.loads(result.output)["warning"]
        assert f"{TARGET} is archived, so {successor} is served" in warning
        assert "beside" not in warning

    def test_a_failed_successor_read_leaves_the_proposal_pending(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The read comes before the verdict, so it cannot strand a rejection."""
        pid = _propose(registry)

        def boom(*args: Any, **kwargs: Any) -> Any:
            msg = "document store down"
            raise RuntimeError(msg)

        monkeypatch.setattr(corrections_mod, "_started_successors", boom)
        with pytest.raises(RuntimeError):
            corrections_mod.reject_correction(registry, pid, reason="wrong")
        assert _status(pid) == "pending"

    @pytest.mark.parametrize(
        ("error", "exit_code"),
        [
            (sqlite3.OperationalError("disk I/O error"), EXIT_STORE),
            (StoreError("document store unavailable", store="document"), EXIT_STORE),
            (ValidationError("stored row failed validation"), EXIT_VALIDATION),
            (PolicyViolationError("read denied", policy_id="p-1"), EXIT_POLICY),
            (TrellisError("unclassified failure"), EXIT_INTERNAL),
        ],
        ids=[
            "sqlite",
            "store_error",
            "validation_error",
            "policy_violation",
            "bare_trellis_error",
        ],
    )
    def test_a_store_error_reading_successors_is_a_refusal_alike(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        exit_code: int,
    ) -> None:
        """Not a traceback: a structured refusal, the same exit in both formats.

        A ``TrellisError`` keeps the exit the CLI boundary maps it to.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-first")
        docs = registry.knowledge.document_store
        docs.put("doc-first", X_TEXT, {})

        def boom(doc_id: str) -> Any:
            raise error

        monkeypatch.setattr(docs, "get", boom)
        text, js = _both("reject", pid, "--reason", "wrong")
        assert text.exit_code == js.exit_code == exit_code
        for result in (text, js):
            assert isinstance(result.exception, SystemExit), result.exception
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == "successor_read_failed"
        for message in (body["message"], plain(text.output)):
            assert f"cannot reject {pid}" in message
            assert f"({type(error).__name__}: {error})" in message
            assert "the proposal stays pending" in message
            # Waiting clears only a store failure; a refused read needs a fix.
            advice = {
                EXIT_STORE: "Re-run reject once the store answers",
                EXIT_INTERNAL: "That error is unexpected: file a bug naming its class",
            }.get(exit_code, "The read was refused: fix the cause and re-run reject")
            assert advice in message
            for other in (
                "once the store answers",
                "fix the cause",
                "file a bug",
            ):
                if other not in advice:
                    assert other not in message
        # The class is named once.
        assert body["message"].count(type(error).__name__) == 1
        # ``show`` reads only the event log, so the broken read does not matter.
        assert _status(pid) == "pending"

    @pytest.mark.parametrize(
        ("driver_class", "retryable", "advice"),
        [
            ("OperationalError", True, "Re-run reject once the store answers"),
            (
                "UndefinedTable",
                False,
                "Retrying will not help: fix the cause and re-run reject",
            ),
        ],
    )
    def test_a_postgres_driver_error_is_a_refusal_without_its_text(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        driver_class: str,
        retryable: bool,
        advice: str,
    ) -> None:
        """The Postgres store's ``StoreDriverError`` feeds the refusal (#1364).

        The driver's message quotes an obviously fake DSN; only its class
        reaches the output, with whether retrying can help.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-first")
        docs = registry.knowledge.document_store
        docs.put("doc-first", X_TEXT, {})
        monkeypatch.setattr(docs, "get", _failing_pg_read(driver_class, "get"))

        text, js = _both("reject", pid, "--reason", "wrong")

        assert text.exit_code == js.exit_code == EXIT_STORE
        for result in (text, js):
            assert isinstance(result.exception, SystemExit), result.exception
        body = json.loads(js.output)
        assert body["refusal"] == "successor_read_failed"
        assert body["error_class"] == driver_class
        assert body["retryable"] is retryable
        for output in (body["message"], plain(text.output)):
            assert f"Document store get failed: {driver_class}" in output
            assert advice in output
        _assert_no_driver_text(js.output, text.output)
        assert _status(pid) == "pending"


class TestAKnowledgeStoreThatCannotOpen:
    """The document store fails as the registry builds it, on first use.

    On #1362 the refusal caught the raw ``PoolTimeout``; once construction
    raised it unwrapped, ``reject`` exited 1 with a traceback. It is a
    ``StoreDriverError`` now and the refusal keeps its keys (#1364).
    """

    #: The keys the refusal carried on #1362, when it caught the raw error.
    KEYS_BEFORE = frozenset({"status", "message", "refusal"})

    @pytest.mark.parametrize("stage", ["open", "wait", "schema"])
    def test_reject_refuses_with_exit_store_in_both_formats(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, stage: str
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-first")
        _document_store_cannot_open(registry, monkeypatch, stage)

        text, js = _both("reject", pid, "--reason", "wrong")

        assert text.exit_code == js.exit_code == EXIT_STORE
        for result in (text, js):
            assert isinstance(result.exception, SystemExit), result.exception
        body = json.loads(js.output)
        assert set(body) == self.KEYS_BEFORE | {"error_class", "retryable"}
        assert body["status"] == "error"
        assert body["refusal"] == "successor_read_failed"
        assert body["error_class"] == "PoolTimeout"
        assert body["retryable"] is True
        for output in (body["message"], plain(text.output)):
            assert f"cannot reject {pid}" in output
            assert "Document store open failed: PoolTimeout" in output
            assert "nothing was written" in output
            assert "Re-run reject once the store answers" in output
        _assert_no_driver_text(js.output, text.output)
        assert _status(pid) == "pending"


def _document_store_cannot_open(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, stage: str
) -> None:
    """Make the registry's next document store a Postgres one that cannot open.

    The store is built for real, over a stand-in ``ConnectionPool`` that
    raises a ``PoolTimeout`` quoting a fake DSN at ``stage``.
    """
    pytest.importorskip("psycopg")
    psycopg_pool = pytest.importorskip("psycopg_pool")
    from tests.armed_pg_pool import (
        FAKE_DSN,
        FailingConnectionPool,
        driver_error,
        patch_connection_pool,
    )
    from trellis.stores.postgres.document import PostgresDocumentStore

    patch_connection_pool(
        monkeypatch,
        PostgresDocumentStore,
        FailingConnectionPool.arm(stage, driver_error(psycopg_pool.PoolTimeout)),
    )
    real_instantiate = registry._instantiate

    def instantiate(store_type: str, **kwargs: Any) -> Any:
        if store_type == "document":
            return PostgresDocumentStore(FAKE_DSN)
        return real_instantiate(store_type, **kwargs)

    monkeypatch.setattr(registry, "_instantiate", instantiate)
    monkeypatch.delitem(registry._cache, "document")


def _failing_pg_read(driver_class: str, method: str) -> Any:
    """A Postgres store's ``method`` that raises ``driver_class`` with a fake DSN.

    A real store over a stand-in pool, so the error is the one the store
    raises: the ``StoreDriverError`` it wraps the driver's error in.
    """
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    from tests.armed_pg_pool import ArmedPool, driver_error
    from trellis.stores.postgres.document import PostgresDocumentStore
    from trellis.stores.postgres.event_log import PostgresEventLog

    cls = getattr(psycopg, driver_class, None) or getattr(psycopg.errors, driver_class)
    pool = ArmedPool()
    store_cls = PostgresEventLog if method == "get_events" else PostgresDocumentStore
    store = store_cls("postgresql://unused", pool=pool)
    pool.error = driver_error(cls)
    return getattr(store, method)


def _assert_no_driver_text(*outputs: str) -> None:
    from tests.armed_pg_pool import LEAKS

    for output in outputs:
        assert "Traceback" not in output
        for leak in LEAKS:
            assert leak not in output


class TestAStoreDriverErrorAtTheBoundary:
    """``list`` and ``show`` raise it to the CLI boundary: exit 5, no driver text."""

    @pytest.mark.parametrize("argv", [("list",), ("show", "corr-any")])
    def test_exit_store_in_both_formats(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        argv: tuple[str, ...],
    ) -> None:
        log = registry.operational.event_log
        monkeypatch.setattr(
            log, "get_events", _failing_pg_read("OperationalError", "get_events")
        )

        text, js = _both(*argv)

        assert text.exit_code == js.exit_code == EXIT_STORE
        for result in (text, js):
            assert isinstance(result.exception, SystemExit), result.exception
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["error_code"] == "STORE_ERROR"
        assert body["error_type"] == "StoreDriverError"
        assert body["store"] == "event_log"
        assert body["error_class"] == "OperationalError"
        assert body["retryable"] is True
        assert body["message"] == "Event log get_events failed: OperationalError"
        out = plain(text.output)
        assert "Event log get_events failed: OperationalError" in out
        assert "retrying may help" in out
        _assert_no_driver_text(js.output, text.output)

    def test_text_says_when_retrying_will_not_help(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        log = registry.operational.event_log
        monkeypatch.setattr(
            log, "get_events", _failing_pg_read("DataError", "get_events")
        )

        text, js = _both("list")

        assert text.exit_code == js.exit_code == EXIT_STORE
        assert json.loads(js.output)["retryable"] is False
        assert "retrying will not help" in plain(text.output)
        _assert_no_driver_text(js.output, text.output)


def _write_without_stamping(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry
) -> tuple[str, str]:
    """Run an ``apply`` that writes its successor but never stamps the target."""
    import trellis.mcp.supersession as supersession_mod

    pid = _propose(reg)
    real = supersession_mod.supersede_document
    monkeypatch.setattr(
        supersession_mod, "supersede_document", lambda *a, **k: "store down"
    )
    result = _run("apply", pid, "--format", "json")
    assert result.exit_code == EXIT_STORE
    monkeypatch.setattr(supersession_mod, "supersede_document", real)
    successor = json.loads(result.output)["successor_id"]
    assert (
        declared_successor(reg.knowledge.document_store.get(TARGET)["metadata"]) is None
    )
    return pid, successor


def _follow_the_archive_rule(reg: StoreRegistry, refusal: dict[str, Any]) -> None:
    """Archive what the docs say to: every live id but a non-null successor_id."""
    docs = reg.knowledge.document_store
    archived = Lifecycle(state="archived").model_dump(mode="json")
    for sid in refusal["live_successor_ids"]:
        if sid != refusal["successor_id"]:
            doc = docs.get(sid)
            docs.put(sid, doc["content"], {**doc["metadata"], LIFECYCLE_KEY: archived})


def _live_started(reg: StoreRegistry, pid: str) -> list[str]:
    """Every successor an apply of ``pid`` declared that is stored and live."""
    docs = reg.knowledge.document_store
    live = []
    for sid in corrections_mod.apply_started_successor_ids(
        reg.operational.event_log, pid
    ):
        doc = docs.get(sid)
        if doc is not None and not is_archived(doc.get("metadata")):
            live.append(sid)
    return live


class TestAnApplyAfterAnInterruptedOne:
    """A first-apply refusal names a successor an earlier apply left behind."""

    def test_an_unstamped_successor_is_named_and_served_beside(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid, successor = _write_without_stamping(monkeypatch, registry)
        docs = registry.knowledge.document_store
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == successor
        assert body["target_id"] == TARGET
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == [successor]
        for message in (body["message"], plain(text.output)):
            assert "nothing was written" not in message
            assert (
                f"An earlier apply left a live successor, and {successor} is "
                f"served beside {TARGET}"
            ) in message
            assert _archive_one(successor) in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_an_archived_earlier_successor_is_named_archived(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid, successor = _write_without_stamping(monkeypatch, registry)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        docs.put(
            successor,
            X_TEXT,
            {**docs.get(successor)["metadata"], LIFECYCLE_KEY: archived},
        )
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        body = json.loads(_run("apply", pid, "--format", "json").output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == successor
        assert body["successor_archived"] is True
        assert body["live_successor_ids"] == []
        assert "archived since, so it is not served" in body["message"]
        assert "nothing was written" not in body["message"]

    def test_finish_advice_follows_the_own_successor_not_the_newest_live(
        self, registry: StoreRegistry
    ) -> None:
        """A hand-edited newer successor is not own, so finishing uses the older.

        The advice must say to archive the edited one after finishing, not the
        one finishing serves in the target's place.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        for successor in ("doc-s1", "doc-s2"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, {})
        docs.put("doc-s2", X_TEXT + " (edited by hand)", {})
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == "doc-s1"
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == ["doc-s1", "doc-s2"]
        for message in (body["message"], plain(text.output)):
            assert (
                f"re-run apply to finish the correction, then {_archive_one('doc-s2')}"
                f", which finishing leaves served beside the superseded {TARGET}"
            ) in message
            assert "then archive doc-s1" not in message
        docs.put(TARGET, T_TEXT, target["metadata"])
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        assert json.loads(result.output)["successor_id"] == "doc-s1"
        assert declared_successor(docs.get(TARGET)["metadata"]) == "doc-s1"
        _follow_the_archive_rule(registry, body)
        assert _live_started(registry, pid) == ["doc-s1"]

    def test_with_every_live_successor_edited_finishing_writes_a_new_one(
        self, registry: StoreRegistry
    ) -> None:
        """No own successor: ``successor_id`` is null and every live one goes.

        Following the documented rule (archive every live id but a non-null
        ``successor_id``) after finishing leaves one successor in the target's
        place: the new one finishing wrote.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        for successor in ("doc-s1", "doc-s2"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, f"{X_TEXT} ({successor} edited by hand)", {})
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["target_id"] == TARGET
        assert body["successor_id"] is None
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == ["doc-s1", "doc-s2"]
        for message in (body["message"], plain(text.output)):
            assert (
                "remove the cause and re-run apply to finish the correction "
                "(it writes a new successor), then "
                f"{_archive_each('doc-s1', 'doc-s2')}, which finishing leaves "
                f"served beside the superseded {TARGET}"
            ) in message
            assert "restore" not in message
        docs.put(TARGET, T_TEXT, target["metadata"])
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        applied = json.loads(result.output)
        new = applied["successor_id"]
        assert new not in ("doc-s1", "doc-s2")
        assert declared_successor(docs.get(TARGET)["metadata"]) == new
        # The fresh successor counts as live beside the two it left served.
        assert applied["live_successor_ids"] == ["doc-s1", "doc-s2", new]
        assert applied["warning"].startswith(
            "earlier applies also left doc-s1, doc-s2, which are served beside "
            f"the superseded {TARGET}: archive each of doc-s1, doc-s2"
        )
        _follow_the_archive_rule(registry, body)
        assert _live_started(registry, pid) == [new]

    def test_with_every_successor_edited_and_archived_none_is_restored(
        self, registry: StoreRegistry
    ) -> None:
        """No own successor and none live: restoring one would serve two.

        The advice is to finish, which writes a new successor here, with
        nothing to archive; following it leaves exactly that one in the
        target's place.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        for successor in ("doc-s1", "doc-s2"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(
                successor,
                f"{X_TEXT} ({successor} edited by hand)",
                {LIFECYCLE_KEY: archived},
            )
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] is None
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == []
        for message in (body["message"], plain(text.output)):
            assert (
                "Earlier applies wrote doc-s1, doc-s2, each archived since, so "
                "none is served. The proposal stays pending: reject it to "
                "withdraw the correction, or remove the cause and re-run apply "
                "to finish it (it writes a new successor)"
            ) in message
            assert "restore" not in message
        docs.put(TARGET, T_TEXT, target["metadata"])
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        new = json.loads(result.output)["successor_id"]
        assert new not in ("doc-s1", "doc-s2")
        assert declared_successor(docs.get(TARGET)["metadata"]) == new
        _follow_the_archive_rule(registry, body)
        assert _live_started(registry, pid) == [new]

    def test_names_every_live_successor_and_the_archived_one_finishing_uses(
        self, registry: StoreRegistry
    ) -> None:
        """The newest own successor is archived: finishing would restore it.

        ``successor_id`` names it, as the one a finishing apply uses, and both
        live successors are named, to archive on either route.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        for successor, metadata in (
            ("doc-old-live", {}),
            ("doc-newer-live", {}),
            ("doc-newest-archived", {LIFECYCLE_KEY: archived}),
        ):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, metadata)
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] == "doc-newest-archived"
        assert body["successor_archived"] is True
        # Every live successor, so archiving them all withdraws the correction.
        assert body["live_successor_ids"] == ["doc-old-live", "doc-newer-live"]
        for message in (body["message"], plain(text.output)):
            assert (
                "Earlier applies left 2 live successors, and doc-old-live, "
                f"doc-newer-live are served beside {TARGET}"
            ) in message
            assert (
                "remove the cause, "
                f"{_archive_each('doc-old-live', 'doc-newer-live')}, then restore "
                "doc-newest-archived and re-run apply to finish the correction"
            ) in message
            assert (
                "reject the proposal and "
                f"{_archive_each('doc-old-live', 'doc-newer-live')} to withdraw it"
            ) in message
            # The live ones are archived before the restore, so no leftover
            # archive follows finishing (the ``successor_id in live`` guard).
            assert (
                "re-run apply to finish the correction, or reject the proposal"
            ) in message
            assert "which finishing leaves served" not in message

    def test_with_the_target_missing_the_finish_route_claims_no_successor(
        self, registry: StoreRegistry
    ) -> None:
        """Ownership compares labels with the target's, so it waits for the target.

        Two own live successors and a deleted target: the refusal names no
        ``successor_id`` and advises archiving nothing on the finish route.
        Restoring the target lets apply finish with the newest own one and
        name the other, and following that leaves one successor in place.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        for successor in ("doc-s1", "doc-s2"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, {})
        target = docs.get(TARGET)
        assert docs.delete(TARGET)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["target_id"] == TARGET
        assert body["successor_id"] is None
        assert body["successor_archived"] is False
        assert body["live_successor_ids"] == ["doc-s1", "doc-s2"]
        for message in (body["message"], plain(text.output)):
            assert (
                f"The proposal stays pending: restore {TARGET} and re-run apply to "
                "finish the correction (which successor finishing uses can be "
                "told only once the target is back, and apply will name any "
                "others to archive then), or reject the proposal and "
                f"{_archive_each('doc-s1', 'doc-s2')} to withdraw it"
            ) in message
            assert "then archive" not in message
            assert "writes a new successor" not in message
        docs.put(TARGET, T_TEXT, target["metadata"])
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        applied = json.loads(result.output)
        assert applied["successor_id"] == "doc-s2"
        assert applied["live_successor_ids"] == ["doc-s1", "doc-s2"]
        assert applied["warning"].startswith(
            "earlier applies also left doc-s1, which is served beside the "
            f"superseded {TARGET}: {_archive_one('doc-s1')}"
        )
        _follow_the_archive_rule(registry, applied)
        assert _live_started(registry, pid) == ["doc-s2"]
        assert declared_successor(docs.get(TARGET)["metadata"]) == "doc-s2"

    def test_a_finishing_apply_names_a_successor_it_left_served(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        for successor in ("doc-s1", "doc-s2"):
            corrections_mod._record_apply_started(registry, proposal, successor)
            docs.put(successor, X_TEXT, {})
        result = _run("apply", pid)
        assert result.exit_code == EXIT_OK, result.output
        output = plain(result.output)
        assert f"Applied {pid}: doc-s2 supersedes {TARGET}." in output
        assert "Warning: earlier applies also left doc-s1" in output

    def test_the_warning_skips_an_archived_edited_leftover(
        self, registry: StoreRegistry
    ) -> None:
        """An archived successor that is not own is neither reused nor named."""
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        corrections_mod._record_apply_started(registry, proposal, "doc-s1")
        docs.put("doc-s1", X_TEXT + " (edited)", {LIFECYCLE_KEY: archived})
        corrections_mod._record_apply_started(registry, proposal, "doc-s2")
        docs.put("doc-s2", X_TEXT, {})

        text, js = _both("apply", pid)

        assert text.exit_code == EXIT_OK, text.output
        assert f"Applied {pid}: doc-s2 supersedes {TARGET}." in plain(text.output)
        assert "Warning" not in plain(text.output)
        # The JSON run is a no-op re-run of the applied proposal.
        assert js.exit_code == EXIT_IDEMPOTENCY
        (event,) = _applied_events(registry)
        assert event.payload["successor_id"] == "doc-s2"
        assert declared_successor(docs.get(TARGET)["metadata"]) == "doc-s2"

    @pytest.mark.parametrize("output_format", ["text", "json"])
    def test_a_driver_error_reading_successors_before_the_verdict_refuses(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        output_format: str,
    ) -> None:
        """The read just before the verdict refuses; a re-run finishes (#1364).

        It exited 1 with a traceback. The refusal names the successor
        apply wrote; the proposal stays pending, and re-running apply
        reuses that successor and records the verdict.
        """
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        real_get = docs.get
        failing = _failing_pg_read("OperationalError", "get")

        def get_after_the_stamp(doc_id: str) -> Any:
            # Fails a read of the successor once the target names it, which
            # is the read ``_record_applied`` makes before the verdict.
            target = real_get(TARGET)
            if (
                doc_id != TARGET
                and target is not None
                and declared_successor(target["metadata"]) == doc_id
            ):
                return failing(doc_id)
            return real_get(doc_id)

        monkeypatch.setattr(docs, "get", get_after_the_stamp)
        result = _run("apply", pid, "--format", output_format)

        assert result.exit_code == EXIT_STORE, result.output
        assert isinstance(result.exception, SystemExit), result.exception
        _assert_no_driver_text(result.output)
        successor = declared_successor(real_get(TARGET)["metadata"])
        assert successor is not None
        if output_format == "json":
            body = json.loads(result.output)
            assert body["refusal"] == "successor_read_failed"
            assert body["successor_id"] == successor
            assert body["error_class"] == "OperationalError"
            assert body["retryable"] is True
            message = body["message"]
        else:
            message = plain(result.output)
        assert f"cannot apply {pid}" in message
        assert f"{successor} was written" in message
        assert "no verdict was recorded" in message
        assert "Re-run apply once the store answers" in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

        monkeypatch.setattr(docs, "get", real_get)
        rerun = _run("apply", pid, "--format", "json")
        assert rerun.exit_code == EXIT_OK, rerun.output
        assert json.loads(rerun.output)["successor_id"] == successor
        assert _status(pid) == "applied"

    @pytest.mark.parametrize(
        "error",
        [
            pytest.param(sqlite3.OperationalError("database is locked"), id="sqlite"),
            pytest.param(
                StoreError("store unavailable", store="document"), id="store-error"
            ),
        ],
    )
    @pytest.mark.parametrize("output_format", ["text", "json"])
    def test_a_non_driver_error_before_the_verdict_refuses_too(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        error: Exception,
        output_format: str,
    ) -> None:
        """A raw ``sqlite3`` error or a plain ``StoreError`` refuses too.

        Not only a ``StoreDriverError``: the default SQLite store still
        raises its driver's error unmapped, and the refusal must catch it.
        """
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        real_get = docs.get

        def get_after_the_stamp(doc_id: str) -> Any:
            target = real_get(TARGET)
            if (
                doc_id != TARGET
                and target is not None
                and declared_successor(target["metadata"]) == doc_id
            ):
                raise error
            return real_get(doc_id)

        monkeypatch.setattr(docs, "get", get_after_the_stamp)
        result = _run("apply", pid, "--format", output_format)

        assert result.exit_code == EXIT_STORE, result.output
        assert isinstance(result.exception, SystemExit), result.exception
        successor = declared_successor(real_get(TARGET)["metadata"])
        if output_format == "json":
            body = json.loads(result.output)
            assert body["refusal"] == "successor_read_failed"
            assert body["successor_id"] == successor
            assert "error_class" not in body
            message = body["message"]
        else:
            message = plain(result.output)
        assert (
            f"cannot apply {pid}: reading this proposal's successors before "
            "recording the verdict failed"
        ) in message
        assert f"{type(error).__name__}: {error}" in message
        assert f"{successor} was written" in message
        assert "no verdict was recorded" in message
        assert (
            "Re-run apply once the store answers; it resumes with "
            f"{successor} and records the verdict"
        ) in message
        assert "an earlier apply may have written" not in message
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"

    def test_a_relabelled_target_names_the_label_mismatch_after_the_check(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A target relabelled after the apply leaves its successor below it.

        That successor is not own, so ``successor_id`` is null, but it still
        holds the corrected text: the hedge says so, a failed check is named
        first, and once the check passes the re-run apply refuses it as
        ``successor_label_mismatch`` rather than writing a new successor.
        """
        pid, successor = _write_without_stamping(monkeypatch, registry)
        docs = registry.knowledge.document_store
        label = DataClassification(sensitivity="confidential").model_dump(mode="json")
        relabelled = {**docs.get(TARGET)["metadata"], DATA_CLASSIFICATION_KEY: label}
        docs.put(TARGET, T_TEXT, {**relabelled, "chunk_count": 3})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_chunk"
        assert body["successor_id"] is None
        assert body["live_successor_ids"] == [successor]
        for message in (body["message"], plain(text.output)):
            # Archived before the re-run, which would otherwise refuse it,
            # never "after finishing" (#1378 review).
            assert (
                f"remove the cause, {_archive_one(successor)} and re-run apply "
                "to finish the correction (it then writes a new successor), or "
                "reject the proposal"
            ) in message
            assert "which finishing leaves served" not in message
        docs.put(TARGET, T_TEXT, relabelled)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_VALIDATION, result.output
        refused = json.loads(result.output)
        assert refused["refusal"] == "successor_label_mismatch"
        assert refused["mismatched_successor_ids"] == [successor]

    def test_with_no_earlier_document_nothing_was_written(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-never-written")
        docs = registry.knowledge.document_store
        target = docs.get(TARGET)
        docs.put(TARGET, T_TEXT, {**target["metadata"], "chunk_count": 3})
        body = json.loads(_run("apply", pid, "--format", "json").output)
        assert body["refusal"] == "target_chunk"
        assert "nothing was written" in body["message"]
        assert "successor_id" not in body


_HOLDER = """
import fcntl, sys
handle = open(sys.argv[1], "a")
fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
print("held", flush=True)
sys.stdin.read()
"""


@contextmanager
def _held_by_another_process(path: Path) -> Iterator[subprocess.Popen[str]]:
    """A separate process holding ``path``'s lock until the block exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(  # noqa: S603  (fixed argv, test-only)
        [sys.executable, "-c", _HOLDER, str(path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": repo_src_pythonpath()},
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline().strip() == "held"
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=10)


class TestOneApplyAtATime:
    """A concurrent ``apply`` of one proposal is refused before it reads."""

    def test_a_second_process_is_refused_alike_and_writes_nothing(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        docs = registry.knowledge.document_store
        lock = corrections_mod._lock_path(registry, pid)
        with _held_by_another_process(lock):
            text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_IDEMPOTENCY
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == "apply_in_progress"
        assert "another apply" in plain(text.output)
        assert docs.count() == 1
        assert _apply_started_events(registry) == []
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        assert _status(pid) == "pending"

    def test_a_reject_during_an_apply_is_refused_alike(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        with _held_by_another_process(corrections_mod._lock_path(registry, pid)):
            text, js = _both("reject", pid, "--reason", "no")
        assert text.exit_code == js.exit_code == EXIT_IDEMPOTENCY
        assert json.loads(js.output)["refusal"] == "apply_in_progress"
        assert _status(pid) == "pending"

    def test_an_unopenable_lock_file_is_a_refusal_not_a_traceback(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _propose(registry)
        blocker = corrections_mod._lock_path(registry, pid).parent
        blocker.parent.mkdir(parents=True, exist_ok=True)
        blocker.write_text("a file where the lock directory should be")
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_STORE
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == "lock_unavailable"
        assert _status(pid) == "pending"

    def test_the_lock_is_per_proposal(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        other = corrections_mod._lock_path(registry, "corr-some-other-proposal")
        assert other != corrections_mod._lock_path(registry, pid)
        with _held_by_another_process(other):
            result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output

    def test_a_holder_that_dies_leaves_no_stale_lock(
        self, registry: StoreRegistry
    ) -> None:
        pid = _propose(registry)
        with _held_by_another_process(corrections_mod._lock_path(registry, pid)) as p:
            p.kill()
            p.wait(timeout=10)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        assert _status(pid) == "applied"

    def test_the_lock_is_released_after_a_refusal(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import trellis.mcp.supersession as supersession_mod

        pid = _propose(registry)
        real = supersession_mod.supersede_document
        monkeypatch.setattr(
            supersession_mod, "supersede_document", lambda *a, **k: "store down"
        )
        assert _run("apply", pid).exit_code == EXIT_STORE
        monkeypatch.setattr(supersession_mod, "supersede_document", real)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output


def _lock_is_free(path: Path) -> bool:
    """Whether a fresh open file description can take ``path``'s lock now.

    ``flock`` locks belong to an open file description, so this conflicts with
    a lock still held anywhere, this process included.
    """
    import fcntl

    with path.open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        return True


class TestTheLockIsHeldOnlyForTheRun:
    """The lock is released when ``apply`` returns, whether it applied or not."""

    def test_released_after_a_successful_apply(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        lock = corrections_mod._lock_path(registry, pid)
        assert _run("apply", pid).exit_code == EXIT_OK
        assert lock.exists()
        assert _lock_is_free(lock)
        # Another process can take it too, and a repeat apply is answered on
        # the proposal's state, not refused as in progress.
        with _held_by_another_process(lock):
            pass
        again = _run("apply", pid, "--format", "json")
        assert again.exit_code == EXIT_IDEMPOTENCY
        assert json.loads(again.output).get("refusal") != "apply_in_progress"

    def test_released_after_a_failed_apply(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import trellis.mcp.supersession as supersession_mod

        pid = _propose(registry)
        lock = corrections_mod._lock_path(registry, pid)
        real = supersession_mod.supersede_document
        monkeypatch.setattr(
            supersession_mod, "supersede_document", lambda *a, **k: "store down"
        )
        assert _run("apply", pid).exit_code == EXIT_STORE
        assert _lock_is_free(lock)
        monkeypatch.setattr(supersession_mod, "supersede_document", real)
        assert _run("apply", pid).exit_code == EXIT_OK
        assert _lock_is_free(lock)

    def test_released_after_an_exception(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _propose(registry)
        lock = corrections_mod._lock_path(registry, pid)

        def boom(*args: Any, **kwargs: Any) -> Any:
            msg = "event log down"
            raise RuntimeError(msg)

        monkeypatch.setattr(corrections_mod, "_resolve", boom)
        with pytest.raises(RuntimeError):
            corrections_mod.apply_correction(registry, pid, reason="ok")
        assert _lock_is_free(lock)

    def test_released_after_a_reject(self, registry: StoreRegistry) -> None:
        pid = _propose(registry)
        assert _run("reject", pid, "--reason", "no").exit_code == EXIT_OK
        assert _lock_is_free(corrections_mod._lock_path(registry, pid))


#: A corrected text the deterministic classifiers tag ``content_type: code``.
CODE_TEXT = "```python\ndef settle_window_ms():\n    return 25\n```"

#: A target's tag set, as a classifier long ago judged its old text.
_OLD_TAGS: dict[str, Any] = {
    "domain": ["lab"],
    "content_type": "procedure",
    "scope": "project",
    "signal_quality": "noise",
    "classified_by": ["old_classifier"],
    "classified_at": "2026-01-02T03:04:05+00:00",
    "classified_mode": "enrichment",
    "importance_scored_at": "2026-01-02T03:04:05+00:00",
}


class TestTheSuccessorKeepsTheTargetsShape:
    """Title, uri and domain carry over; other tags come from the new text."""

    def _apply(
        self,
        registry: StoreRegistry,
        text: str = X_TEXT,
        *,
        evidence_uri: str | None = None,
    ) -> dict[str, Any]:
        pid = _propose(registry, text, evidence_uri=evidence_uri)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        successor = registry.knowledge.document_store.get(
            json.loads(result.output)["successor_id"]
        )
        return dict(successor["metadata"])

    def _old_target(self, registry: StoreRegistry) -> None:
        registry.knowledge.document_store.put(
            TARGET,
            T_TEXT,
            {
                "title": "Calibration",
                "uri": "https://example.invalid/rig/calibration",
                "domain": "lab",
                "content_tags": dict(_OLD_TAGS),
                "auto_importance": 0.9,
            },
        )

    def test_tags_are_derived_from_the_corrected_text(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With classify-on-write on, the successor is tagged like a new memory."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        self._old_target(registry)
        meta = self._apply(registry, CODE_TEXT)
        assert meta["title"] == "Calibration"
        assert meta["uri"] == "https://example.invalid/rig/calibration"
        assert meta["domain"] == "lab"
        tags = meta["content_tags"]
        # The facets a new save_memory of this text gets, from the same call.
        fresh = classify_for_ingest(
            get_ingest_classifier(), CODE_TEXT, title="Calibration"
        )["content_tags"]
        volatile = {"domain", "classified_at", "importance_scored_at"}
        assert {k: v for k, v in tags.items() if k not in volatile} == {
            k: v for k, v in fresh.items() if k not in volatile
        }
        assert tags["content_type"] == "code"
        assert tags["scope"] is None
        # The domain names the project, so it is the target's.
        assert tags["domain"] == ["lab"]
        # No stamp of the old classification survives.
        assert tags["classified_by"] != _OLD_TAGS["classified_by"]
        assert tags["classified_mode"] == "ingestion"
        for stamp in ("classified_at", "importance_scored_at"):
            assert tags[stamp] is not None
            assert tags[stamp] != _OLD_TAGS[stamp]
        assert meta["auto_importance"] != 0.9

    def test_with_classify_on_write_off_only_the_domain_carries(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Off, a new memory gets no tags, so the successor gets only the domain."""
        monkeypatch.delenv(CLASSIFY_ON_INGEST_FLAG, raising=False)
        self._old_target(registry)
        meta = self._apply(registry, CODE_TEXT)
        assert meta["domain"] == "lab"
        assert meta["content_tags"] == {"domain": ["lab"]}
        assert "auto_importance" not in meta

    def test_a_target_without_a_tag_domain_gets_none(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        tags = {k: v for k, v in _OLD_TAGS.items() if k != "domain"}
        registry.knowledge.document_store.put(
            TARGET, T_TEXT, {"title": "Calibration", "content_tags": tags}
        )
        meta = self._apply(registry, CODE_TEXT)
        assert meta["content_tags"]["domain"] == []
        assert meta["content_tags"]["content_type"] == "code"

    def test_the_label_still_comes_only_from_the_target(
        self, registry: StoreRegistry
    ) -> None:
        registry.knowledge.document_store.put(
            TARGET,
            T_TEXT,
            {
                "title": "Calibration",
                "domain": "lab",
                "data_classification": {"sensitivity": "confidential"},
            },
        )
        meta = self._apply(registry)
        assert meta["data_classification"]["sensitivity"] == "confidential"
        assert meta["title"] == "Calibration"
        assert LIFECYCLE_KEY not in meta

    def test_a_target_without_them_gains_none(self, registry: StoreRegistry) -> None:
        registry.knowledge.document_store.put(TARGET, T_TEXT, {})
        meta = self._apply(registry)
        assert "title" not in meta
        assert "uri" not in meta
        assert "domain" not in meta
        assert "content_tags" not in meta

    def test_an_evidence_uri_is_recorded_beside_the_targets_uri(
        self, registry: StoreRegistry
    ) -> None:
        self._old_target(registry)
        meta = self._apply(
            registry, evidence_uri="https://example.invalid/rig/replacement-log"
        )
        assert meta[CORRECTION_EVIDENCE_URI_KEY] == (
            "https://example.invalid/rig/replacement-log"
        )
        # The uri still cites the source the target came from.
        assert meta["uri"] == "https://example.invalid/rig/calibration"

    def test_without_an_evidence_uri_the_key_is_absent(
        self, registry: StoreRegistry
    ) -> None:
        self._old_target(registry)
        meta = self._apply(registry)
        assert CORRECTION_EVIDENCE_URI_KEY not in meta

    def test_a_settings_store_override_turns_classify_on_write_on(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The flag is resolved with the registry, so ``settings.json`` counts.

        The target carries a tag domain, so the successor reaches the ingest
        handler already holding ``content_tags`` and only the apply's own
        classify-on-write call can have derived the other facets (#1404).
        """
        from trellis.stores.settings_store import SettingsStore, resolve_settings_path

        monkeypatch.delenv(CLASSIFY_ON_INGEST_FLAG, raising=False)
        path = resolve_settings_path(registry.stores_dir)
        assert path is not None
        SettingsStore(path).set("classify_on_ingest", True)
        self._old_target(registry)
        meta = self._apply(registry, CODE_TEXT)
        assert meta["content_tags"].get("content_type") == "code"
        assert meta["content_tags"]["domain"] == ["lab"]

    @pytest.mark.parametrize("on", [True, False], ids=["classify-on", "classify-off"])
    def test_the_targets_lifecycle_and_shadow_tags_are_not_carried(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, on: bool
    ) -> None:
        """A current lifecycle record and shadow tags stay on the target (#1404)."""
        if on:
            monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        else:
            monkeypatch.delenv(CLASSIFY_ON_INGEST_FLAG, raising=False)
        shadow = {"content_type": "procedure", "classified_mode": "shadow"}
        registry.knowledge.document_store.put(
            TARGET,
            T_TEXT,
            {
                "title": "Calibration",
                "domain": "lab",
                "content_tags": dict(_OLD_TAGS),
                "content_tags_shadow": shadow,
                LIFECYCLE_KEY: Lifecycle(
                    state="current", valid_from="2026-01-02T03:04:05+00:00"
                ).model_dump(mode="json"),
            },
        )
        meta = self._apply(registry, CODE_TEXT)
        assert meta["title"] == "Calibration"
        assert "content_tags_shadow" not in meta
        assert LIFECYCLE_KEY not in meta


class TestTheSecretScanRefusesApply:
    """The core scan, unpatched, still refuses an apply (#1318 moved it)."""

    def test_a_secret_in_the_corrected_text_is_refused(
        self, registry: StoreRegistry
    ) -> None:
        # Built from parts so no credential-shaped literal sits in the source.
        secret = "api" + "_key=" + "Zq7r" + "T2mX" + "9vL4" + "pW8n"
        pid = _propose(registry, f"{X_TEXT} {secret}")
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == "secret_detected"
        # Only the class name is reported, never the matched text.
        assert secret not in js.output
        assert secret not in text.output
        assert "key_value_secret" in body["message"]
        assert _applied_events(registry) == []
        # The refusal comes before an apply declares a successor id (#1404).
        assert _apply_started_events(registry) == []
        assert _status(pid) == "pending"
        assert (
            registry.knowledge.document_store.get_by_hash(
                content_hash(f"{X_TEXT} {secret}")
            )
            is None
        )


def _confidential() -> dict[str, Any]:
    return DataClassification(sensitivity="confidential").model_dump(mode="json")


def _relabel_target_higher(reg: StoreRegistry) -> None:
    """Raise the target's label after an apply wrote its successor."""
    docs = reg.knowledge.document_store
    target = docs.get(TARGET)
    docs.put(
        TARGET, T_TEXT, {**target["metadata"], DATA_CLASSIFICATION_KEY: _confidential()}
    )


def _archive_by_cli(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry, *sids: str
) -> None:
    """Follow the advice with the governed ``trellis curate archive``."""
    from trellis_cli import curate as curate_cli

    monkeypatch.setattr(curate_cli, "_get_registry", lambda: reg)
    for sid in sids:
        result = runner.invoke(
            app,
            ["curate", "archive", sid, "--reason", "stale label", "--format", "json"],
        )
        assert result.exit_code == EXIT_OK, result.output


def _served(reg: StoreRegistry) -> set[str]:
    from trellis.retrieve.pack_builder import PackBuilder
    from trellis.retrieve.strategies import KeywordSearch

    builder = PackBuilder(strategies=[KeywordSearch(reg.knowledge.document_store)])
    pack = builder.build(intent="settle window", clearance="restricted")
    return {item.item_id for item in pack.items}


def _live_holders(reg: StoreRegistry) -> list[str]:
    """Every stored, unarchived document holding the corrected text."""
    docs = reg.knowledge.document_store
    return [
        d["doc_id"]
        for d in docs.list_documents(limit=100)
        if d["content"] == X_TEXT and not is_archived(d.get("metadata"))
    ]


class TestALabelMismatchedSuccessor:
    """#1365: a successor below the target's label refuses by name, not forever."""

    def _assert_refused(
        self,
        registry: StoreRegistry,
        pid: str,
        mismatched: dict[str, str],
        live: list[str],
    ) -> dict[str, Any]:
        docs = registry.knowledge.document_store
        before = docs.count()
        target_before = docs.get(TARGET)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["status"] == "error"
        assert body["refusal"] == "successor_label_mismatch"
        assert body["target_id"] == TARGET
        assert body["target_classification"] == "confidential"
        assert body["successor_id"] is None
        assert body["mismatched_successor_ids"] == list(mismatched)
        assert body["successor_classifications"] == mismatched
        assert body["live_successor_ids"] == live
        ids = list(mismatched)
        advice = _archive_one(ids[0]) if len(ids) == 1 else _archive_each(*ids)
        for message in (body["message"], plain(text.output)):
            for sid, label in mismatched.items():
                assert f"{sid} ({label})" in message
            assert f"under a label below {TARGET} (confidential)" in message
            assert f"{advice} and re-run apply" in message
            assert "reject the proposal" in message
        assert "content_exists" not in body["message"]
        assert docs.count() == before
        assert docs.get(TARGET) == target_before
        assert _applied_events(registry) == []
        assert _status(pid) == "pending"
        return body

    def _assert_finishes_with_one(
        self, registry: StoreRegistry, pid: str, old: list[str]
    ) -> str:
        docs = registry.knowledge.document_store
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        applied = json.loads(result.output)
        new = applied["successor_id"]
        assert new not in old
        assert applied["live_successor_ids"] == [new]
        assert "warning" not in applied
        assert declared_successor(docs.get(TARGET)["metadata"]) == new
        assert docs.get(new)["metadata"][DATA_CLASSIFICATION_KEY] == _confidential()
        assert _live_holders(registry) == [new]
        assert _served(registry) == {new}
        assert _status(pid) == "applied"
        return str(new)

    def test_target_relabelled_after_an_interrupted_apply(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The realistic case, end to end: refuse, archive as advised, finish."""
        pid, successor = _write_without_stamping(monkeypatch, registry)
        _relabel_target_higher(registry)
        assert _served(registry) == {TARGET, successor}
        self._assert_refused(registry, pid, {successor: "internal"}, [successor])
        _archive_by_cli(monkeypatch, registry, successor)
        self._assert_finishes_with_one(registry, pid, [successor])

    def test_target_relabelled_after_the_stamp(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stamped by the disowned successor: named first, archive clears the stamp."""
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        successor = declared_successor(docs.get(TARGET)["metadata"])
        assert successor is not None
        _relabel_target_higher(registry)
        body = self._assert_refused(registry, pid, {successor: "internal"}, [successor])
        assert (
            f"{TARGET} is stamped superseded by {successor}, which is served in "
            "its place"
        ) in body["message"]
        _archive_by_cli(monkeypatch, registry, successor)
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        self._assert_finishes_with_one(registry, pid, [successor])

    def test_two_live_successors_both_lowered(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        # One id carries Rich markup, which the text output must not eat.
        sids = ("doc-[s1]", "doc-s2")
        public = {DATA_CLASSIFICATION_KEY: {"sensitivity": "public"}}
        for sid in sids:
            corrections_mod._record_apply_started(registry, proposal, sid)
            docs.put(sid, X_TEXT, public)
        docs.put(TARGET, T_TEXT, {DATA_CLASSIFICATION_KEY: _confidential()})
        self._assert_refused(registry, pid, dict.fromkeys(sids, "public"), list(sids))
        _archive_by_cli(monkeypatch, registry, *sids)
        self._assert_finishes_with_one(registry, pid, list(sids))

    def test_all_lowered_successors_archived_finishes_at_once(
        self, registry: StoreRegistry
    ) -> None:
        """Archived label-mismatched successors no longer read as content_exists."""
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        sids = ["doc-s1", "doc-s2"]
        for sid in sids:
            corrections_mod._record_apply_started(registry, proposal, sid)
            docs.put(
                sid,
                X_TEXT,
                {
                    DATA_CLASSIFICATION_KEY: {"sensitivity": "public"},
                    LIFECYCLE_KEY: archived,
                },
            )
        docs.put(TARGET, T_TEXT, {DATA_CLASSIFICATION_KEY: _confidential()})
        self._assert_finishes_with_one(registry, pid, sids)

    def test_another_document_with_the_text_still_refuses(
        self, registry: StoreRegistry
    ) -> None:
        """Only this proposal's archived successors are ignored, never a foreign row."""
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        corrections_mod._record_apply_started(registry, proposal, "doc-s1")
        docs.put(
            "doc-s1",
            X_TEXT,
            {
                DATA_CLASSIFICATION_KEY: {"sensitivity": "public"},
                LIFECYCLE_KEY: archived,
            },
        )
        docs.put("doc-foreign", X_TEXT, {})
        docs.put(TARGET, T_TEXT, {DATA_CLASSIFICATION_KEY: _confidential()})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "content_exists"
        assert body["existing_id"] == "doc-foreign"
        assert _status(pid) == "pending"

    def test_an_own_successor_still_finishes_beside_a_lowered_one(
        self, registry: StoreRegistry
    ) -> None:
        """A lowered successor does not block finishing with an own one."""
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        corrections_mod._record_apply_started(registry, proposal, "doc-own")
        docs.put("doc-own", X_TEXT, {DATA_CLASSIFICATION_KEY: _confidential()})
        corrections_mod._record_apply_started(registry, proposal, "doc-low")
        docs.put(
            "doc-low", X_TEXT, {DATA_CLASSIFICATION_KEY: {"sensitivity": "public"}}
        )
        docs.put(TARGET, T_TEXT, {DATA_CLASSIFICATION_KEY: _confidential()})
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        applied = json.loads(result.output)
        assert applied["successor_id"] == "doc-own"
        assert "doc-low" in applied["warning"]

    def test_a_store_without_exclude_ids_still_applies(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plugin ``get_by_hash`` that predates ``exclude_ids`` keeps working.

        Apply passes the keyword only when it has a label-mismatched successor
        to exclude, so a first apply never needs it.
        """
        docs = registry.knowledge.document_store
        real = docs.get_by_hash

        def get_by_hash(content_hash: str) -> dict[str, Any] | None:
            return real(content_hash)

        monkeypatch.setattr(docs, "get_by_hash", get_by_hash)
        pid = _propose(registry)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        applied = json.loads(result.output)
        stamped_by = declared_successor(docs.get(TARGET)["metadata"])
        assert stamped_by == applied["successor_id"]
        assert _status(pid) == "applied"

    def test_live_successor_ids_names_a_live_one_that_is_not_mismatched(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An edited successor is live but not mismatched; the reject route archives it.

        Following the reject route (reject, archive every ``live_successor_ids``
        entry) leaves only the target served.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        corrections_mod._record_apply_started(registry, proposal, "doc-s1")
        docs.put("doc-s1", f"{X_TEXT} (edited by hand)", _confidential_meta())
        corrections_mod._record_apply_started(registry, proposal, "doc-s2")
        docs.put("doc-s2", X_TEXT, {DATA_CLASSIFICATION_KEY: {"sensitivity": "public"}})
        docs.put(TARGET, T_TEXT, _confidential_meta())
        body = self._assert_refused(
            registry, pid, {"doc-s2": "public"}, ["doc-s1", "doc-s2"]
        )
        assert _archive_each("doc-s1", "doc-s2") + " to withdraw it" in body["message"]
        assert _served(registry) == {TARGET, "doc-s1", "doc-s2"}
        result = _run("reject", pid, "--reason", "withdrawn", "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        _archive_by_cli(monkeypatch, registry, *body["live_successor_ids"])
        assert _served(registry) == {TARGET}

    def test_a_stamped_and_an_unstamped_lowered_successor_are_both_named(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The stamped case is refused first and still names every mismatched one.

        Following the advice (archive each, re-run apply) leaves exactly one
        live document holding the corrected text.
        """
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        stamped = declared_successor(docs.get(TARGET)["metadata"])
        assert stamped is not None
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-low")
        docs.put(
            "doc-low", X_TEXT, {DATA_CLASSIFICATION_KEY: {"sensitivity": "public"}}
        )
        _relabel_target_higher(registry)
        body = self._assert_refused(
            registry,
            pid,
            {stamped: "internal", "doc-low": "public"},
            [stamped, "doc-low"],
        )
        assert (
            f"{TARGET} is stamped superseded by {stamped}, which is served in its place"
        ) in body["message"]
        _archive_by_cli(monkeypatch, registry, *body["mismatched_successor_ids"])
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        self._assert_finishes_with_one(registry, pid, [stamped, "doc-low"])

    def test_with_an_own_successor_the_rerun_finishes_with_it(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A stamped lowered successor beside an own one: no new one is promised."""
        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        stamped = declared_successor(docs.get(TARGET)["metadata"])
        assert stamped is not None
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-own")
        docs.put("doc-own", X_TEXT, _confidential_meta())
        _relabel_target_higher(registry)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_label_mismatch"
        assert body["mismatched_successor_ids"] == [stamped]
        assert body["live_successor_ids"] == [stamped, "doc-own"]
        for message in (body["message"], plain(text.output)):
            assert (
                f"{_archive_one(stamped)} and re-run apply to finish the "
                "correction, or reject"
            ) in message
            assert "writes a new successor" not in message
        _archive_by_cli(monkeypatch, registry, stamped)
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        assert json.loads(result.output)["successor_id"] == "doc-own"
        assert _live_holders(registry) == ["doc-own"]
        assert _status(pid) == "applied"

    def test_another_proposals_stamp_archives_the_lowered_one_first(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """target_superseded beside a live lowered successor: archive it first.

        The re-run would refuse as successor_label_mismatch while it is live,
        so the advice never says finishing leaves it served.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        corrections_mod._record_apply_started(registry, proposal, "doc-sa")
        docs.put("doc-sa", X_TEXT, {DATA_CLASSIFICATION_KEY: {"sensitivity": "public"}})
        stamp = Lifecycle(state="superseded", superseded_by="doc-elsewhere")
        docs.put(
            TARGET,
            T_TEXT,
            {**_confidential_meta(), LIFECYCLE_KEY: stamp.model_dump(mode="json")},
        )
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_superseded"
        assert body["successor_id"] is None
        assert body["live_successor_ids"] == ["doc-sa"]
        for message in (body["message"], plain(text.output)):
            assert (
                f"remove the cause, {_archive_one('doc-sa')} and re-run apply to "
                "finish the correction (it then writes a new successor), or "
                "reject the proposal"
            ) in message
            assert "which finishing leaves served" not in message
        # Follow it: clear the other stamp, archive, re-run.
        docs.put(TARGET, T_TEXT, _confidential_meta())
        _archive_by_cli(monkeypatch, registry, "doc-sa")
        self._assert_finishes_with_one(registry, pid, ["doc-sa"])

    def test_an_archived_own_successor_is_restored_before_the_rerun(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Stamped by a lowered successor, with the own one archived.

        Archiving the lowered one alone would leave the re-run refusing as
        successor_archived, so the advice restores the own one first; followed
        to the end, it finishes with that one.
        """
        from trellis_cli import curate as curate_cli

        pid = _lose_the_verdict(monkeypatch, registry)
        docs = registry.knowledge.document_store
        stamped = declared_successor(docs.get(TARGET)["metadata"])
        assert stamped is not None
        proposal = corrections_mod._require_proposal(registry, pid)
        corrections_mod._record_apply_started(registry, proposal, "doc-own")
        docs.put("doc-own", X_TEXT, _confidential_meta())
        _archive_by_cli(monkeypatch, registry, "doc-own")
        _relabel_target_higher(registry)
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "successor_label_mismatch"
        assert body["mismatched_successor_ids"] == [stamped]
        assert body["live_successor_ids"] == [stamped]
        for message in (body["message"], plain(text.output)):
            assert (
                f"pending: {_archive_one(stamped)}, then restore doc-own and "
                "re-run apply to finish the correction, or reject"
            ) in message
        monkeypatch.setattr(curate_cli, "_get_registry", lambda: registry)
        argv = ["curate", "restore", "--item-id", "doc-own", "--reason", "finish"]
        # Out of order, the restore is refused while the stamped one is live.
        early = runner.invoke(app, [*argv, "--format", "json"])
        assert early.exit_code == EXIT_VALIDATION, early.output
        assert "retention_restore_sibling_successor_live" in early.output
        _archive_by_cli(monkeypatch, registry, stamped)
        restored = runner.invoke(app, [*argv, "--format", "json"])
        assert restored.exit_code == EXIT_OK, restored.output
        result = _run("apply", pid, "--format", "json")
        assert result.exit_code == EXIT_OK, result.output
        assert json.loads(result.output)["successor_id"] == "doc-own"
        assert _live_holders(registry) == ["doc-own"]
        own = docs.get("doc-own")
        assert own["metadata"][DATA_CLASSIFICATION_KEY] == _confidential()
        assert declared_successor(docs.get(TARGET)["metadata"]) == "doc-own"
        assert _status(pid) == "applied"

    def test_an_archived_lowered_successor_is_not_in_the_finish_advice(
        self, registry: StoreRegistry
    ) -> None:
        """Only a live label-mismatched successor is archived before the re-run.

        An archived one no longer blocks the new successor, so the finish route
        stays "remove the cause and re-run apply", and only the live edited
        successor is left to archive after finishing.
        """
        pid = _propose(registry)
        proposal = corrections_mod._require_proposal(registry, pid)
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        corrections_mod._record_apply_started(registry, proposal, "doc-low")
        docs.put(
            "doc-low",
            X_TEXT,
            {
                DATA_CLASSIFICATION_KEY: {"sensitivity": "public"},
                LIFECYCLE_KEY: archived,
            },
        )
        corrections_mod._record_apply_started(registry, proposal, "doc-edited")
        docs.put("doc-edited", f"{X_TEXT} (edited by hand)", _confidential_meta())
        docs.put(TARGET, T_TEXT, {**_confidential_meta(), LIFECYCLE_KEY: archived})
        text, js = _both("apply", pid)
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert body["refusal"] == "target_archived"
        assert body["successor_id"] is None
        assert body["live_successor_ids"] == ["doc-edited"]
        for message in (body["message"], plain(text.output)):
            assert (
                "remove the cause and re-run apply to finish the correction (it "
                f"writes a new successor), then {_archive_one('doc-edited')}, "
                f"which finishing leaves served beside the superseded {TARGET}"
            ) in message
            assert "archive doc-low" not in message


def _confidential_meta() -> dict[str, Any]:
    return {DATA_CLASSIFICATION_KEY: _confidential()}


def _finish_past_a_lowered_successor(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry, *, stamped: bool
) -> tuple[str, str, str]:
    """Interrupt an apply, lower its successor, archive it, finish with a new one.

    ``stamped`` interrupts after the target was stamped superseded by the
    first successor (so archiving it clears that stamp), otherwise before.
    """
    docs = reg.knowledge.document_store
    if stamped:
        pid = _lose_the_verdict(monkeypatch, reg)
        old = declared_successor(docs.get(TARGET)["metadata"])
        assert old is not None
    else:
        pid, old = _write_without_stamping(monkeypatch, reg)
    _relabel_target_higher(reg)
    _archive_by_cli(monkeypatch, reg, old)
    result = _run("apply", pid, "--format", "json")
    assert result.exit_code == EXIT_OK, result.output
    new = json.loads(result.output)["successor_id"]
    assert _live_holders(reg) == [new]
    return pid, str(old), str(new)


def _restore_as(reg: StoreRegistry, sid: str, clearance: str) -> CommandResult:
    from trellis.mutate import build_curate_executor

    return build_curate_executor(reg, clearance=clearance).execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.RETENTION_RESTORE,
            args={"item_ids": [sid], "reason": "want the old one back"},
            target_type="retention_restore",
            requested_by="test",
        )
    )


def _restore_refusals(reg: StoreRegistry) -> list[dict[str, Any]]:
    (event,) = reg.operational.event_log.get_events(
        event_type=EventType.RETENTION_RESTORED, order="desc", limit=1
    )
    return list(event.payload["refused_items"])


def _restore_many(
    reg: StoreRegistry, sids: list[str], clearance: str = "restricted"
) -> CommandResult:
    from trellis.mutate import build_curate_executor

    return build_curate_executor(reg, clearance=clearance).execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.RETENTION_RESTORE,
            args={"item_ids": sids, "reason": "want them back"},
            target_type="retention_restore",
            requested_by="test",
        )
    )


def _force_live(reg: StoreRegistry, sid: str) -> None:
    """Un-archive ``sid`` behind the handler's back, as an older build could."""
    docs = reg.knowledge.document_store
    row = docs.get(sid)
    current = Lifecycle(state="current").model_dump(mode="json")
    docs.put(sid, row["content"], {**row["metadata"], LIFECYCLE_KEY: current})


def _interrupt_a_second_apply(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry
) -> tuple[str, str, str]:
    """An interrupted apply's successor lowered and archived, then a second
    apply interrupted after writing a new one: the proposal stays pending."""
    import trellis.mcp.supersession as supersession_mod

    pid, old = _write_without_stamping(monkeypatch, reg)
    _relabel_target_higher(reg)
    _archive_by_cli(monkeypatch, reg, old)
    real = supersession_mod.supersede_document
    monkeypatch.setattr(
        supersession_mod, "supersede_document", lambda *a, **k: "store down"
    )
    result = _run("apply", pid, "--format", "json")
    monkeypatch.setattr(supersession_mod, "supersede_document", real)
    assert result.exit_code == EXIT_STORE, result.output
    new = json.loads(result.output)["successor_id"]
    assert _live_holders(reg) == [new]
    assert _status(pid) == "pending"
    return pid, old, str(new)


def _leak_blob(
    reg: StoreRegistry, clearance: str, sids: list[str]
) -> tuple[CommandResult, str]:
    """Restore ``sids`` and gather everything the caller or a log can see.

    Every caller also gets a check that no stored row's text reaches the
    result, an event or a log entry, on the success path as on the error
    path (#1406 item 4): the hidden-id checks alone pass a log line that
    prints row content.
    """
    import structlog

    texts = {
        str(d["content"])
        for d in reg.knowledge.document_store.list_documents(limit=10000)
        if d["content"]
    }
    log = reg.operational.event_log
    before = len(log.get_events(limit=10000))
    # An earlier CLI call in the test pinned the module loggers; unpinned,
    # capture_logs records nothing and the log half of the check is vacuous.
    reset_structlog_global_state()
    with structlog.testing.capture_logs() as logs:
        result = _restore_many(reg, sids, clearance)
    events = log.get_events(limit=10000)[before:]
    blob = json.dumps(
        {
            "message": result.message,
            "warnings": result.warnings,
            "metadata": result.model_dump(mode="json"),
            "events": [
                {"t": str(e.event_type), "p": e.payload, "m": e.metadata}
                for e in events
            ],
            "logs": logs,
        },
        default=str,
    )
    leaked = sorted(t for t in texts if t in blob)
    assert leaked == [], f"row text reached the restore's output: {leaked}"
    return result, blob


class TestRestoringAReplacedSuccessor:
    """#1380: a correction successor is never restored beside another one.

    Rule 1: a successor of an applied proposal other than the one apply
    finished with is always refused (``retention_restore_superseded_successor``).
    Rule 2: any other successor is refused while another successor of the
    same proposal is live (``retention_restore_sibling_successor_live``).
    """

    @pytest.mark.parametrize("stamped", [False, True])
    @pytest.mark.parametrize("clearance", ["internal", "confidential", "restricted"])
    def test_refused_at_every_clearance(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        stamped: bool,
        clearance: str,
    ) -> None:
        pid, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=stamped
        )
        docs = registry.knowledge.document_store
        before = {sid: docs.get(sid) for sid in (TARGET, old, new)}
        result, blob = _leak_blob(registry, clearance, [old])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == old
        assert refused["code"] == "retention_restore_superseded_successor"
        message = refused["message"]
        assert old in message
        assert "a successor a correction did not finish with is never" in message
        # The finisher is live, so nothing is to be restored or saved anew.
        assert "save_memory" not in message
        # The withdrawn advice is gone: archiving the later one never helps.
        assert "trellis curate archive" not in message
        assert "first, then restore" not in message
        if clearance == "restricted":
            assert f"correction {pid} was applied with {new}" in message
            assert f"Nothing needs restoring: {new} is live" in message
        else:
            # Counted, not named: the later successor is confidential.
            for hidden in (new, pid, TARGET):
                assert hidden not in blob
            assert "applied with another successor" in message
            assert (
                "Nothing needs restoring: the proposal's finishing successor is live"
            ) in message
        assert {sid: docs.get(sid) for sid in (TARGET, old, new)} == before
        assert _live_holders(registry) == [new]
        assert _served(registry) == {new}

    @pytest.mark.parametrize("stamped", [False, True])
    def test_refused_after_the_finishing_one_is_archived(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, stamped: bool
    ) -> None:
        """The withdrawn route: archiving the finisher no longer opens the old
        one, which in the unstamped variant would serve it beside the target."""
        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=stamped
        )
        _archive_by_cli(monkeypatch, registry, new)
        result = _restore_as(registry, old, "restricted")
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_superseded_successor"
        # B1: the advice restores the finisher; it never offers save_memory,
        # which beside an archived finisher would write a third holder.
        assert f"restore {new} instead" in refused["message"]
        assert "save_memory" not in refused["message"]
        assert _live_holders(registry) == []
        assert is_archived(registry.knowledge.document_store.get(old)["metadata"])

    @pytest.mark.parametrize("clearance", ["internal", "confidential"])
    def test_below_restricted_the_finisher_is_not_named(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        pid, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, new)
        result, blob = _leak_blob(registry, clearance, [old])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_superseded_successor"
        assert (
            "restore the proposal's finishing successor (an operator at "
            "restricted clearance sees which) instead"
        ) in refused["message"]
        assert "save_memory" not in refused["message"]
        for hidden in (new, pid, TARGET):
            assert hidden not in blob

    @pytest.mark.parametrize("stamped", [False, True])
    def test_the_strand_advice_serves_one_copy_and_stamps_the_target(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, stamped: bool
    ) -> None:
        """B1, end to end through the CLI.

        An interrupted apply writes S1; the target is relabelled higher; S1 is
        archived; a re-apply finishes with S2; the operator archives S2.
        Restoring S1 is refused, and its advice, followed, leaves exactly one
        live holder of the corrected text with the target stamped by it.
        """
        from trellis_cli import curate as curate_cli

        _, s1, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=stamped
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        monkeypatch.setattr(curate_cli, "_get_registry", lambda: registry)

        def restore(sid: str) -> Any:
            argv = ["curate", "restore", "--item-id", sid, "--reason", "want it"]
            return runner.invoke(app, [*argv, "--format", "json"])

        refused = restore(s1)
        assert refused.exit_code == EXIT_VALIDATION, refused.output
        told = json.dumps(json.loads(refused.output))
        assert "retention_restore_superseded_successor" in told
        assert f"restore {s2} instead" in told, told
        assert "save_memory" not in told
        followed = restore(s2)
        assert followed.exit_code == EXIT_OK, followed.output
        assert _live_holders(registry) == [s2]
        assert declared_successor(docs.get(TARGET)["metadata"]) == s2
        assert _served(registry) == {s2}

    def test_refused_when_the_finishing_one_is_gone(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        assert registry.knowledge.document_store.delete(new)
        result = _restore_as(registry, old, "restricted")
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_superseded_successor"
        # B1 (b): only with the finisher gone is a fresh save the way back.
        message = refused["message"]
        assert "The successor it was applied with no longer exists" in message
        assert (
            "save it as a new memory with save_memory(content=<the text>, "
            "supersedes=<the document it replaces>)"
        ) in message
        assert "restore" not in message.split("no longer exists")[1]
        assert _live_holders(registry) == []

    def test_a_rejected_corrections_successor_is_restored_once_none_is_live(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """N2: the rejected wording says what the code does.

        Refused while a sibling is live, with the rejected advice (not the
        pending one); restored once that sibling is archived, then served
        beside the target, which nothing stamps.
        """
        pid, old, new = _interrupt_a_second_apply(monkeypatch, registry)
        rejected = _run("reject", pid, "--reason", "not needed", "--format", "json")
        assert rejected.exit_code == EXIT_OK, rejected.output
        assert _status(pid) == "rejected"
        result = _restore_as(registry, old, "restricted")
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_sibling_successor_live"
        message = refused["message"]
        assert "The correction was rejected" in message
        assert f"archive {new} first, then restore it" in message
        assert "Settle the correction instead" not in message
        # #1397: the old wording, which said the code did the opposite, is gone
        # from the message and from the operator guide alike.
        assert "withdrawn, not restored" not in message
        assert "withdrawn, not restored" not in _OPERATIONS_GUIDE.read_text()
        _archive_by_cli(monkeypatch, registry, new)
        result = _restore_as(registry, old, "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _live_holders(registry) == [old]
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) is None

    @pytest.mark.parametrize("holders", [1, 2])
    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_a_successor_is_refused_while_another_live_row_holds_its_text(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        clearance: str,
        holders: int,
    ) -> None:
        """Rule 3: the old advice was followed and wrote S3; S2 stays archived.

        With a second readable live holder the count (or the list) covers both.
        """
        pid, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        # What save_memory(content=X, supersedes=TARGET) writes once #1389
        # skips the archived holders: a fresh, live row with the same text.
        live = ["doc-s3", "doc-s4"][:holders]
        for sid in live:
            docs.put(sid, X_TEXT, _confidential_meta())
        before = {sid: docs.get(sid) for sid in (TARGET, s2, *live)}
        result, blob = _leak_blob(registry, clearance, [s2])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == s2
        assert refused["code"] == "retention_restore_successor_text_live"
        message = refused["message"]
        assert "would serve the corrected text twice" in message
        if clearance == "restricted":
            assert (
                f"live document(s) {', '.join(live)} already hold the same text"
            ) in message
        else:
            assert (
                f"{holders} other live document(s) already hold the same text"
            ) in message
            for hidden in (*live, pid, TARGET):
                assert hidden not in blob
        assert {sid: docs.get(sid) for sid in (TARGET, s2, *live)} == before
        assert sorted(_live_holders(registry)) == live

    def test_rule_three_ignores_a_document_that_is_no_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Identical corpus files are legitimate (#1392): only successors."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result = _restore_as(registry, "doc-copy-a", "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _restore_refusals(registry) == []
        assert sorted(_live_holders(registry)) == ["doc-copy-a", "doc-copy-b"]
        # #1392: restored, but told the text is already live.
        assert any("doc-copy-b already hold" in w for w in result.warnings)

    def test_rule_three_survives_a_store_without_exclude_ids(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """N1 on the restore path: the walk stops, the restore is judged on
        what it saw, and nothing raises ``TypeError``."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        real = type(docs).get_by_hash

        def old_get_by_hash(content_hash: str) -> dict[str, Any] | None:
            return real(docs, content_hash)

        monkeypatch.setattr(docs, "get_by_hash", old_get_by_hash)
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _live_holders(registry) == [s2]
        # #1397: failing open is said in the result, not only in a log line.
        (note,) = [w for w in result.warnings if "could not list past" in w]
        assert f"{s2} is a correction successor" in note
        assert "get_by_hash takes no exclude_ids" in note

    def test_rule_three_asks_an_old_store_once_without_exclude_ids(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """N1: the first ask carries no ``exclude_ids``, so a store that
        predates it and answers with a live holder still refuses the restore."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        docs.put("doc-s3", X_TEXT, _confidential_meta())
        real = type(docs).get_by_hash

        def old_get_by_hash(content_hash: str) -> dict[str, Any] | None:
            # Answers with a live holder when there is one, as a store may.
            return docs.get("doc-s3") or real(docs, content_hash)

        monkeypatch.setattr(docs, "get_by_hash", old_get_by_hash)
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_successor_text_live"
        assert _live_holders(registry) == ["doc-s3"]

    @pytest.mark.parametrize("order", ["old_first", "new_first"])
    @pytest.mark.parametrize("stamped", [False, True])
    def test_batch_order_does_not_matter(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        order: str,
        stamped: bool,
    ) -> None:
        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=stamped
        )
        _archive_by_cli(monkeypatch, registry, new)
        sids = [old, new] if order == "old_first" else [new, old]
        result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == old
        assert refused["code"] == "retention_restore_superseded_successor"
        assert _live_holders(registry) == [new]
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) == new
        assert _served(registry) == {new}

    @pytest.mark.parametrize("stamped", [False, True])
    def test_two_commands_old_then_new(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, stamped: bool
    ) -> None:
        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=stamped
        )
        _archive_by_cli(monkeypatch, registry, new)
        first = _restore_many(registry, [old])
        assert first.status is CommandStatus.REJECTED
        second = _restore_many(registry, [new])
        assert second.status is CommandStatus.SUCCESS, second.message
        assert _live_holders(registry) == [new]
        assert _served(registry) == {new}

    @pytest.mark.parametrize("clearance", ["internal", "restricted"])
    def test_an_interrupted_second_apply_refuses_the_old_one(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        """Rule 2 on a pending proposal: its new successor is live."""
        pid, old, new = _interrupt_a_second_apply(monkeypatch, registry)
        result, blob = _leak_blob(registry, clearance, [old])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == old
        assert refused["code"] == "retention_restore_sibling_successor_live"
        message = refused["message"]
        assert "trellis curate corrections apply" in message
        if clearance == "restricted":
            assert f"another successor of correction {pid} is live ({new})" in message
        else:
            for hidden in (new, pid, TARGET):
                assert hidden not in blob
            assert "1 other successor(s) of the correction" in message
        assert _live_holders(registry) == [new]

    @pytest.mark.parametrize("first", [0, 1])
    def test_a_pending_batch_restores_only_its_first_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, first: int
    ) -> None:
        """Rule 2 within one batch: the earlier item, once restored, is live."""
        _, old, new = _interrupt_a_second_apply(monkeypatch, registry)
        _archive_by_cli(monkeypatch, registry, new)
        assert _live_holders(registry) == []
        sids = [old, new] if first == 0 else [new, old]
        result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == sids[1]
        assert refused["code"] == "retention_restore_sibling_successor_live"
        assert _live_holders(registry) == [sids[0]]

    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_the_finishing_one_is_refused_while_a_sibling_is_live(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        """Rule 2 on the finisher: an old successor live from before the rule."""
        pid, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, new)
        _force_live(registry, old)
        result, blob = _leak_blob(registry, clearance, [new])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == new
        assert refused["code"] == "retention_restore_sibling_successor_live"
        message = refused["message"]
        assert "The correction was applied with this one" in message
        if clearance == "restricted":
            assert f"is live ({old})" in message
            assert f"archive {old} first, then restore it" in message
        else:
            for hidden in (old, pid, TARGET):
                assert hidden not in blob
            assert "archive them first" in message
        # Following the advice: archive the old one, then the finisher restores.
        _archive_by_cli(monkeypatch, registry, old)
        assert _restore_as(registry, new, clearance).status is CommandStatus.SUCCESS
        assert _live_holders(registry) == [new]
        assert _served(registry) == {new}

    def test_a_live_replaced_successor_is_skipped_not_refused(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The archived-state check comes first: nothing to restore, no refusal."""
        _, old, _ = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _force_live(registry, old)
        result = _restore_as(registry, old, "restricted")
        assert result.status is CommandStatus.SUCCESS
        assert "1 not archived (skipped)" in result.message
        assert _restore_refusals(registry) == []

    def test_the_cli_refuses_in_both_formats(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis_cli import curate as curate_cli

        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        monkeypatch.setattr(curate_cli, "_get_registry", lambda: registry)
        argv = ["curate", "restore", "--item-id", old, "--reason", "want it"]
        text = runner.invoke(app, argv)
        js = runner.invoke(app, [*argv, "--format", "json"])
        assert text.exit_code == js.exit_code == EXIT_VALIDATION
        body = json.loads(js.output)
        assert "retention_restore_superseded_successor" in body["message"]
        assert "retention_restore_superseded_successor" in plain(text.output)
        assert _live_holders(registry) == [new]

    @pytest.mark.parametrize("clearance", ["internal", "confidential", "restricted"])
    def test_the_finishing_successor_restores_unchanged(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        """The successor apply finished with, no sibling live: restore as before."""
        _, _, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, new)
        docs = registry.knowledge.document_store
        assert declared_successor(docs.get(TARGET)["metadata"]) is None
        result = _restore_as(registry, new, clearance)
        if clearance == "internal":
            # The finishing successor carries the target's confidential label,
            # so it reads as missing, exactly as before #1380.
            assert result.status is CommandStatus.SUCCESS
            assert "restored 0 item(s)" in result.message
            assert _restore_refusals(registry) == []
            assert is_archived(docs.get(new)["metadata"])
            return
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _restore_refusals(registry) == []
        assert declared_successor(docs.get(TARGET)["metadata"]) == new
        assert _live_holders(registry) == [new]
        assert _served(registry) == {new}


def _tombstone(reg: StoreRegistry, sid: str) -> None:
    """Leave only the blank archived row a redaction writes for ``sid``."""
    docs = reg.knowledge.document_store
    row = docs.get(sid)
    record = Lifecycle(state="archived", deprecation_reason="redacted")
    docs.put(
        sid, "", {**row["metadata"], LIFECYCLE_KEY: record.model_dump(mode="json")}
    )


def _restricted_meta() -> dict[str, Any]:
    return {
        DATA_CLASSIFICATION_KEY: DataClassification(
            sensitivity="restricted"
        ).model_dump(mode="json")
    }


def _duplicate_warnings(result: CommandResult) -> list[str]:
    return [w for w in result.warnings if "hold the same text" in w]


class TestRestoreBesideALiveCopy:
    """#1392 (warn, never refuse) and the #1397 clearance rule for rule 3."""

    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_a_plain_restore_beside_a_readable_holder_warns(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, _confidential_meta())
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result, blob = _leak_blob(registry, clearance, ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 1 item(s)" in result.message
        assert _restore_refusals(registry) == []
        assert sorted(_live_holders(registry)) == ["doc-copy-a", "doc-copy-b"]
        (warning,) = _duplicate_warnings(result)
        assert "doc-copy-a was restored" in warning
        assert "pack-level semantic_dedup withholds all but one copy" in warning
        if clearance == "restricted":
            assert "live document(s) doc-copy-b already hold the same text" in (warning)
        else:
            assert "1 other live document(s) already hold the same text" in warning
            assert "doc-copy-b" not in blob

    def test_a_plain_restore_beside_an_above_clearance_holder_is_silent(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, _restricted_meta())
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result, blob = _leak_blob(registry, "confidential", ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 1 item(s)" in result.message
        assert result.warnings == []
        for hidden in ("doc-copy-b", "same text", "other live document"):
            assert hidden not in blob
        assert sorted(_live_holders(registry)) == ["doc-copy-a", "doc-copy-b"]

    def test_a_plain_restore_with_no_live_copy_does_not_warn(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a", "doc-copy-b")
        result = _restore_as(registry, "doc-copy-a", "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _duplicate_warnings(result) == []

    def test_rule_three_ignores_an_above_clearance_holder(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A confidential caller is not refused over a restricted holder it
        cannot read, nor told one exists; a restricted caller still is."""
        pid, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        docs.put("doc-s3", X_TEXT, _restricted_meta())
        result, blob = _leak_blob(registry, "confidential", [s2])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 1 item(s)" in result.message
        assert _restore_refusals(registry) == []
        for hidden in ("doc-s3", "same text", "other live document", pid):
            assert hidden not in blob
        assert sorted(_live_holders(registry)) == sorted([s2, "doc-s3"])

    def test_rule_three_still_refuses_at_restricted_over_that_holder(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        registry.knowledge.document_store.put("doc-s3", X_TEXT, _restricted_meta())
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_successor_text_live"
        assert "live document(s) doc-s3 already hold" in refused["message"]
        assert _live_holders(registry) == ["doc-s3"]

    def test_a_successor_restore_beside_nothing_live_gives_no_fail_open_note(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert not [w for w in result.warnings if "could not list past" in w]
        assert _duplicate_warnings(result) == []

    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_a_redacted_finisher_is_gone_not_archived(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        """#1397: restoring a redaction's blank row is refused, so the advice
        never points at it; it gives the gone-finisher route instead."""
        _, old, new = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, new)
        _tombstone(registry, new)
        result = _restore_as(registry, old, clearance)
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_superseded_successor"
        message = refused["message"]
        assert "The successor it was applied with no longer exists" in message
        assert "supersedes=<the document it replaces>" in message
        assert f"restore {new} instead" not in message
        assert "restore the proposal's finishing successor" not in message

    @pytest.mark.parametrize("successor_first", [True, False])
    def test_batch_order_with_a_successor_and_a_plain_copy(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        successor_first: bool,
    ) -> None:
        """The order case operations.md documents: ``[S, D]`` restores both
        and warns on D; ``[D, S]`` restores D silently and refuses S."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        docs = registry.knowledge.document_store
        docs.put("doc-plain", X_TEXT, _confidential_meta())
        _archive_by_cli(monkeypatch, registry, s2, "doc-plain")
        sids = [s2, "doc-plain"] if successor_first else ["doc-plain", s2]
        result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        if successor_first:
            assert "restored 2 item(s)" in result.message
            assert _restore_refusals(registry) == []
            assert sorted(_live_holders(registry)) == sorted([s2, "doc-plain"])
            (warning,) = _duplicate_warnings(result)
            assert f"doc-plain was restored, but live document(s) {s2}" in warning
        else:
            assert "restored 1 item(s)" in result.message
            (refused,) = _restore_refusals(registry)
            assert refused["item_id"] == s2
            assert refused["code"] == "retention_restore_successor_text_live"
            assert _live_holders(registry) == ["doc-plain"]
            assert not [w for w in result.warnings if "was restored, but" in w]


def _count_hash_reads(monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry) -> list[int]:
    """Count the document store's ``get_by_hash`` calls from here on."""
    docs = reg.knowledge.document_store
    real = docs.get_by_hash
    calls = [0]

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls[0] += 1
        return real(*args, **kwargs)

    monkeypatch.setattr(docs, "get_by_hash", counted)
    return calls


def _precedent_holder(reg: StoreRegistry, *, node_meta: dict[str, Any]) -> str:
    """A promoted precedent's row holding X_TEXT, with its graph node."""
    pid = "precedent://learning/settle-window"
    reg.knowledge.document_store.put(pid, X_TEXT, {})
    reg.knowledge.graph_store.upsert_node(
        pid, "precedent", {"title": "settle window", **node_meta}
    )
    return pid


_ARCHIVED = Lifecycle(state="archived").model_dump(mode="json")
_ULID_OR_HEX = re.compile(
    r"\b[0-9A-HJKMNP-TV-Z]{26}\b|\b[0-9a-f]{8}-[0-9a-f-]{27}\b|\b[0-9a-f]{32}\b"
)
_ISO_TS = re.compile(r"\d{4}-\d\d-\d\dT[\d:.+Z-]+")


def _fresh_registry(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch
) -> StoreRegistry:
    """A second registry in one test, for comparing two store states."""
    stores = tmp_path / name
    stores.mkdir()
    reg = StoreRegistry(stores_dir=stores)
    reg.knowledge.document_store.put(TARGET, T_TEXT, {"title": "Calibration"})
    monkeypatch.setattr(corrections_mod, "_get_registry", lambda: reg)
    return reg


def _live_x_holders(reg: StoreRegistry) -> list[str]:
    return sorted(
        d["doc_id"]
        for d in reg.knowledge.document_store.list_documents(limit=1000)
        if d["content"] == X_TEXT and not is_archived(d.get("metadata"))
    )


def _normalized_restore(
    reg: StoreRegistry, clearance: str, sids: list[str], subs: dict[str, str]
) -> str:
    """Everything a restore shows (result, events, logs), with ids and times
    replaced, so two store states can be compared byte for byte."""
    import structlog

    log = reg.operational.event_log
    before = len(log.get_events(limit=10000))
    # The CLI archive earlier in the test pinned every module logger to its
    # level; without this, capture_logs sees nothing and the log half of the
    # comparison is vacuous.
    reset_structlog_global_state()
    with structlog.testing.capture_logs() as logs:
        result = _restore_many(reg, sids, clearance)
    events = log.get_events(limit=10000)[before:]
    blob = json.dumps(
        {
            "status": result.status.value,
            "message": result.message,
            "warnings": result.warnings,
            "result_metadata": result.metadata,
            "events": [
                {"t": str(e.event_type), "p": e.payload, "src": e.source}
                for e in events
            ],
            "logs": logs,
        },
        default=str,
        sort_keys=True,
    )
    blob = blob.replace(result.command_id, "<CMD>")
    if reg.stores_dir is not None:
        blob = blob.replace(str(reg.stores_dir), "<STORES>")
    for real, token in subs.items():
        blob = blob.replace(real, token)
    return _ULID_OR_HEX.sub("<ID>", _ISO_TS.sub("<TS>", blob))


class TestRestoreHolderWalkBoundsAndHiding:
    """#1399 review: the holder walk is bounded, and a hidden holder is
    ignored by both the warning and rule 3, beside a readable one too."""

    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_the_warning_walk_stops_at_the_bound(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        copies = ["doc-copy-b", "doc-copy-c", "doc-copy-d"]
        for sid in copies:
            docs.put(sid, X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        monkeypatch.setattr(retention_mod, "MAX_HASH_HOLDERS", 1)
        calls = _count_hash_reads(monkeypatch, registry)
        result, blob = _leak_blob(registry, clearance, ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        # The restored row itself, one other holder, and the probe past it.
        assert calls[0] <= 3
        (warning,) = _duplicate_warnings(result)
        assert "more than 1 other documents hold" in warning
        assert sum(sid in blob for sid in copies) == (
            1 if clearance == "restricted" else 0
        )

    def test_a_named_list_names_at_most_five(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        copies = [f"doc-copy-{i}" for i in range(7)]
        for sid in copies:
            docs.put(sid, X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result = _restore_as(registry, "doc-copy-a", "restricted")
        (warning,) = _duplicate_warnings(result)
        assert sum(sid in warning for sid in copies) == retention_mod.MAX_NAMED_HOLDERS
        assert "and 2 more already hold the same text" in warning

    def test_a_bulk_batch_reads_linearly(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fifty archived copies of one text restored in one batch: each item
        walks at most the bound, so reads grow with the batch, not its square
        (unbounded, the last item alone walks every earlier copy)."""
        docs = registry.knowledge.document_store
        archived = Lifecycle(state="archived").model_dump(mode="json")
        sids = [f"doc-bp{i:02d}" for i in range(50)]
        for sid in sids:
            docs.put(sid, "the same licence boilerplate", {LIFECYCLE_KEY: archived})
        bound = 5
        monkeypatch.setattr(retention_mod, "MAX_HASH_HOLDERS", bound)
        calls = _count_hash_reads(monkeypatch, registry)
        result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 50 item(s)" in result.message
        assert calls[0] <= len(sids) * (bound + 2)
        warnings = _duplicate_warnings(result)
        # The first item finds only archived copies past the bound and says a
        # live one may lie beyond it; each later one finds the earlier ones.
        assert len(warnings) == len(sids)
        assert "none of the 5 checked is live" in warnings[0]
        for warning in warnings:
            assert sum(sid in warning for sid in sids) <= bound + 1

    @pytest.mark.parametrize("bound", [1, 50])
    def test_rule_three_is_not_bounded(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, bound: int
    ) -> None:
        """S1 and 60 other archived copies sit before the one live copy; the
        successor is still refused, however small the warning's bound."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        for i in range(60):
            docs.put(f"doc-arch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
        docs.put("doc-zz-live", X_TEXT, {})
        monkeypatch.setattr(retention_mod, "MAX_HASH_HOLDERS", bound)
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.REJECTED, result.message
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_successor_text_live"
        assert "doc-zz-live" in refused["message"]
        assert not [w for w in result.warnings if "unchecked" in w]

    @pytest.mark.parametrize("n_archived", [49, 60])
    def test_rule_three_refuses_past_archived_copies(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, n_archived: int
    ) -> None:
        """At the real bound: 49 or 60 archived copies, then a readable live
        one, as main refuses."""
        reg = _fresh_registry(tmp_path, "a", monkeypatch)
        _, _, s2 = _finish_past_a_lowered_successor(monkeypatch, reg, stamped=False)
        _archive_by_cli(monkeypatch, reg, s2)
        docs = reg.knowledge.document_store
        for i in range(n_archived):
            docs.put(f"doc-arch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
        docs.put("doc-zz-live", X_TEXT, {})
        result = _restore_many(reg, [s2], "restricted")
        assert result.status is CommandStatus.REJECTED, result.message
        assert s2 not in _live_x_holders(reg)

    def test_rule_three_refuses_past_hidden_copies(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Sixty live copies the caller cannot read, then one it can."""
        reg = _fresh_registry(tmp_path, "h", monkeypatch)
        _, _, s2 = _finish_past_a_lowered_successor(monkeypatch, reg, stamped=False)
        _archive_by_cli(monkeypatch, reg, s2)
        docs = reg.knowledge.document_store
        for i in range(60):
            docs.put(f"doc-hid-{i:03d}", X_TEXT, _restricted_meta())
        docs.put("doc-zz-readable", X_TEXT, _confidential_meta())
        result = _restore_many(reg, [s2], "confidential")
        assert result.status is CommandStatus.REJECTED, result.message
        assert s2 not in _live_x_holders(reg)

    @pytest.mark.parametrize("hidden_archived", [False, True])
    @pytest.mark.parametrize("live_last", [False, True])
    @pytest.mark.parametrize("pair", [(0, 60), (49, 60), (0, 49)])
    def test_the_plain_warning_does_not_depend_on_hidden_holders(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        pair: tuple[int, int],
        live_last: bool,
        hidden_archived: bool,
    ) -> None:
        """k copies the caller cannot read (live or archived) beside one
        readable live copy: the whole observable output is the same for each
        k, so the bound counts only readable holders. With ``live_last`` the
        hidden copies come first and 49 readable archived ones sit between
        them and the live copy, which is then exactly the 50th readable
        holder: counting any hidden row would push it past the bound."""
        hidden = _restricted_meta()
        if hidden_archived:
            hidden = {**hidden, LIFECYCLE_KEY: _ARCHIVED}
        out = []
        for k in pair:
            reg = _fresh_registry(tmp_path, f"p{k}", monkeypatch)
            docs = reg.knowledge.document_store
            docs.put("doc-copy-a", X_TEXT, {})
            if not live_last:
                docs.put("doc-copy-c", X_TEXT, {})
            for i in range(k):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, hidden)
            if live_last:
                for i in range(49):
                    docs.put(f"doc-rarch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
                docs.put("doc-copy-c", X_TEXT, {})
            _archive_by_cli(monkeypatch, reg, "doc-copy-a")
            out.append(_normalized_restore(reg, "confidential", ["doc-copy-a"], {}))
        assert out[0] == out[1]
        assert "1 other live document(s) already hold the same text" in out[0]

    @pytest.mark.parametrize("pair", [(0, 60), (49, 60), (0, 49)])
    def test_rule_three_without_a_readable_copy_does_not_depend_on_hidden_ones(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, pair: tuple[int, int]
    ) -> None:
        out = []
        for k in pair:
            reg = _fresh_registry(tmp_path, f"r{k}", monkeypatch)
            pid, old, s2 = _finish_past_a_lowered_successor(
                monkeypatch, reg, stamped=False
            )
            _archive_by_cli(monkeypatch, reg, s2)
            docs = reg.knowledge.document_store
            for i in range(k):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, _restricted_meta())
            subs = {s2: "<S2>", old: "<OLD>", pid: "<PID>"}
            out.append(_normalized_restore(reg, "confidential", [s2], subs))
        assert out[0] == out[1]
        assert '"status": "success"' in out[0]

    def test_rule_three_refusal_does_not_depend_on_hidden_holders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        out = []
        for k in (0, 60):
            reg = _fresh_registry(tmp_path, f"q{k}", monkeypatch)
            pid, old, s2 = _finish_past_a_lowered_successor(
                monkeypatch, reg, stamped=False
            )
            _archive_by_cli(monkeypatch, reg, s2)
            docs = reg.knowledge.document_store
            docs.put("doc-a-readable", X_TEXT, _confidential_meta())
            for i in range(k):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, _restricted_meta())
            subs = {s2: "<S2>", old: "<OLD>", pid: "<PID>"}
            out.append(_normalized_restore(reg, "confidential", [s2], subs))
        assert out[0] == out[1]
        assert '"status": "rejected"' in out[0]

    def test_exactly_the_bound_of_other_holders_is_not_truncated(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The restored row is not one of the N: with the bound at 1 and one
        other holder, nothing lies past the bound."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        monkeypatch.setattr(retention_mod, "MAX_HASH_HOLDERS", 1)
        result = _restore_as(registry, "doc-copy-a", "confidential")
        (warning,) = _duplicate_warnings(result)
        assert "more than 1 other documents" not in warning
        assert "1 other live document(s) already hold the same text" in warning

    def test_a_list_of_exactly_five_has_no_more_suffix(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        copies = [f"doc-copy-{i}" for i in range(5)]
        for sid in copies:
            docs.put(sid, X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result = _restore_as(registry, "doc-copy-a", "restricted")
        (warning,) = _duplicate_warnings(result)
        assert all(sid in warning for sid in copies)
        assert " more already hold" not in warning

    @pytest.mark.parametrize("clearance", ["confidential", "restricted"])
    def test_a_bound_reached_with_none_live_says_so(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, clearance: str
    ) -> None:
        """55 readable archived copies and no live one: the walk stops at the
        bound with nothing live, and says a live copy past it may exist."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        for i in range(55):
            docs.put(f"doc-rarch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result = _restore_as(registry, "doc-copy-a", clearance)
        assert result.status is CommandStatus.SUCCESS, result.message
        (warning,) = _duplicate_warnings(result)
        assert (
            "more than 50 other documents you can read hold the same text and "
            "none of the 50 checked is live, so a live copy past them may "
            "exist unchecked" in warning
        )
        assert "doc-rarch-" not in warning

    def test_fewer_archived_holders_than_the_bound_say_nothing(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exactly 50 archived copies: the walk ends without passing the
        bound, so there is nothing unchecked to report."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        for i in range(50):
            docs.put(f"doc-rarch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result = _restore_as(registry, "doc-copy-a", "confidential")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _duplicate_warnings(result) == []

    @pytest.mark.parametrize("hidden_archived", [False, True])
    def test_the_none_live_note_does_not_depend_on_hidden_holders(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, hidden_archived: bool
    ) -> None:
        hidden = _restricted_meta()
        if hidden_archived:
            hidden = {**hidden, LIFECYCLE_KEY: _ARCHIVED}
        out = []
        for k in (0, 60):
            reg = _fresh_registry(tmp_path, f"n{k}", monkeypatch)
            docs = reg.knowledge.document_store
            docs.put("doc-copy-a", X_TEXT, {})
            for i in range(k // 2):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, hidden)
            for i in range(55):
                docs.put(f"doc-rarch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
            for i in range(k // 2, k):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, hidden)
            _archive_by_cli(monkeypatch, reg, "doc-copy-a")
            out.append(_normalized_restore(reg, "confidential", ["doc-copy-a"], {}))
        assert out[0] == out[1]
        assert "none of the 50 checked is live" in out[0]

    def test_a_successor_past_the_bound_gets_no_none_live_note(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rule 3 walked every holder of a successor's text and found none
        live, so the warning's "may exist unchecked" note would be false."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        for i in range(55):
            docs.put(f"doc-rarch-{i:03d}", X_TEXT, {LIFECYCLE_KEY: _ARCHIVED})
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _duplicate_warnings(result) == []

    def test_a_store_error_in_the_warning_does_not_fail_the_restore(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The warning runs after the row is written, so an error inside it
        must not mark the batch failed with the first item already live and
        the second never restored (#1399 re-gate, round 3)."""
        import structlog

        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        docs.put("doc-other", "something else entirely", {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a", "doc-other")

        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "driver hiccup"
            raise RuntimeError(msg)

        monkeypatch.setattr(docs, "get_by_hash", boom)
        reset_structlog_global_state()
        with structlog.testing.capture_logs() as logs:
            result = _restore_many(registry, ["doc-copy-a", "doc-other"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 2 item(s)" in result.message
        for sid in ("doc-copy-a", "doc-other"):
            assert not is_archived(docs.get(sid)["metadata"])
            assert (
                f"retention.restore: {sid} was restored, but the duplicate-text "
                "check could not run (RuntimeError)" in "\n".join(result.warnings)
            )
        # The warning names the exception's type only, never its message
        # (#1406 item 1).
        assert "driver hiccup" not in json.dumps(result.warnings)
        assert "driver hiccup" not in result.message
        event = "restore_duplicate_text_check_failed"
        failed = [e for e in logs if e["event"] == event]
        assert [e["item_id"] for e in failed] == ["doc-copy-a", "doc-other"]
        assert all(e["error_type"] == "RuntimeError" for e in failed)
        # ``capture_logs`` keeps ``exc_info`` as a flag, not rendered text, so
        # the substring checks below cannot see a traceback the production
        # renderer would print, message and all (#1406 item 3).
        assert [e for e in failed if "exc_info" in e] == []
        blob = json.dumps(logs, default=str)
        assert "driver hiccup" not in blob
        assert X_TEXT not in blob

    def test_a_store_error_in_the_warning_stays_out_of_cli_output(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1406 item 1: the text and json output carry the warning with the
        exception's type, and never its message."""
        from trellis_cli import curate as curate_cli

        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a", "doc-copy-b")

        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "driver hiccup"
            raise RuntimeError(msg)

        monkeypatch.setattr(docs, "get_by_hash", boom)
        monkeypatch.setattr(curate_cli, "_get_registry", lambda: registry)
        reason = ["--reason", "want it"]
        text = runner.invoke(
            app, ["curate", "restore", "--item-id", "doc-copy-a", *reason]
        )
        js = runner.invoke(
            app,
            [
                "curate",
                "restore",
                "--item-id",
                "doc-copy-b",
                *reason,
                "--format",
                "json",
            ],
        )
        assert text.exit_code == js.exit_code == EXIT_OK, text.output + js.output
        assert "could not run (RuntimeError)" in plain(text.output)
        body = json.loads(js.output)
        assert "could not run (RuntimeError)" in json.dumps(body)
        for out in (text.output, js.output):
            assert "driver hiccup" not in out
        for sid in ("doc-copy-a", "doc-copy-b"):
            assert not is_archived(docs.get(sid)["metadata"])

    @pytest.mark.parametrize("exc_type", [KeyboardInterrupt, SystemExit, GeneratorExit])
    def test_a_base_exception_in_the_warning_propagates(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        exc_type: type[BaseException],
    ) -> None:
        """#1406 item 2: the advisory wrapper catches ``Exception`` only, so an
        interrupt or exit raised in the warning walk is never swallowed into
        a "could not run" warning."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")

        def interrupt(*_a: Any, **_k: Any) -> Any:
            raise exc_type

        monkeypatch.setattr(docs, "get_by_hash", interrupt)
        with pytest.raises(exc_type):
            _restore_many(registry, ["doc-copy-a"])

    def test_the_warning_walk_runs_after_the_row_is_written(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1406 item 5: a "was restored" warning never precedes the write it
        reports, so every holder read sees the restored row already live."""
        docs = registry.knowledge.document_store
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        real = docs.get_by_hash
        seen: list[bool] = []

        def watched(*args: Any, **kwargs: Any) -> Any:
            seen.append(is_archived(docs.get("doc-copy-a")["metadata"]))
            return real(*args, **kwargs)

        monkeypatch.setattr(docs, "get_by_hash", watched)
        result = _restore_many(registry, ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert len(_duplicate_warnings(result)) == 1
        assert seen
        assert not any(seen)

    def test_rule_three_fails_closed_on_a_store_error(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rule 3 is a refusal, judged before the write: a store error in its
        walk leaves the successor archived and the command failed."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store

        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "driver hiccup"
            raise RuntimeError(msg)

        monkeypatch.setattr(docs, "get_by_hash", boom)
        result = _restore_as(registry, s2, "restricted")
        assert result.status is CommandStatus.FAILED, result.message
        assert is_archived(docs.get(s2)["metadata"])

    def test_the_warning_counts_only_the_readable_of_two_holders(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        docs = registry.knowledge.document_store
        docs.put("doc-hidden", X_TEXT, _restricted_meta())
        docs.put("doc-copy-a", X_TEXT, {})
        docs.put("doc-copy-b", X_TEXT, _confidential_meta())
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result, blob = _leak_blob(registry, "confidential", ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        (warning,) = _duplicate_warnings(result)
        assert "1 other live document(s) already hold the same text" in warning
        assert "doc-hidden" not in blob

    def test_rule_three_counts_only_the_readable_of_two_holders(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        _archive_by_cli(monkeypatch, registry, s2)
        docs = registry.knowledge.document_store
        docs.put("doc-hidden", X_TEXT, _restricted_meta())
        docs.put("doc-s3", X_TEXT, _confidential_meta())
        result, blob = _leak_blob(registry, "confidential", [s2])
        assert result.status is CommandStatus.REJECTED
        (refused,) = _restore_refusals(registry)
        assert refused["code"] == "retention_restore_successor_text_live"
        assert (
            "1 other live document(s) already hold the same text"
            in (refused["message"])
        )
        assert "doc-hidden" not in blob

    @pytest.mark.parametrize("node_hidden", [True, False])
    def test_a_promoted_precedent_holder_follows_its_node(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        node_hidden: bool,
    ) -> None:
        """The row's own label is readable; its graph node decides (the
        restore's own _row_hidden), so a hidden node hides the holder."""
        node_meta = (
            {"data_classification": {"sensitivity": "restricted"}}
            if node_hidden
            else {}
        )
        pid = _precedent_holder(registry, node_meta=node_meta)
        registry.knowledge.document_store.put("doc-copy-a", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, "doc-copy-a")
        result, blob = _leak_blob(registry, "confidential", ["doc-copy-a"])
        assert result.status is CommandStatus.SUCCESS, result.message
        if node_hidden:
            assert _duplicate_warnings(result) == []
            assert pid not in blob
        else:
            (warning,) = _duplicate_warnings(result)
            assert "1 other live document(s) already hold the same text" in warning


class _AskEveryTime(retention_mod._HashHolders):
    """The holder walk as it ran before #1401: every answer from the store."""

    def answer(self, digest: str, excluded: list[str]) -> dict[str, Any] | None:
        docs = self._registry.knowledge.document_store
        return (
            docs.get_by_hash(digest, exclude_ids=excluded)
            if excluded
            else docs.get_by_hash(digest)
        )

    def refresh(self, doc_id: str, before: dict[str, Any]) -> None:
        """Nothing is cached, so nothing is re-read (the pre-#1401 walk never
        read a row after writing it)."""


Y_TEXT = "the licence header every generated file carries"


def _archived_copies(reg: StoreRegistry, text: str, *sids: str) -> None:
    for sid in sids:
        reg.knowledge.document_store.put(sid, text, {LIFECYCLE_KEY: _ARCHIVED})


def _warning_for(result: CommandResult, sid: str) -> list[str]:
    return [w for w in _duplicate_warnings(result) if f"{sid} was restored" in w]


def _fault_the_re_read_of(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry, sid: str
) -> None:
    """``get(sid)`` raises once, right after ``sid``'s restore is written."""
    docs = reg.knowledge.document_store
    real_put, real_get = docs.put, docs.get
    armed = [False]

    def put(doc_id: str | None, *args: Any, **kwargs: Any) -> str:
        out = real_put(doc_id, *args, **kwargs)
        armed[0] = armed[0] or doc_id == sid
        return out

    def get(doc_id: str) -> dict[str, Any] | None:
        if armed[0] and doc_id == sid:
            armed[0] = False
            msg = "connection reset"
            raise RuntimeError(msg)
        return real_get(doc_id)

    monkeypatch.setattr(docs, "put", put)
    monkeypatch.setattr(docs, "get", get)


def _rewrite_text_on_put(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry, sid: str, text: str
) -> None:
    """A store whose write of ``sid`` stores ``text`` instead (a plugin
    store that normalizes content); no built-in store does this."""
    docs = reg.knowledge.document_store
    real_put = docs.put

    def put(doc_id: str | None, content: str, *args: Any, **kwargs: Any) -> str:
        return real_put(doc_id, text if doc_id == sid else content, *args, **kwargs)

    monkeypatch.setattr(docs, "put", put)


def _old_signature_get_by_hash(
    monkeypatch: pytest.MonkeyPatch, reg: StoreRegistry
) -> None:
    """A store whose ``get_by_hash`` predates ``exclude_ids``."""
    docs = reg.knowledge.document_store
    real = docs.get_by_hash

    def get_by_hash(digest: str, **kwargs: Any) -> dict[str, Any] | None:
        if kwargs:
            msg = "get_by_hash() got an unexpected keyword argument 'exclude_ids'"
            raise TypeError(msg)
        return real(digest)

    monkeypatch.setattr(docs, "get_by_hash", get_by_hash)


def _archive_by_executor(reg: StoreRegistry, doc_id: str) -> None:
    from trellis.mutate import build_curate_executor

    build_curate_executor(reg, clearance="restricted").execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.RETENTION_ARCHIVE,
            args={"doc_id": doc_id, "reason": "withdrawn"},
            target_id=doc_id,
            target_type="document",
            requested_by="test:archive",
        )
    )


_Shape = tuple[str, list[str], dict[str, str]]


def _shape_copies(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    sids = [f"doc-q{i:02d}" for i in range(60)]
    _archived_copies(reg, X_TEXT, *sids)
    return "restricted", sids, {}


def _shape_mixed(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    sids = [f"doc-q{i:02d}" for i in range(60)]
    for i, sid in enumerate(sids):
        _archived_copies(reg, Y_TEXT if i % 3 == 0 else X_TEXT, sid)
    return "restricted", sids, {}


def _shape_hidden(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    for i in range(20):
        reg.knowledge.document_store.put(f"doc-hid-{i:03d}", X_TEXT, _restricted_meta())
    sids = [f"doc-q{i:02d}" for i in range(60)]
    _archived_copies(reg, X_TEXT, *sids)
    return "confidential", sids, {}


def _successor_batch(
    reg: StoreRegistry, patch: pytest.MonkeyPatch, plain: list[str]
) -> tuple[str, dict[str, str]]:
    pid, old, s2 = _finish_past_a_lowered_successor(patch, reg, stamped=False)
    for sid in plain:
        reg.knowledge.document_store.put(sid, X_TEXT, {})
    _archive_by_cli(patch, reg, s2, *plain)
    return s2, {s2: "<S2>", old: "<OLD>", pid: "<PID>"}


def _shape_successor(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    s2, subs = _successor_batch(reg, patch, ["doc-p0", "doc-p1"])
    return "restricted", ["doc-p0", s2, "doc-p1"], subs


def _shape_old_signature(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    s2, subs = _successor_batch(reg, patch, ["doc-p0", "doc-p1"])
    _old_signature_get_by_hash(patch, reg)
    return "restricted", ["doc-p0", s2, "doc-p1"], subs


def _shape_duplicates_and_refusals(
    reg: StoreRegistry, patch: pytest.MonkeyPatch
) -> _Shape:
    s2, subs = _successor_batch(reg, patch, ["doc-p0", "doc-p1", "doc-p2"])
    sids = ["doc-p0", "doc-p0", s2, "doc-p1", "doc-nope", "doc-p0", s2, "doc-p2"]
    return "restricted", sids, subs


def _shape_restamp(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    """A restored successor re-stamps a target that is itself a holder."""
    docs = reg.knowledge.document_store
    stamp = Lifecycle(state="superseded", superseded_by="doc-succ")
    docs.put("doc-tgt", X_TEXT, {LIFECYCLE_KEY: stamp.model_dump(mode="json")})
    docs.put("doc-succ", X_TEXT, {})
    _archive_by_executor(reg, "doc-succ")
    _archived_copies(reg, X_TEXT, "doc-q0", "doc-q1", "doc-q2")
    return "restricted", ["doc-q0", "doc-succ", "doc-q1", "doc-q2"], {}


def _shape_transient_error(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    """One ``get_by_hash`` fails once mid-walk; the next walk asks again."""
    docs = reg.knowledge.document_store
    sids = [f"doc-q{i}" for i in range(6)]
    _archived_copies(reg, X_TEXT, *sids)
    real = docs.get_by_hash
    fired = [False]

    def flaky(digest: str, **kwargs: Any) -> dict[str, Any] | None:
        if not fired[0] and len(kwargs.get("exclude_ids", ())) == 2:
            fired[0] = True
            msg = "connection reset"
            raise RuntimeError(msg)
        return real(digest, **kwargs)

    patch.setattr(docs, "get_by_hash", flaky)
    return "restricted", sids, {}


def _small_bound(clearance: str) -> Any:
    def shape(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
        """Hidden holders interleaved with copies past a bound of 2."""
        patch.setattr(retention_mod, "MAX_HASH_HOLDERS", 2)
        docs = reg.knowledge.document_store
        sids = []
        for i in range(8):
            if i % 2:
                docs.put(f"doc-h{i}", X_TEXT, _restricted_meta())
            sids.append(f"doc-q{i}")
            _archived_copies(reg, X_TEXT, f"doc-q{i}")
        docs.put("doc-live-late", X_TEXT, {})
        return clearance, list(reversed(sids)), {}

    return shape


def _shape_chunks(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    """A chunk holder is judged by its parent's label."""
    from trellis.ingest_corpus.models import chunk_doc_id

    docs = reg.knowledge.document_store
    docs.put("doc-par-hidden", "parent body", _restricted_meta())
    docs.put("doc-par-open", "parent body two", {})
    docs.put(chunk_doc_id("doc-par-hidden", 0), X_TEXT, {})
    _archived_copies(reg, X_TEXT, chunk_doc_id("doc-par-open", 0), "doc-q0", "doc-q1")
    return "confidential", ["doc-q0", chunk_doc_id("doc-par-open", 0), "doc-q1"], {}


def _precedent(node_hidden: bool) -> Any:
    def shape(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
        """A promoted precedent's row is judged by its graph node."""
        meta = (
            {"data_classification": {"sensitivity": "restricted"}}
            if node_hidden
            else {}
        )
        _precedent_holder(reg, node_meta=meta)
        _archived_copies(reg, X_TEXT, "doc-q0", "doc-q1", "doc-q2")
        _archived_copies(reg, Y_TEXT, "doc-y0")
        return "confidential", ["doc-q0", "doc-y0", "doc-q1", "doc-q2"], {}

    return shape


def _shape_read_fault(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    sids = ["doc-q0", "doc-q1", "doc-q2"]
    _archived_copies(reg, X_TEXT, *sids)
    _fault_the_re_read_of(patch, reg, "doc-q1")
    return "restricted", sids, {}


def _shape_text_rewrite(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    _archived_copies(reg, X_TEXT, "doc-q0", "doc-q1")
    _archived_copies(reg, Y_TEXT, "doc-y0", "doc-y1")
    _rewrite_text_on_put(patch, reg, "doc-q1", Y_TEXT)
    return "restricted", ["doc-y0", "doc-q0", "doc-q1", "doc-y1"], {}


def _shape_text_rewrite_unseen(reg: StoreRegistry, patch: pytest.MonkeyPatch) -> _Shape:
    """As ``text_rewrite``, but no earlier walk returned the rewritten row:
    its write moves it into a text whose answers are already cached."""
    _archived_copies(reg, X_TEXT, "doc-q1")
    _archived_copies(reg, Y_TEXT, "doc-y0", "doc-y1")
    _rewrite_text_on_put(patch, reg, "doc-q1", Y_TEXT)
    return "restricted", ["doc-y0", "doc-q1", "doc-y1"], {}


def _without_cache_logs(blob: str) -> str:
    """``blob`` less the cache's own fault log, which a walk with no cache
    cannot emit; the direct read-fault test pins that line."""
    data = json.loads(blob)
    data["logs"] = [
        e for e in data["logs"] if e["event"] != "restore_holder_cache_refresh_failed"
    ]
    return json.dumps(data, sort_keys=True)


_EQUIVALENCE_SHAPES = {
    "copies": _shape_copies,
    "mixed": _shape_mixed,
    "hidden": _shape_hidden,
    "successor": _shape_successor,
    "old_signature": _shape_old_signature,
    "duplicates_and_refusals": _shape_duplicates_and_refusals,
    "restamp": _shape_restamp,
    "transient_error": _shape_transient_error,
    "small_bound_confidential": _small_bound("confidential"),
    "small_bound_internal": _small_bound("internal"),
    "chunks": _shape_chunks,
    "precedent_hidden": _precedent(True),
    "precedent_open": _precedent(False),
    "read_fault": _shape_read_fault,
    "text_rewrite": _shape_text_rewrite,
    "text_rewrite_unseen": _shape_text_rewrite_unseen,
}


class TestRestoreAsksEachTextOncePerBatch:
    """#1401: a batch's holder walks share its ``get_by_hash`` answers, and
    what each item is told is what a walk asking the store afresh is told."""

    def test_a_bulk_batch_asks_the_store_about_one_text_a_bounded_number_of_times(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        sids = [f"doc-bp{i:03d}" for i in range(120)]
        _archived_copies(registry, X_TEXT, *sids)
        calls = _count_hash_reads(monkeypatch, registry)
        result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 120 item(s)" in result.message
        # The bound, the probe past it, and the first answer: once per batch.
        assert calls[0] == retention_mod.MAX_HASH_HOLDERS + 2
        assert len(_duplicate_warnings(result)) == len(sids)

    def test_hidden_holders_cost_one_read_each_per_batch_not_per_item(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        counts = []
        for k in (0, 30):
            reg = _fresh_registry(tmp_path, f"c{k}", monkeypatch)
            docs = reg.knowledge.document_store
            for i in range(k):
                docs.put(f"doc-hid-{i:03d}", X_TEXT, _restricted_meta())
            sids = [f"doc-r{i:02d}" for i in range(10)]
            _archived_copies(reg, X_TEXT, *sids)
            calls = _count_hash_reads(monkeypatch, reg)
            result = _restore_many(reg, sids, "confidential")
            assert result.status is CommandStatus.SUCCESS, result.message
            counts.append(calls[0])
        assert counts[1] - counts[0] == 30

    def test_an_item_restored_earlier_is_a_live_holder_for_a_later_one(
        self, registry: StoreRegistry
    ) -> None:
        """(a) The first item's walk read the second and third archived; the
        third is still told the second is live once the batch restored it."""
        _archived_copies(registry, X_TEXT, "doc-copy-a", "doc-copy-b", "doc-copy-c")
        result = _restore_many(registry, ["doc-copy-a", "doc-copy-b", "doc-copy-c"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _warning_for(result, "doc-copy-a") == []
        (second,) = _warning_for(result, "doc-copy-b")
        assert "live document(s) doc-copy-a already hold" in second
        (third,) = _warning_for(result, "doc-copy-c")
        assert "live document(s) doc-copy-a, doc-copy-b already hold" in third

    def test_a_holder_restored_mid_batch_refuses_a_later_successor(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """(b) A plain item's warning walk read the holder archived; the batch
        then restores that holder, and rule 3, judged before the successor's
        write, still counts it live."""
        _, _, s2 = _finish_past_a_lowered_successor(
            monkeypatch, registry, stamped=False
        )
        docs = registry.knowledge.document_store
        docs.put("doc-d-plain", X_TEXT, {})
        docs.put("doc-h-plain", X_TEXT, {})
        _archive_by_cli(monkeypatch, registry, s2, "doc-d-plain", "doc-h-plain")
        result = _restore_many(registry, ["doc-d-plain", "doc-h-plain", s2])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 2 item(s)" in result.message
        (refused,) = _restore_refusals(registry)
        assert refused["item_id"] == s2
        assert refused["code"] == "retention_restore_successor_text_live"
        assert (
            "live document(s) doc-d-plain, doc-h-plain already hold"
            in refused["message"]
        )

    def test_mixed_texts_in_one_batch_are_walked_apart(
        self, registry: StoreRegistry
    ) -> None:
        """(c) Two texts interleaved: each item is told only of its own text."""
        _archived_copies(registry, X_TEXT, "doc-x1", "doc-x2")
        _archived_copies(registry, Y_TEXT, "doc-y1", "doc-y2")
        result = _restore_many(registry, ["doc-x1", "doc-y1", "doc-x2", "doc-y2"])
        assert result.status is CommandStatus.SUCCESS, result.message
        assert _warning_for(result, "doc-x1") == []
        assert _warning_for(result, "doc-y1") == []
        (x2,) = _warning_for(result, "doc-x2")
        assert "live document(s) doc-x1 already hold" in x2
        (y2,) = _warning_for(result, "doc-y2")
        assert "live document(s) doc-y1 already hold" in y2

    def test_a_second_command_does_not_reuse_the_first_ones_answers(
        self, registry: StoreRegistry
    ) -> None:
        """Answers live for one command: a holder made live between two
        restores is seen by the second."""
        _archived_copies(registry, X_TEXT, "doc-copy-a", "doc-copy-b", "doc-copy-c")
        first = _restore_many(registry, ["doc-copy-a"])
        assert _warning_for(first, "doc-copy-a") == []
        docs = registry.knowledge.document_store
        docs.put("doc-copy-c", X_TEXT, {})
        second = _restore_many(registry, ["doc-copy-b"])
        (warning,) = _warning_for(second, "doc-copy-b")
        assert "live document(s) doc-copy-a, doc-copy-c already hold" in warning

    def test_a_failed_re_read_after_a_write_drops_the_cache_not_the_batch(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The cache's re-read after a restore's write is advisory: a store
        error there drops the cache, logs its type only, and the batch goes on
        as if the walk had asked the store every time."""
        sids = ["doc-q0", "doc-q1", "doc-q2"]
        _archived_copies(registry, X_TEXT, *sids)
        _fault_the_re_read_of(monkeypatch, registry, "doc-q1")
        reset_structlog_global_state()
        with structlog.testing.capture_logs() as logs:
            result = _restore_many(registry, sids)
        assert result.status is CommandStatus.SUCCESS, result.message
        assert "restored 3 item(s)" in result.message
        (third,) = _warning_for(result, "doc-q2")
        assert "live document(s) doc-q0, doc-q1 already hold" in third
        failed = [
            e for e in logs if e["event"] == "restore_holder_cache_refresh_failed"
        ]
        assert failed == [
            {
                "event": "restore_holder_cache_refresh_failed",
                "log_level": "warning",
                "error_type": "RuntimeError",
            }
        ]
        assert "connection reset" not in json.dumps(logs, default=str)

    def test_a_restore_that_changes_a_rows_text_drops_every_texts_answers(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A plugin store whose write rewrites the text moves the row into
        another text's walk; that walk is asked again, not replayed."""
        _archived_copies(registry, X_TEXT, "doc-q0", "doc-q1")
        _archived_copies(registry, Y_TEXT, "doc-y0", "doc-y1")
        _rewrite_text_on_put(monkeypatch, registry, "doc-q1", Y_TEXT)
        result = _restore_many(registry, ["doc-y0", "doc-q0", "doc-q1", "doc-y1"])
        assert result.status is CommandStatus.SUCCESS, result.message
        (last,) = _warning_for(result, "doc-y1")
        assert "doc-q1" in last
        assert "doc-y0" in last

    def test_a_rewrite_into_a_cached_text_is_seen_though_no_walk_returned_the_row(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The changed-hash check compares with the row as read before the
        write, so it fires for a row no earlier walk returned, too."""
        _archived_copies(registry, X_TEXT, "doc-q1")
        _archived_copies(registry, Y_TEXT, "doc-y0", "doc-y1")
        _rewrite_text_on_put(monkeypatch, registry, "doc-q1", Y_TEXT)
        result = _restore_many(registry, ["doc-y0", "doc-q1", "doc-y1"])
        assert result.status is CommandStatus.SUCCESS, result.message
        (last,) = _warning_for(result, "doc-y1")
        assert "doc-q1" in last
        assert "doc-y0" in last

    def test_the_holder_count_in_a_walk_log_counts_readable_holders_only(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``holders_seen`` on the old-signature path counts holders the
        caller may read, so a hidden holder walked first is not counted."""
        docs = registry.knowledge.document_store
        docs.put("doc-hid-000", X_TEXT, _restricted_meta())
        docs.put("doc-open-a", X_TEXT, {})
        _archived_copies(registry, X_TEXT, "doc-q0")
        _old_signature_get_by_hash(monkeypatch, registry)
        reset_structlog_global_state()
        with structlog.testing.capture_logs() as logs:
            result = _restore_many(registry, ["doc-q0"], "confidential")
        assert result.status is CommandStatus.SUCCESS, result.message
        unsupported = [
            e for e in logs if e["event"] == "restore_successor_text_walk_unsupported"
        ]
        assert unsupported
        assert {e["holders_seen"] for e in unsupported} == {0}

    @pytest.mark.parametrize("shape", sorted(_EQUIVALENCE_SHAPES))
    def test_the_output_matches_a_walk_that_asks_the_store_every_time(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, shape: str
    ) -> None:
        """Byte for byte, result, events and logs, against the pre-#1401 walk
        (a ``_HashHolders`` that replays nothing)."""
        out = []
        for arm in ("shared", "fresh"):
            reg = _fresh_registry(tmp_path, f"{shape}-{arm}", monkeypatch)
            with monkeypatch.context() as patch:
                clearance, sids, subs = _EQUIVALENCE_SHAPES[shape](reg, patch)
                if arm == "fresh":
                    patch.setattr(retention_mod, "_HashHolders", _AskEveryTime)
                blob = _normalized_restore(reg, clearance, sids, subs)
                dropped = sum(
                    e["event"] == "restore_holder_cache_refresh_failed"
                    for e in json.loads(blob)["logs"]
                )
                # The exclusion below hides exactly the fault shape's line.
                assert dropped == (shape == "read_fault" and arm == "shared")
                out.append(_without_cache_logs(blob))
        assert out[0] == out[1]
        assert "restored" in out[0]
        if shape == "restamp":
            assert "re-stamped" in out[0]
