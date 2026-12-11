"""``retention.archive``: archive one named document, and withdraw it as successor.

The verb behind ``trellis curate archive`` (#1358). Before it, nothing governed
archived a single document, so a correction successor left live by an
interrupted apply could only be withdrawn by a direct store write.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from trellis.errors import ValidationError
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import (
    HANDLER_OUTCOME_KEY,
    OUTCOME_LEFT_ALONE,
    Command,
    CommandStatus,
    Operation,
)
from trellis.mutate.handlers import RetentionArchiveHandler, create_curate_handlers
from trellis.mutate.handlers import retention_handlers as retention_handlers_module
from trellis.mutate.policy_source import POLICY_FILENAME
from trellis.mutate.retention import ARCHIVED_STATE
from trellis.retrieve.lifecycle import declared_successor, is_archived
from trellis.schemas.classification import (
    DATA_CLASSIFICATION_KEY,
    LIFECYCLE_KEY,
    Lifecycle,
)
from trellis.schemas.enums import Enforcement, PolicyType
from trellis.schemas.policy import Policy, PolicyRule, PolicyScope
from trellis.stores.base.event_log import EventType
from trellis.stores.null.event_log import NullEventLog
from trellis.stores.registry import StoreRegistry

SUCCESSOR = "doc-successor"
TARGET = "doc-target"


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


def _put(registry: StoreRegistry, doc_id: str, **metadata: Any) -> None:
    registry.knowledge.document_store.put(
        doc_id, f"content of {doc_id}", {"title": doc_id, **metadata}
    )


def _stamped(registry: StoreRegistry, doc_id: str, successor: str) -> None:
    stamp = Lifecycle(state="superseded", superseded_by=successor)
    _put(registry, doc_id, **{LIFECYCLE_KEY: stamp.model_dump(mode="json")})


def _archive(
    registry: StoreRegistry,
    doc_id: str = SUCCESSOR,
    *,
    reason: str = "withdrawn correction",
    clearance: str = "restricted",
) -> Any:
    return build_curate_executor(registry, clearance=clearance).execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.RETENTION_ARCHIVE,
            args={"doc_id": doc_id, "reason": reason},
            target_id=doc_id,
            target_type="document",
            requested_by="test:archive",
        )
    )


def _events(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.RETENTION_ARCHIVED, limit=10
    )


def _metadata(registry: StoreRegistry, doc_id: str) -> dict[str, Any]:
    doc = registry.knowledge.document_store.get(doc_id)
    assert doc is not None
    return dict(doc["metadata"])


class TestArchival:
    def test_registered_in_curate_handlers(self, registry: StoreRegistry) -> None:
        handlers = create_curate_handlers(registry)
        assert isinstance(
            handlers[Operation.RETENTION_ARCHIVE], RetentionArchiveHandler
        )

    def test_archives_the_named_document_only(self, registry: StoreRegistry) -> None:
        _put(registry, SUCCESSOR)
        _put(registry, "doc-bystander")

        result = _archive(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        record = _metadata(registry, SUCCESSOR)[LIFECYCLE_KEY]
        assert record["state"] == ARCHIVED_STATE
        assert record["deprecation_reason"] == "withdrawn correction"
        assert not is_archived(_metadata(registry, "doc-bystander"))
        doc = registry.knowledge.document_store.get(SUCCESSOR)
        assert doc is not None
        assert doc["content"] == f"content of {SUCCESSOR}"

    def test_writes_the_stamp_prune_writes(self, registry: StoreRegistry) -> None:
        """One write path: the archive record is prune's, field for field."""
        _put(registry, SUCCESSOR)
        _put(registry, "doc-noise", content_tags={"signal_quality": "noise"})

        _archive(registry, reason="same reason")
        build_curate_executor(registry, clearance="restricted").execute(
            Command(
                operation=Operation.RETENTION_PRUNE,
                args={
                    "criteria": {"noise_documents": True},
                    "reason": "same reason",
                    "dry_run": False,
                },
                target_type="retention",
                requested_by="test:prune",
            )
        )

        archived = _metadata(registry, SUCCESSOR)[LIFECYCLE_KEY]
        pruned = _metadata(registry, "doc-noise")[LIFECYCLE_KEY]
        archived.pop("valid_until")
        pruned.pop("valid_until")
        assert archived == pruned

    def test_mirrors_the_archive_onto_the_vector_row(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        registry.knowledge.vector_store.upsert(
            SUCCESSOR, [0.1, 0.2, 0.3], {"excerpt": "x", "content_tags": {}}
        )

        _archive(registry)

        row = registry.knowledge.vector_store.get(SUCCESSOR)
        assert row is not None
        assert row["metadata"][LIFECYCLE_KEY]["state"] == ARCHIVED_STATE


class TestAuditTrail:
    def test_emits_retention_archived(self, registry: StoreRegistry) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)

        old_stamp = _metadata(registry, TARGET)[LIFECYCLE_KEY]

        result = _archive(registry)

        assert result.warnings == []
        (event,) = _events(registry)
        assert event.entity_id == result.command_id
        assert event.entity_type == "retention_archive"
        assert event.payload == {
            "doc_id": SUCCESSOR,
            "reason": "withdrawn correction",
            "command_id": result.command_id,
            "requested_by": "test:archive",
            "outcome": "archived",
            "unsuperseded_target_ids": [TARGET],
            "cleared_stamps": [{"target_id": TARGET, "lifecycle": old_stamp}],
            "documents_scanned": 2,
            "scan_truncated": False,
        }

    def test_a_failed_archive_write_still_emits_not_written(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The event is emitted before the re-raise and claims no archival."""
        _put(registry, SUCCESSOR)

        def boom(*_args: Any, **_kwargs: Any) -> None:
            msg = "disk full: content of doc-successor"
            raise RuntimeError(msg)

        monkeypatch.setattr(retention_handlers_module, "write_document_lifecycle", boom)

        result = _archive(registry)

        assert result.status is CommandStatus.FAILED
        assert not is_archived(_metadata(registry, SUCCESSOR))
        (event,) = _events(registry)
        assert event.payload["outcome"] == "not_written"
        assert event.payload["error"] == "RuntimeError"
        assert "disk full" not in json.dumps(event.payload)

    def test_a_failure_after_the_archive_write_reports_archived(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        real = retention_handlers_module.write_document_lifecycle

        def clearing_fails(
            reg: StoreRegistry, doc_id: str, doc: Any, lifecycle: Any
        ) -> None:
            if lifecycle is None:
                msg = "clear failed"
                raise OSError(msg)
            real(reg, doc_id, doc, lifecycle)

        monkeypatch.setattr(
            retention_handlers_module, "write_document_lifecycle", clearing_fails
        )

        result = _archive(registry)

        assert result.status is CommandStatus.FAILED
        assert is_archived(_metadata(registry, SUCCESSOR))
        (event,) = _events(registry)
        assert event.payload["outcome"] == "archived"
        assert event.payload["error"] == "OSError"
        assert event.payload["unsuperseded_target_ids"] == []
        assert event.payload["cleared_stamps"] == []

    def test_refuses_a_null_event_log(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        monkeypatch.setattr(
            type(registry.operational),
            "event_log",
            property(lambda _self: NullEventLog()),
        )

        with pytest.raises(ValidationError) as exc:
            RetentionArchiveHandler(registry).handle(
                Command(
                    operation=Operation.RETENTION_ARCHIVE,
                    args={"doc_id": SUCCESSOR, "reason": "r"},
                )
            )

        assert exc.value.code == "retention_requires_event_log"
        assert not is_archived(_metadata(registry, SUCCESSOR))

    def test_a_deny_policy_refuses_and_writes_nothing(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        policy = Policy(
            policy_id="pol-deny-archive",
            policy_type=PolicyType.MUTATION,
            scope=PolicyScope(level="global"),
            rules=[
                PolicyRule(
                    operation=Operation.RETENTION_ARCHIVE.value,
                    condition="not permitted",
                    action="deny",
                )
            ],
            enforcement=Enforcement.ENFORCE,
        )
        (tmp_path / "stores" / POLICY_FILENAME).write_text(
            json.dumps({"policies": [policy.model_dump(mode="json")]}),
            encoding="utf-8",
        )
        before = {d: _metadata(registry, d) for d in (SUCCESSOR, TARGET)}

        result = _archive(registry)

        assert result.status is CommandStatus.REJECTED
        assert result.metadata.get("rejection_reason") == "policy_violation"
        assert {d: _metadata(registry, d) for d in (SUCCESSOR, TARGET)} == before
        assert _events(registry) == []


class TestRefusals:
    def test_a_missing_document_is_refused(self, registry: StoreRegistry) -> None:
        result = _archive(registry, "doc-absent")

        assert result.status is CommandStatus.REJECTED
        assert "no document doc-absent" in result.message
        assert _events(registry) == []

    def test_a_document_above_clearance_reads_as_missing(
        self, registry: StoreRegistry
    ) -> None:
        _put(
            registry,
            SUCCESSOR,
            **{DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"}},
        )

        result = _archive(registry, clearance="internal")

        assert result.status is CommandStatus.REJECTED
        assert f"no document {SUCCESSOR}" in result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))

    @pytest.mark.parametrize("reason", ["", "   "])
    def test_a_reason_is_required(self, registry: StoreRegistry, reason: str) -> None:
        _put(registry, SUCCESSOR)

        result = _archive(registry, reason=reason)

        assert result.status is CommandStatus.REJECTED
        assert not is_archived(_metadata(registry, SUCCESSOR))

    def test_a_promoted_precedent_row_is_refused(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        monkeypatch.setattr(
            retention_handlers_module,
            "is_promoted_precedent_document",
            lambda doc_id: doc_id == SUCCESSOR,
        )

        result = _archive(registry)

        assert result.status is CommandStatus.REJECTED
        assert "precedent.demote" in result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))


class TestIdempotence:
    def test_an_archived_document_is_left_alone(self, registry: StoreRegistry) -> None:
        _put(registry, SUCCESSOR)
        _archive(registry)
        first = registry.knowledge.document_store.get(SUCCESSOR)

        result = _archive(registry, reason="again")

        assert result.status is CommandStatus.SUCCESS
        assert result.metadata.get("outcome") == OUTCOME_LEFT_ALONE
        assert "already archived; nothing changed" in result.message
        assert registry.knowledge.document_store.get(SUCCESSOR) == first
        (second,) = [e for e in _events(registry) if e.payload["reason"] == "again"]
        assert second.payload["outcome"] == "already_archived"
        assert second.payload["unsuperseded_target_ids"] == []

    def test_a_rerun_still_clears_a_stamp_left_behind(
        self, registry: StoreRegistry
    ) -> None:
        """An earlier direct archival left the stamp; the re-run repairs it."""
        archived = Lifecycle(state="archived").model_dump(mode="json")
        _put(registry, SUCCESSOR, **{LIFECYCLE_KEY: archived})
        _stamped(registry, TARGET, SUCCESSOR)

        result = _archive(registry)

        assert result.status is CommandStatus.SUCCESS
        assert HANDLER_OUTCOME_KEY not in result.metadata
        assert result.metadata.get("outcome") != OUTCOME_LEFT_ALONE
        assert declared_successor(_metadata(registry, TARGET)) is None
        (event,) = _events(registry)
        assert event.payload["outcome"] == "already_archived"
        assert event.payload["unsuperseded_target_ids"] == [TARGET]


class TestUnsupersede:
    def test_clears_only_a_stamp_naming_this_exact_id(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _put(registry, "doc-other-successor")
        _stamped(registry, TARGET, SUCCESSOR)
        _stamped(registry, "doc-unrelated", "doc-other-successor")
        _stamped(registry, "doc-prefix", SUCCESSOR + "-2")

        result = _archive(registry)

        target = _metadata(registry, TARGET)
        assert LIFECYCLE_KEY not in target
        assert declared_successor(_metadata(registry, "doc-unrelated")) == (
            "doc-other-successor"
        )
        assert declared_successor(_metadata(registry, "doc-prefix")) == (
            SUCCESSOR + "-2"
        )
        assert f"cleared the superseded stamp naming it on {TARGET}" in (result.message)

    def test_the_cleared_stamp_leaves_the_vector_row_too(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        registry.knowledge.vector_store.upsert(
            TARGET,
            [0.1, 0.2, 0.3],
            {"excerpt": "x", LIFECYCLE_KEY: stamp.model_dump(mode="json")},
        )

        _archive(registry)

        row = registry.knowledge.vector_store.get(TARGET)
        assert row is not None
        assert declared_successor(row["metadata"]) is None

    def test_a_stamped_row_above_clearance_is_skipped(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        _put(
            registry,
            TARGET,
            **{
                LIFECYCLE_KEY: stamp.model_dump(mode="json"),
                DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"},
            },
        )

        result = _archive(registry, clearance="internal")

        assert result.status is CommandStatus.SUCCESS
        assert declared_successor(_metadata(registry, TARGET)) == SUCCESSOR
        assert TARGET not in result.message
        unchecked = "stamps on documents above your clearance were not checked"
        assert result.warnings == [f"retention.archive: {unchecked}"]
        assert _events(registry)[0].payload["unsuperseded_target_ids"] == []

    def test_a_truncated_scan_says_so(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        for i in range(3):
            _put(registry, f"doc-{i}")
        monkeypatch.setattr(retention_handlers_module, "MAX_DOCUMENTS_SCANNED", 2)
        monkeypatch.setattr(retention_handlers_module, "_STAMP_SCAN_PAGE", 1)

        result = _archive(registry)

        assert result.status is CommandStatus.SUCCESS
        assert any("stamp scan stopped at 2" in w for w in result.warnings)
        payload = _events(registry)[0].payload
        assert payload["scan_truncated"] is True
        assert payload["documents_scanned"] == 2

    def test_a_stamped_row_past_the_first_page_is_cleared(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Listed newest first, so the oldest row (the target) is on the last page.
        _stamped(registry, TARGET, SUCCESSOR)
        _put(registry, SUCCESSOR)
        for i in range(3):
            _put(registry, f"doc-{i}")
        monkeypatch.setattr(retention_handlers_module, "MAX_DOCUMENTS_SCANNED", 50)
        monkeypatch.setattr(retention_handlers_module, "_STAMP_SCAN_PAGE", 2)
        first_page = registry.knowledge.document_store.list_documents(
            limit=2, offset=0, include_chunks=False
        )
        assert TARGET not in {row["doc_id"] for row in first_page}

        result = _archive(registry)

        assert result.status is CommandStatus.SUCCESS
        assert declared_successor(_metadata(registry, TARGET)) is None
        payload = _events(registry)[0].payload
        assert payload["unsuperseded_target_ids"] == [TARGET]
        assert payload["documents_scanned"] == 5

    def test_clearing_a_stamp_keeps_the_target_updated_at(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        before = registry.knowledge.document_store.get(TARGET)
        assert before is not None

        _archive(registry)

        after = registry.knowledge.document_store.get(TARGET)
        assert after is not None
        assert LIFECYCLE_KEY not in after["metadata"]
        assert after["updated_at"] == before["updated_at"]


class TestRestoreDoesNotRestamp:
    def test_restore_leaves_the_target_unstamped_and_the_event_keeps_it(
        self, registry: StoreRegistry
    ) -> None:
        """Restore un-archives the successor; the cleared stamp stays cleared.

        The removed record survives only in ``cleared_stamps``.
        """
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        old_stamp = _metadata(registry, TARGET)[LIFECYCLE_KEY]

        _archive(registry)
        restored = build_curate_executor(registry, clearance="restricted").execute(
            Command(
                operation=Operation.RETENTION_RESTORE,
                args={"item_ids": [SUCCESSOR], "reason": "undo"},
            )
        )

        assert restored.status is CommandStatus.SUCCESS, restored.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (event,) = _events(registry)
        assert event.payload["cleared_stamps"] == [
            {"target_id": TARGET, "lifecycle": old_stamp}
        ]
        assert Lifecycle.model_validate(old_stamp).superseded_by == SUCCESSOR
