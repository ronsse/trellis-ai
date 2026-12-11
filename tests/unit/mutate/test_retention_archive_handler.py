"""``retention.archive``: archive one named document, and withdraw it as successor.

The verb behind ``trellis curate archive`` (#1358). Before it, nothing governed
archived a single document, so a correction successor left live by an
interrupted apply could only be withdrawn by a direct store write.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from trellis.core.document_write import (
    REDACTION_TOMBSTONE_REASON,
    is_redaction_tombstone,
)
from trellis.errors import ValidationError
from trellis.ingest_corpus.models import chunk_doc_id
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import (
    HANDLER_OUTCOME_KEY,
    OUTCOME_LEFT_ALONE,
    Command,
    CommandStatus,
    Operation,
)
from trellis.mutate.evidence_ingest import build_evidence_ingest_command
from trellis.mutate.handlers import RetentionArchiveHandler, create_curate_handlers
from trellis.mutate.handlers import retention_handlers as retention_handlers_module
from trellis.mutate.overwrite_record import content_digest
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
            "cleared_stamps": [
                {
                    "target_id": TARGET,
                    "lifecycle": old_stamp,
                    "content_sha256": hashlib.sha256(
                        f"content of {TARGET}".encode()
                    ).hexdigest(),
                }
            ],
            "documents_scanned": 2,
            "scan_truncated": False,
        }

    def test_the_event_doc_names_every_payload_key(
        self, registry: StoreRegistry
    ) -> None:
        """The ``RETENTION_ARCHIVED`` doc comment is the payload's only
        schema, so every key a real event carries is named in it (#1372)."""
        source = Path(inspect.getfile(EventType)).read_text(encoding="utf-8")
        block = source.split("RETENTION_RESTORED = ")[1].split("RETENTION_ARCHIVED = ")[
            0
        ]
        doc = " ".join(
            line.strip().removeprefix("#:").strip()
            for line in block.splitlines()
            if line.strip().startswith("#:")
        )
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        (event,) = _events(registry)
        (entry,) = event.payload["cleared_stamps"]

        keys = [*event.payload, *entry, "cleared_at", "error"]
        assert [key for key in keys if f"``{key}``" not in doc and key not in doc] == []
        assert "Digests only, never text" in doc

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


class TestScanFailures:
    """What the audit event says when the stamp scan or a clear fails part-way."""

    def test_a_scan_failure_after_the_write_still_emits_the_rows_read(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The scan runs inside the ``try``, and its count survives the raise."""
        _put(registry, SUCCESSOR)
        _put(registry, "doc-bystander")
        store = registry.knowledge.document_store
        real = store.list_documents
        calls = {"n": 0}

        def second_page_fails(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
            calls["n"] += 1
            if calls["n"] > 1:
                msg = "page read failed"
                raise OSError(msg)
            return real(*args, **kwargs)

        monkeypatch.setattr(store, "list_documents", second_page_fails)
        monkeypatch.setattr(retention_handlers_module, "_STAMP_SCAN_PAGE", 1)

        result = _archive(registry)

        assert result.status is CommandStatus.FAILED
        assert is_archived(_metadata(registry, SUCCESSOR))
        (event,) = _events(registry)
        assert event.payload["outcome"] == "archived"
        assert event.payload["error"] == "OSError"
        assert event.payload["documents_scanned"] == 1

    def test_the_second_of_two_clears_failing_names_only_the_first(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, "doc-target-1", SUCCESSOR)
        _stamped(registry, "doc-target-2", SUCCESSOR)
        real = retention_handlers_module.write_document_lifecycle
        clears = {"n": 0}

        def second_clear_fails(
            reg: StoreRegistry, doc_id: str, doc: Any, lifecycle: Any
        ) -> None:
            if lifecycle is None:
                clears["n"] += 1
                if clears["n"] == 2:
                    msg = "clear failed"
                    raise OSError(msg)
            real(reg, doc_id, doc, lifecycle)

        monkeypatch.setattr(
            retention_handlers_module, "write_document_lifecycle", second_clear_fails
        )

        result = _archive(registry)

        assert result.status is CommandStatus.FAILED
        unstamped = [
            doc_id
            for doc_id in ("doc-target-1", "doc-target-2")
            if declared_successor(_metadata(registry, doc_id)) is None
        ]
        assert len(unstamped) == 1
        payload = _events(registry)[0].payload
        assert payload["unsuperseded_target_ids"] == unstamped
        assert [row["target_id"] for row in payload["cleared_stamps"]] == unstamped
        assert payload["error"] == "OSError"

    @pytest.mark.parametrize("clearance", ["internal", "confidential"])
    def test_every_clearance_below_restricted_gets_the_unchecked_warning(
        self, registry: StoreRegistry, clearance: str
    ) -> None:
        _put(registry, SUCCESSOR)

        result = _archive(registry, clearance=clearance)

        assert result.status is CommandStatus.SUCCESS, result.message
        unchecked = "stamps on documents above your clearance were not checked"
        assert result.warnings == [f"retention.archive: {unchecked}"]

    def test_restricted_gets_no_unchecked_warning(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)

        assert _archive(registry, clearance="restricted").warnings == []

    def test_a_chunk_row_is_not_scanned(self, registry: StoreRegistry) -> None:
        """No supersession writer stamps a chunk row, so the scan skips them."""
        chunk_id = "doc-parent#chunk-0"
        _put(registry, SUCCESSOR)
        _put(registry, "doc-parent")
        _stamped(registry, chunk_id, SUCCESSOR)

        result = _archive(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert declared_successor(_metadata(registry, chunk_id)) == SUCCESSOR
        payload = _events(registry)[0].payload
        assert payload["unsuperseded_target_ids"] == []
        assert payload["documents_scanned"] == 2


def _restore(
    registry: StoreRegistry, *item_ids: str, clearance: str = "restricted"
) -> Any:
    return build_curate_executor(registry, clearance=clearance).execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.RETENTION_RESTORE,
            args={"item_ids": list(item_ids or (SUCCESSOR,)), "reason": "undo"},
            requested_by="test:restore",
        )
    )


def _restored_payload(registry: StoreRegistry) -> dict[str, Any]:
    (event,) = registry.operational.event_log.get_events(
        event_type=EventType.RETENTION_RESTORED, order="desc", limit=1
    )
    return dict(event.payload)


def _seed_archive_event(registry: StoreRegistry, doc_id: str, **payload: Any) -> None:
    """A ``RETENTION_ARCHIVED`` row as an older or hand-built archive left it."""
    registry.operational.event_log.emit(
        EventType.RETENTION_ARCHIVED,
        source="test",
        entity_id="cmd-seeded",
        entity_type="retention_archive",
        payload={"doc_id": doc_id, **payload},
    )


def _ingest(
    registry: StoreRegistry,
    doc_id: str,
    content: str,
    *,
    preserve_updated_at: bool = False,
) -> None:
    """Rewrite ``doc_id`` through governed ``evidence.ingest``, lifecycle-free."""
    result = build_curate_executor(
        registry, evidence_embed="none", clearance="restricted"
    ).execute(
        build_evidence_ingest_command(
            doc_id=doc_id,
            content=content,
            metadata={"title": doc_id},
            requested_by="test:rewrite",
            preserve_updated_at=preserve_updated_at,
            embed_mode="none",
        )
    )
    assert result.status is CommandStatus.SUCCESS, result.message


def _archive_by_hand(registry: StoreRegistry, doc_id: str = SUCCESSOR) -> None:
    """Archive ``doc_id`` with no audit event, as a direct write once did."""
    doc = registry.knowledge.document_store.get(doc_id)
    assert doc is not None
    retention_handlers_module.write_document_lifecycle(
        registry, doc_id, doc, retention_handlers_module.archived_lifecycle("x")
    )


class TestRestoreRestamps:
    """``retention.restore`` puts back the stamps the archive cleared (#1372)."""

    def test_restore_restamps_the_target_with_the_cleared_record(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        old_stamp = _metadata(registry, TARGET)[LIFECYCLE_KEY]
        registry.knowledge.vector_store.upsert(
            TARGET, [0.1, 0.2, 0.3], {"excerpt": "x", "content_tags": {}}
        )
        before = registry.knowledge.document_store.get(TARGET)
        assert before is not None

        _archive(registry)
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert _metadata(registry, TARGET)[LIFECYCLE_KEY] == old_stamp
        after = registry.knowledge.document_store.get(TARGET)
        assert after is not None
        assert after["content"] == before["content"]
        assert after["updated_at"] == before["updated_at"]
        row = registry.knowledge.vector_store.get(TARGET)
        assert row is not None
        assert declared_successor(row["metadata"]) == SUCCESSOR
        assert f"re-stamped {TARGET} superseded again" in result.message
        assert result.warnings == []
        payload = _restored_payload(registry)
        assert payload["restamped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR}
        ]
        assert payload["restamp_skipped"] == []
        assert payload["restamp_notes"] == []

    def test_the_restamp_goes_through_the_governed_pipeline(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)

        _restore(registry)

        ingests = registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED, limit=50
        )
        assert any(
            event.payload.get("operation") == Operation.EVIDENCE_INGEST.value
            and event.entity_id == TARGET
            for event in ingests
        ), [e.payload for e in ingests]

    def test_stamps_cleared_by_a_rerun_are_restamped_too(
        self, registry: StoreRegistry
    ) -> None:
        """Every archive event since the archival counts, not only the latest."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        _stamped(registry, "doc-target-late", SUCCESSOR)
        _archive(registry)

        _restore(registry)

        assert declared_successor(_metadata(registry, TARGET)) == SUCCESSOR
        assert declared_successor(_metadata(registry, "doc-target-late")) == SUCCESSOR
        restamped = {r["target_id"] for r in _restored_payload(registry)["restamped"]}
        assert restamped == {TARGET, "doc-target-late"}

    def test_an_earlier_archival_is_not_replayed(self, registry: StoreRegistry) -> None:
        """A stamp cleared by an archival already restored stays where it is."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        _restore(registry)
        assert declared_successor(_metadata(registry, TARGET)) == SUCCESSOR
        _put(registry, TARGET)  # someone un-supersedes it by hand
        _archive(registry)  # nothing left to clear this time

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamped"] == []
        assert payload["restamp_skipped"] == []

    @pytest.mark.parametrize(
        ("change", "reason"),
        [
            ("delete", "target_missing"),
            ("archive", "target_archived"),
            ("stamp_other", "stamped_by_other"),
            ("stamp_same", "already_stamped"),
            ("current", "lifecycle_changed"),
            ("rewrite", "target_rewritten"),
        ],
    )
    def test_a_target_that_moved_is_skipped_with_its_reason(
        self, registry: StoreRegistry, change: str, reason: str
    ) -> None:
        _put(registry, SUCCESSOR)
        _put(registry, "doc-other")
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        if change == "delete":
            registry.knowledge.document_store.delete(TARGET)
        elif change == "archive":
            _archive(registry, TARGET)
        elif change == "stamp_other":
            _stamped(registry, TARGET, "doc-other")
        elif change == "stamp_same":
            _stamped(registry, TARGET, SUCCESSOR)
        elif change == "rewrite":
            _ingest(registry, TARGET, "a new body nobody judged")
        else:
            current = Lifecycle(state="current").model_dump(mode="json")
            _put(registry, TARGET, **{LIFECYCLE_KEY: current})
        before = registry.knowledge.document_store.get(TARGET)

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert registry.knowledge.document_store.get(TARGET) == before
        payload = _restored_payload(registry)
        assert payload["restamped"] == []
        assert payload["restamp_skipped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR, "reason": reason}
        ]
        if reason == "already_stamped":
            # Withheld as the restore intended: payload only, no warning.
            assert result.warnings == []
            assert "not re-stamped" not in result.message
            return
        assert result.warnings == [
            (
                f"retention.restore: did not re-stamp {TARGET} superseded by "
                f"{SUCCESSOR} ({reason})"
            )
        ]
        assert f"1 cleared stamp(s) not re-stamped ({reason})" in result.message

    @pytest.mark.parametrize(
        ("order", "reason"),
        [
            ((TARGET, SUCCESSOR), "lifecycle_changed"),
            ((SUCCESSOR, TARGET), "target_archived"),
        ],
    )
    def test_a_target_restored_in_the_same_batch_serves(
        self, registry: StoreRegistry, order: tuple[str, str], reason: str
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        _archive(registry, TARGET)

        result = _restore(registry, *order)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert _metadata(registry, TARGET)[LIFECYCLE_KEY]["state"] == "current"
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == reason

    def test_a_target_rewritten_quietly_is_caught_by_its_digest(
        self, registry: StoreRegistry
    ) -> None:
        """A write that keeps ``updated_at`` cannot hide new content."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        before = registry.knowledge.document_store.get(TARGET)
        assert before is not None
        _ingest(registry, TARGET, "a quiet new body", preserve_updated_at=True)
        after = registry.knowledge.document_store.get(TARGET)
        assert after is not None
        assert after["updated_at"] == before["updated_at"]

        _restore(registry)

        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "target_rewritten"

    def test_a_whitespace_only_rewrite_is_still_a_rewrite(
        self, registry: StoreRegistry
    ) -> None:
        """The digest compares the target's body byte for byte: a body that
        differs only in whitespace is new content nobody judged."""
        _put(registry, SUCCESSOR)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        registry.knowledge.document_store.put(
            TARGET, "a", {"title": TARGET, LIFECYCLE_KEY: stamp.model_dump(mode="json")}
        )
        _archive(registry)
        (cleared,) = _events(registry)[0].payload["cleared_stamps"]
        assert cleared["content_sha256"] == content_digest("a")
        before = registry.knowledge.document_store.get(TARGET)
        assert before is not None
        _ingest(registry, TARGET, "a\n", preserve_updated_at=True)
        after = registry.knowledge.document_store.get(TARGET)
        assert after is not None
        assert after["content"] == "a\n"
        assert after["updated_at"] == before["updated_at"]

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamped"] == []
        assert payload["restamp_skipped"] == [
            {
                "target_id": TARGET,
                "successor_id": SUCCESSOR,
                "reason": "target_rewritten",
            }
        ]

    def test_a_same_content_reput_is_restamped(self, registry: StoreRegistry) -> None:
        """A re-put of the same body moves ``updated_at`` but changes nothing
        the supersession judged: the digest decides alone (#1372)."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        before = registry.knowledge.document_store.get(TARGET)
        assert before is not None
        _ingest(registry, TARGET, before["content"])
        after = registry.knowledge.document_store.get(TARGET)
        assert after is not None
        assert after["updated_at"] > before["updated_at"]

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert declared_successor(_metadata(registry, TARGET)) == SUCCESSOR
        payload = _restored_payload(registry)
        assert payload["restamped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR}
        ]
        assert payload["restamp_skipped"] == []

    @staticmethod
    def _later_clock(registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch) -> None:
        store = registry.knowledge.document_store
        real_get = store.get

        def later_get(doc_id: str) -> Any:
            row = real_get(doc_id)
            if doc_id == TARGET and row is not None:
                return {**row, "updated_at": "2999-01-01T00:00:00+00:00"}
            return row

        monkeypatch.setattr(store, "get", later_get)

    def test_a_later_clock_with_the_recorded_digest_is_restamped(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        self._later_clock(registry, monkeypatch)

        _restore(registry)

        assert _restored_payload(registry)["restamped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR}
        ]

    def test_without_a_digest_a_later_clock_is_rewritten(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An archive event from before the digest falls back to the clock."""
        _put(registry, SUCCESSOR)
        _put(registry, TARGET)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        _archive_by_hand(registry)
        _seed_archive_event(
            registry,
            SUCCESSOR,
            cleared_stamps=[
                {"target_id": TARGET, "lifecycle": stamp.model_dump(mode="json")}
            ],
        )
        self._later_clock(registry, monkeypatch)

        _restore(registry)

        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "target_rewritten"

    def test_archive_and_overwrite_record_the_same_digest(
        self, registry: StoreRegistry
    ) -> None:
        """Both audit trails use ``content_digest``, so one body has one
        digest across ``RETENTION_ARCHIVED`` and ``DOCUMENT_OVERWRITTEN``."""
        body = "caf\u00e9 \u2014 an invented body"
        _put(registry, SUCCESSOR)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        registry.knowledge.document_store.put(
            TARGET,
            body,
            {"title": TARGET, LIFECYCLE_KEY: stamp.model_dump(mode="json")},
        )
        _archive(registry)
        (cleared,) = _events(registry)[0].payload["cleared_stamps"]

        _ingest(registry, TARGET, "a new invented body")
        (overwrite,) = registry.operational.event_log.get_events(
            event_type=EventType.DOCUMENT_OVERWRITTEN, limit=10
        )

        assert cleared["content_sha256"] == content_digest(body)
        assert overwrite.payload["old_content_sha256"] == cleared["content_sha256"]

    def test_an_event_without_a_digest_still_restamps_an_untouched_target(
        self, registry: StoreRegistry
    ) -> None:
        """An archive event from before the digest was recorded still works."""
        _put(registry, SUCCESSOR)
        _put(registry, TARGET)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        _archive_by_hand(registry)
        _seed_archive_event(
            registry,
            SUCCESSOR,
            cleared_stamps=[
                {"target_id": TARGET, "lifecycle": stamp.model_dump(mode="json")}
            ],
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert declared_successor(_metadata(registry, TARGET)) == SUCCESSOR

    def test_a_target_above_clearance_reads_as_missing(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        _put(
            registry,
            TARGET,
            **{DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"}},
        )

        result = _restore(registry, clearance="internal")

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamp_skipped"] == [
            {"successor_id": SUCCESSOR, "reason": "target_missing", "count": 1}
        ]
        assert result.warnings == [
            (
                f"retention.restore: 1 cleared stamp(s) naming {SUCCESSOR} were "
                "not re-stamped: the target is missing or above your clearance "
                "(target_missing)"
            )
        ]
        assert "1 cleared stamp(s) not re-stamped (target_missing)" in result.message
        assert TARGET not in json.dumps(payload["restamp_skipped"])
        assert all(TARGET not in w for w in result.warnings)
        assert TARGET not in result.message

    def test_a_missing_target_is_named_at_restricted_clearance(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        registry.knowledge.document_store.delete(TARGET)

        _restore(registry)

        assert _restored_payload(registry)["restamp_skipped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR, "reason": "target_missing"}
        ]

    def test_a_successor_archived_again_by_the_restore_write_is_not_live(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``_successor_live`` reads the row back and checks it is not archived."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        store = registry.knowledge.document_store
        real_get = store.get
        archived = retention_handlers_module.archived_lifecycle("again")

        def stale_get(doc_id: str) -> Any:
            row = real_get(doc_id)
            if (
                doc_id == SUCCESSOR
                and row is not None
                and not is_archived(row["metadata"])
            ):
                # The store hands back an archived row for S after the write.
                return {**row, "metadata": {**row["metadata"], LIFECYCLE_KEY: archived}}
            return row

        monkeypatch.setattr(store, "get", stale_get)

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "successor_not_live"

    def test_a_successor_not_live_after_restore_restamps_nothing(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        monkeypatch.setattr(
            retention_handlers_module.RetentionRestoreHandler,
            "_successor_live",
            lambda _self, _doc_id: False,
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "successor_not_live"

    def test_a_promoted_precedent_row_is_protected(
        self, registry: StoreRegistry
    ) -> None:
        precedent_id = "precedent://learning/doc-example"
        _put(registry, SUCCESSOR)
        _put(registry, precedent_id)
        _archive_by_hand(registry)
        stamp = Lifecycle(state="superseded", superseded_by=SUCCESSOR)
        _seed_archive_event(
            registry,
            SUCCESSOR,
            cleared_stamps=[
                {"target_id": precedent_id, "lifecycle": stamp.model_dump(mode="json")}
            ],
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, precedent_id)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "target_protected"

    def test_a_redaction_tombstone_is_not_restamped(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        tombstone = Lifecycle(state="current", deprecation_reason="redacted")
        registry.knowledge.document_store.put(
            TARGET, "", {LIFECYCLE_KEY: tombstone.model_dump(mode="json")}
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "target_redacted"

    def test_a_record_naming_another_successor_is_malformed(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _put(registry, TARGET)
        _archive_by_hand(registry)
        stamp = Lifecycle(state="superseded", superseded_by="doc-elsewhere")
        _seed_archive_event(
            registry,
            SUCCESSOR,
            cleared_stamps=[
                {"target_id": TARGET, "lifecycle": stamp.model_dump(mode="json")}
            ],
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "malformed_record"

    def _counted_case(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, reason: str
    ) -> None:
        _put(registry, SUCCESSOR)
        _put(registry, TARGET)
        _archive_by_hand(registry)
        successor = "doc-elsewhere" if reason == "malformed_record" else SUCCESSOR
        stamp = Lifecycle(state="superseded", superseded_by=successor)
        _seed_archive_event(
            registry,
            SUCCESSOR,
            cleared_stamps=[
                {"target_id": TARGET, "lifecycle": stamp.model_dump(mode="json")}
            ],
        )
        if reason == "successor_not_live":
            monkeypatch.setattr(
                retention_handlers_module.RetentionRestoreHandler,
                "_successor_live",
                lambda _self, _doc_id: False,
            )

    @pytest.mark.parametrize("clearance", ["internal", "confidential"])
    @pytest.mark.parametrize(
        ("reason", "why"),
        [
            ("successor_not_live", "the restored document did not read back as live"),
            ("malformed_record", "the archive record does not name it as successor"),
        ],
    )
    def test_below_restricted_these_skips_are_counted(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        reason: str,
        why: str,
        clearance: str,
    ) -> None:
        """Only a target the caller can read may be named (#1372). The boundary
        is ``restricted`` itself, so ``confidential`` still counts."""
        self._counted_case(registry, monkeypatch, reason)

        result = _restore(registry, clearance=clearance)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamp_skipped"] == [
            {"successor_id": SUCCESSOR, "reason": reason, "count": 1}
        ]
        assert result.warnings == [
            (
                f"retention.restore: 1 cleared stamp(s) naming {SUCCESSOR} were "
                f"not re-stamped: {why} ({reason})"
            )
        ]
        assert f"1 cleared stamp(s) not re-stamped ({reason})" in result.message
        assert TARGET not in json.dumps(payload["restamp_skipped"])
        assert all(TARGET not in w for w in result.warnings)
        assert TARGET not in result.message

    @pytest.mark.parametrize("reason", ["successor_not_live", "malformed_record"])
    def test_at_restricted_these_skips_name_the_target(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, reason: str
    ) -> None:
        self._counted_case(registry, monkeypatch, reason)

        _restore(registry)

        assert _restored_payload(registry)["restamp_skipped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR, "reason": reason}
        ]

    def test_a_refused_restamp_is_skipped_and_the_restore_stands(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import trellis.mutate as mutate_package

        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)

        class _Refusing:
            def execute(self, _command: Command) -> Any:
                return type("R", (), {"status": CommandStatus.REJECTED})()

        real = mutate_package.build_curate_executor
        outer = real(registry, clearance="restricted")
        monkeypatch.setattr(
            mutate_package, "build_curate_executor", lambda *_a, **_k: _Refusing()
        )

        result = outer.execute(
            Command(
                operation=Operation.RETENTION_RESTORE,
                args={"item_ids": [SUCCESSOR], "reason": "undo"},
            )
        )

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        (skip,) = _restored_payload(registry)["restamp_skipped"]
        assert skip["reason"] == "restamp_failed"

    def test_an_archived_record_without_a_time_restamps_nothing(
        self, registry: StoreRegistry
    ) -> None:
        """No ``valid_until`` means no bound on the events, so no re-stamp."""
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        timeless = Lifecycle(state=ARCHIVED_STATE).model_dump(mode="json")
        _put(registry, SUCCESSOR, **{LIFECYCLE_KEY: timeless})

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamp_notes"] == [
            {"doc_id": SUCCESSOR, "note": "no_archive_time"}
        ]
        assert payload["restamped"] == payload["restamp_skipped"] == []

    def test_no_archive_event_is_noted_and_restamps_nothing(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _archive_by_hand(registry)

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        payload = _restored_payload(registry)
        assert payload["restamp_notes"] == [
            {"doc_id": SUCCESSOR, "note": "no_archive_event"}
        ]
        assert payload["restamped"] == payload["restamp_skipped"] == []
        assert "1 restored document(s) had no stamps to re-stamp" in result.message
        assert result.warnings == []

    def test_an_event_without_cleared_stamps_is_noted_and_restamps_nothing(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive_by_hand(registry)
        _put(registry, TARGET)
        _seed_archive_event(
            registry, SUCCESSOR, outcome="archived", unsuperseded_target_ids=[TARGET]
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert LIFECYCLE_KEY not in _metadata(registry, TARGET)
        payload = _restored_payload(registry)
        assert payload["restamp_notes"] == [
            {"doc_id": SUCCESSOR, "note": "no_cleared_stamps_record"}
        ]
        assert payload["restamped"] == []

    def test_an_unreadable_event_log_does_not_fail_the_restore(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        monkeypatch.setattr(
            retention_handlers_module,
            "_cleared_stamp_records",
            lambda *_a: (_ for _ in ()).throw(OSError("read failed")),
        )

        result = _restore(registry)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        assert _restored_payload(registry)["restamp_notes"] == [
            {"doc_id": SUCCESSOR, "note": "restamp_check_failed"}
        ]


class TestRestoreClearance:
    """A document above the caller's clearance is skipped as a missing id is,
    so a restore cannot tell a key that it exists (#1372)."""

    @staticmethod
    def _shape(result: Any, registry: StoreRegistry, item_id: str) -> dict[str, Any]:
        payload = _restored_payload(registry)
        return {
            "status": result.status,
            "message": result.message.replace(item_id, "<id>"),
            "warnings": [w.replace(item_id, "<id>") for w in result.warnings],
            "skipped_ids": [i.replace(item_id, "<id>") for i in payload["skipped_ids"]],
            "restored_ids": payload["restored_ids"],
            "refused_ids": payload["refused_ids"],
        }

    def test_a_document_above_clearance_reads_as_missing(
        self, registry: StoreRegistry
    ) -> None:
        _put(
            registry,
            SUCCESSOR,
            **{DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"}},
        )
        _archive(registry)
        assert is_archived(_metadata(registry, SUCCESSOR))

        hidden = _restore(registry, SUCCESSOR, clearance="internal")
        hidden_shape = self._shape(hidden, registry, SUCCESSOR)
        missing = _restore(registry, "doc-nowhere", clearance="internal")
        missing_shape = self._shape(missing, registry, "doc-nowhere")

        assert hidden.status is CommandStatus.SUCCESS, hidden.message
        assert is_archived(_metadata(registry, SUCCESSOR))
        assert hidden_shape == missing_shape
        assert hidden_shape["skipped_ids"] == ["<id>"]

    def test_a_hidden_redaction_tombstone_reads_as_missing(
        self, registry: StoreRegistry
    ) -> None:
        """The clearance check runs before the tombstone refusal, so a caller
        below clearance is not told a redacted row sits behind the id."""
        archived = retention_handlers_module.archived_lifecycle(
            REDACTION_TOMBSTONE_REASON
        )
        registry.knowledge.document_store.put(
            SUCCESSOR,
            "",
            {
                LIFECYCLE_KEY: archived,
                DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"},
            },
        )
        before = registry.knowledge.document_store.get(SUCCESSOR)
        assert before is not None
        assert is_redaction_tombstone(before)

        hidden = _restore(registry, SUCCESSOR, clearance="internal")
        hidden_shape = self._shape(hidden, registry, SUCCESSOR)
        missing = _restore(registry, "doc-nowhere", clearance="internal")
        missing_shape = self._shape(missing, registry, "doc-nowhere")

        assert hidden.status is CommandStatus.SUCCESS, hidden.message
        assert hidden_shape == missing_shape
        assert hidden_shape["skipped_ids"] == ["<id>"]
        assert hidden_shape["refused_ids"] == []
        text = " ".join([hidden.message, *hidden.warnings]).lower()
        assert "redact" not in text
        assert "tombstone" not in text
        assert registry.knowledge.document_store.get(SUCCESSOR) == before

    def test_a_hidden_precedent_row_does_not_restore_its_node(
        self, registry: StoreRegistry
    ) -> None:
        """A row above clearance stops the restore: it does not fall through
        to the graph branch and un-archive the precedent's node."""
        precedent_id = "precedent://learning/doc-hidden"
        graph = registry.knowledge.graph_store
        current = Lifecycle(state="current").model_dump(mode="json")
        archived = retention_handlers_module.archived_lifecycle("x")
        graph.upsert_node(
            precedent_id, "precedent", {"name": "hidden", LIFECYCLE_KEY: current}
        )
        graph.upsert_node(
            precedent_id, "precedent", {"name": "hidden", LIFECYCLE_KEY: archived}
        )
        registry.knowledge.document_store.put(
            precedent_id,
            "a hidden precedent body",
            {
                LIFECYCLE_KEY: archived,
                DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"},
            },
        )

        hidden = _restore(registry, precedent_id, clearance="internal")
        hidden_shape = self._shape(hidden, registry, precedent_id)
        missing = _restore(registry, "doc-nowhere", clearance="internal")
        missing_shape = self._shape(missing, registry, "doc-nowhere")

        assert hidden.status is CommandStatus.SUCCESS, hidden.message
        assert hidden_shape == missing_shape
        assert hidden_shape["skipped_ids"] == ["<id>"]
        node = graph.get_node(precedent_id)
        assert node is not None
        assert node["properties"][LIFECYCLE_KEY]["state"] == ARCHIVED_STATE
        assert is_archived(_metadata(registry, precedent_id))

    def test_a_chunk_of_a_parent_above_clearance_reads_as_missing(
        self, registry: StoreRegistry
    ) -> None:
        _put(
            registry,
            "parent",
            **{DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"}},
        )
        chunk = chunk_doc_id("parent", 0)
        archived = retention_handlers_module.archived_lifecycle("x")
        registry.knowledge.document_store.put(
            chunk, "chunk body", {LIFECYCLE_KEY: archived}
        )

        result = _restore(registry, chunk, clearance="internal")

        assert result.status is CommandStatus.SUCCESS, result.message
        assert _restored_payload(registry)["skipped_ids"] == [chunk]
        assert is_archived(_metadata(registry, chunk))

    def test_a_cleared_caller_still_restores(self, registry: StoreRegistry) -> None:
        _put(
            registry,
            SUCCESSOR,
            **{DATA_CLASSIFICATION_KEY: {"sensitivity": "confidential"}},
        )
        _archive(registry)

        result = _restore(registry, clearance="confidential")

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))


class TestRestampFailedBelowRestricted:
    """A failed re-stamp is counted, not named, below ``restricted`` (#1383).

    The fault can fire before the target's visibility is known, so naming the
    target would echo an id the caller may not be able to read.
    """

    @staticmethod
    def _fail_restamp(
        registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, where: str
    ) -> None:
        if where == "target_read":
            store = registry.knowledge.document_store
            real_get = store.get

            def get(doc_id: str) -> Any:
                if doc_id == TARGET:
                    msg = "store fault"
                    raise OSError(msg)
                return real_get(doc_id)

            monkeypatch.setattr(store, "get", get)
            return
        import trellis.mutate as mutate_package

        class _Raising:
            def execute(self, _command: Command) -> Any:
                msg = "store fault"
                raise OSError(msg)

        monkeypatch.setattr(
            mutate_package, "build_curate_executor", lambda *_a, **_k: _Raising()
        )

    def _run(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        where: str,
        clearance: str,
    ) -> Any:
        _put(registry, SUCCESSOR)
        _stamped(registry, TARGET, SUCCESSOR)
        _archive(registry)
        outer = build_curate_executor(registry, clearance=clearance)  # type: ignore[arg-type]
        self._fail_restamp(registry, monkeypatch, where)
        return outer.execute(
            Command(
                operation=Operation.RETENTION_RESTORE,
                args={"item_ids": [SUCCESSOR], "reason": "undo"},
                requested_by="test:restore",
            )
        )

    @pytest.mark.parametrize("where", ["target_read", "restamp_write"])
    @pytest.mark.parametrize("clearance", ["internal", "confidential"])
    def test_below_restricted_a_failed_restamp_is_counted(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        where: str,
        clearance: str,
    ) -> None:
        result = self._run(registry, monkeypatch, where, clearance)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, SUCCESSOR))
        payload = _restored_payload(registry)
        assert payload["restamp_skipped"] == [
            {"successor_id": SUCCESSOR, "reason": "restamp_failed", "count": 1}
        ]
        assert result.warnings == [
            (
                f"retention.restore: 1 cleared stamp(s) naming {SUCCESSOR} were "
                "not re-stamped: the re-stamp failed (restamp_failed)"
            )
        ]
        assert "1 cleared stamp(s) not re-stamped (restamp_failed)" in result.message
        assert TARGET not in json.dumps(payload)
        assert all(TARGET not in w for w in result.warnings)
        assert TARGET not in result.message

    @pytest.mark.parametrize("where", ["target_read", "restamp_write"])
    def test_at_restricted_a_failed_restamp_names_the_target(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, where: str
    ) -> None:
        result = self._run(registry, monkeypatch, where, "restricted")

        assert result.status is CommandStatus.SUCCESS, result.message
        assert _restored_payload(registry)["restamp_skipped"] == [
            {"target_id": TARGET, "successor_id": SUCCESSOR, "reason": "restamp_failed"}
        ]
        assert any(TARGET in w for w in result.warnings)


NODE = "entity-archived"
PRECEDENT = "precedent://learning/doc-node"


def _label(sensitivity: str | None) -> dict[str, Any]:
    if sensitivity is None:
        return {}
    return {DATA_CLASSIFICATION_KEY: {"sensitivity": sensitivity}}


def _archived_node(
    registry: StoreRegistry,
    node_id: str = NODE,
    *,
    node_type: str = "concept",
    sensitivity: str | None = None,
    with_history: bool = False,
    **extra: Any,
) -> None:
    """An archived graph node, labelled ``sensitivity`` (none when ``None``)."""
    graph = registry.knowledge.graph_store
    props = {"name": node_id, **_label(sensitivity), **extra}
    if with_history:
        current = Lifecycle(state="current").model_dump(mode="json")
        graph.upsert_node(node_id, node_type, {**props, LIFECYCLE_KEY: current})
    archived = retention_handlers_module.archived_lifecycle("x")
    graph.upsert_node(node_id, node_type, {**props, LIFECYCLE_KEY: archived})


def _node_state(registry: StoreRegistry, node_id: str = NODE) -> str:
    node = registry.knowledge.graph_store.get_node(node_id)
    assert node is not None
    return str(node["properties"][LIFECYCLE_KEY]["state"])


class TestRestoreNodeClearance:
    """A graph node above the caller's clearance reads as a missing id (#1383)."""

    @staticmethod
    def _restore_shape(
        registry: StoreRegistry, item_id: str, clearance: str
    ) -> dict[str, Any]:
        """The restore's result and every event it emitted, with the ids masked.

        The result's ``metadata`` and each event's type, entity and payload are
        compared, so a field that only the hidden path sets is caught wherever
        it lands. ``write_provenance`` is per process, not per item.
        """
        log = registry.operational.event_log
        seen = {e.event_id for e in log.get_events(limit=10_000)}
        result = _restore(registry, item_id, clearance=clearance)
        emitted = [e for e in log.get_events(limit=10_000) if e.event_id not in seen]
        payload = _restored_payload(registry)

        def mask(value: Any) -> Any:
            text = json.dumps(value, sort_keys=True, default=str)
            text = text.replace(result.command_id, "<cmd>").replace(item_id, "<id>")
            return json.loads(text)

        return {
            "status": result.status,
            "message": mask(result.message),
            "warnings": mask(result.warnings),
            "metadata": mask(result.metadata),
            "payload": mask(payload),
            "events": sorted(
                (
                    mask(
                        {
                            "type": str(e.event_type),
                            "entity_id": e.entity_id,
                            "entity_type": e.entity_type,
                            "payload": {
                                k: v
                                for k, v in e.payload.items()
                                if k != "write_provenance"
                            },
                        }
                    )
                    for e in emitted
                ),
                key=lambda e: json.dumps(e, sort_keys=True),
            ),
        }

    def _missing_shape(self, registry: StoreRegistry, clearance: str) -> Any:
        return self._restore_shape(registry, "entity-nowhere", clearance)

    @pytest.mark.parametrize(
        ("clearance", "label"),
        [
            ("internal", "confidential"),
            ("internal", "restricted"),
            ("confidential", "restricted"),
        ],
    )
    def test_a_node_above_clearance_reads_as_missing(
        self, registry: StoreRegistry, clearance: str, label: str
    ) -> None:
        _archived_node(registry, sensitivity=label)

        hidden = self._restore_shape(registry, NODE, clearance)
        missing = self._missing_shape(registry, clearance)

        assert hidden == missing
        assert hidden["status"] is CommandStatus.SUCCESS
        assert hidden["payload"]["skipped_ids"] == ["<id>"]
        assert _node_state(registry) == ARCHIVED_STATE

    @pytest.mark.parametrize(
        ("clearance", "label"),
        [
            ("internal", None),
            ("internal", "internal"),
            ("confidential", "confidential"),
            ("restricted", "restricted"),
            ("restricted", None),
        ],
    )
    def test_a_node_within_clearance_restores(
        self, registry: StoreRegistry, clearance: str, label: str | None
    ) -> None:
        _archived_node(registry, sensitivity=label)

        result = _restore(registry, NODE, clearance=clearance)

        assert result.status is CommandStatus.SUCCESS, result.message
        assert _restored_payload(registry)["restored_ids"] == [NODE]
        assert _node_state(registry) == "current"

    def test_a_malformed_node_label_reads_restricted(
        self, registry: StoreRegistry
    ) -> None:
        _archived_node(registry, **{DATA_CLASSIFICATION_KEY: "not-a-record"})

        hidden = _restore(registry, NODE, clearance="confidential")
        assert hidden.status is CommandStatus.SUCCESS, hidden.message
        assert _restored_payload(registry)["skipped_ids"] == [NODE]
        assert _node_state(registry) == ARCHIVED_STATE

        _restore(registry, NODE, clearance="restricted")
        assert _node_state(registry) == "current"

    @pytest.mark.parametrize("label", [None, "internal", "public"])
    def test_a_public_only_caller_restores_no_node(
        self, registry: StoreRegistry, label: str | None
    ) -> None:
        """``get_graph`` refuses a public-only caller outright, so restore reads
        every node as missing to it, the exact public record included."""
        from trellis.schemas.classification import public_label_record

        extra = (
            {DATA_CLASSIFICATION_KEY: public_label_record()}
            if label == "public"
            else _label(label)
        )
        _archived_node(registry, **extra)

        hidden = self._restore_shape(registry, NODE, "public")
        missing = self._missing_shape(registry, "public")

        assert hidden == missing
        assert hidden["payload"]["skipped_ids"] == ["<id>"]
        assert _node_state(registry) == ARCHIVED_STATE

    def test_a_hidden_precedent_is_skipped_before_its_history_is_read(
        self, registry: StoreRegistry
    ) -> None:
        """A precedent minted archived has no pre-archival history, which a
        cleared caller is refused for by id. Below its label the node reads as
        missing instead, so the refusal does not reveal it."""
        _archived_node(
            registry,
            "precedent-minted",
            node_type="precedent",
            sensitivity="restricted",
        )

        cleared = _restore(registry, "precedent-minted", clearance="restricted")
        assert cleared.status is CommandStatus.REJECTED
        assert _restored_payload(registry)["refused_ids"] == ["precedent-minted"]

        hidden = self._restore_shape(registry, "precedent-minted", "internal")
        missing = self._missing_shape(registry, "internal")
        assert hidden == missing
        assert hidden["payload"]["refused_ids"] == []

    @pytest.mark.parametrize(
        ("clearance", "hidden"),
        [("internal", True), ("confidential", True), ("restricted", False)],
    )
    def test_a_precedent_node_named_directly(
        self, registry: StoreRegistry, clearance: str, hidden: bool
    ) -> None:
        """A promoted precedent's node with no document row reaches the graph
        branch by its id; its own label decides, as ``get_graph`` decides."""
        _archived_node(
            registry,
            PRECEDENT,
            node_type="precedent",
            sensitivity="restricted",
            with_history=True,
        )
        assert registry.knowledge.document_store.get(PRECEDENT) is None

        if hidden:
            shape = self._restore_shape(registry, PRECEDENT, clearance)
            assert shape == self._missing_shape(registry, clearance)
            assert _node_state(registry, PRECEDENT) == ARCHIVED_STATE
        else:
            result = _restore(registry, PRECEDENT, clearance=clearance)
            assert result.status is CommandStatus.SUCCESS, result.message
            assert _node_state(registry, PRECEDENT) == "current"

    @pytest.mark.parametrize(
        ("clearance", "hidden"),
        [("internal", True), ("confidential", True), ("restricted", False)],
    )
    def test_a_precedent_row_whose_node_is_above_clearance(
        self, registry: StoreRegistry, clearance: str, hidden: bool
    ) -> None:
        """The row itself is unlabelled, so only its node's label can hide it."""
        _archived_node(
            registry,
            PRECEDENT,
            node_type="precedent",
            sensitivity="restricted",
            with_history=True,
        )
        archived = retention_handlers_module.archived_lifecycle("x")
        registry.knowledge.document_store.put(
            PRECEDENT, "a precedent body", {LIFECYCLE_KEY: archived}
        )

        if hidden:
            shape = self._restore_shape(registry, PRECEDENT, clearance)
            assert shape == self._missing_shape(registry, clearance)
            assert is_archived(_metadata(registry, PRECEDENT))
        else:
            result = _restore(registry, PRECEDENT, clearance=clearance)
            assert result.status is CommandStatus.SUCCESS, result.message
            assert not is_archived(_metadata(registry, PRECEDENT))

    def test_a_precedent_row_whose_node_is_within_clearance_restores(
        self, registry: StoreRegistry
    ) -> None:
        _archived_node(
            registry,
            PRECEDENT,
            node_type="precedent",
            sensitivity="internal",
            with_history=True,
        )
        archived = retention_handlers_module.archived_lifecycle("x")
        registry.knowledge.document_store.put(
            PRECEDENT, "a precedent body", {LIFECYCLE_KEY: archived}
        )

        result = _restore(registry, PRECEDENT, clearance="internal")

        assert result.status is CommandStatus.SUCCESS, result.message
        assert not is_archived(_metadata(registry, PRECEDENT))

    @pytest.mark.parametrize("clearance", ["internal", "confidential"])
    def test_a_hidden_precedent_tombstone_row_reads_as_missing(
        self, registry: StoreRegistry, clearance: str
    ) -> None:
        """A redaction tombstone is refused by id (``target_redacted``) to a
        caller who may read it. A precedent's tombstone row is unlabelled, so
        only its node's label can hide it, and that check must come first or
        the refusal reveals a precedent the caller cannot read."""
        _archived_node(
            registry,
            PRECEDENT,
            node_type="precedent",
            sensitivity="restricted",
            with_history=True,
        )
        tombstone = {
            **retention_handlers_module.archived_lifecycle("x"),
            "deprecation_reason": REDACTION_TOMBSTONE_REASON,
        }
        registry.knowledge.document_store.put(PRECEDENT, "", {LIFECYCLE_KEY: tombstone})

        cleared = _restore(registry, PRECEDENT, clearance="restricted")
        assert cleared.status is CommandStatus.REJECTED
        assert _restored_payload(registry)["refused_ids"] == [PRECEDENT]

        hidden = self._restore_shape(registry, PRECEDENT, clearance)
        assert hidden == self._missing_shape(registry, clearance)
        assert hidden["payload"]["refused_ids"] == []
