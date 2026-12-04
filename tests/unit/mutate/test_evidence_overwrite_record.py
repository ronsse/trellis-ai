"""An ``evidence.ingest`` that replaces an existing document is recorded (#1319).

The overwrite stays allowed; what these pin is that it is visible as a
``document.overwritten`` event carrying digests and key names only, that a
re-put changing nothing stays silent, and that the record can never fail the
write it describes. All fixtures are synthetic.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from tests.redaction_tombstone import make_tombstone
from trellis.core.document_write import REINGEST_STAMP_KEY
from trellis.core.vector_metadata import resolve_vector_store
from trellis.core.write_config import CLASSIFY_ON_INGEST_FLAG
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import CommandStatus
from trellis.mutate.evidence_ingest import build_evidence_ingest_command
from trellis.mutate.executor import MutationExecutor
from trellis.mutate.handlers.evidence_handler import EvidenceIngestHandler
from trellis.mutate.overwrite_record import (
    DIFF_UNRESOLVED,
    MAX_KEY_CHARS,
    MAX_NAMED_KEYS,
    content_digest,
    resolve_overwrite_record,
)
from trellis.ops.write_health import summarize_write_health
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

ID = "doc-ow"
FIRST = "Teal heron first body"
SECOND = "Teal heron second body"


@pytest.fixture
def registry(tmp_path: Path):
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    reg = StoreRegistry(stores_dir=stores_dir)
    yield reg
    reg.close()


def _put(
    registry: StoreRegistry,
    content: str,
    metadata: dict[str, Any] | None = None,
    *,
    command_metadata: dict[str, Any] | None = None,
    reingest_redacted: bool = False,
    requested_by: str = "test:overwrite",
) -> Any:
    command = build_evidence_ingest_command(
        doc_id=ID,
        content=content,
        metadata=metadata,
        requested_by=requested_by,
        derive_idempotency=False,
        command_metadata=command_metadata,
        reingest_redacted=reingest_redacted,
    )
    result = build_curate_executor(registry, clearance="restricted").execute(command)
    assert result.status is CommandStatus.SUCCESS, result.message
    return result


def _overwrites(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.DOCUMENT_OVERWRITTEN, limit=50
    )


class TestRecordedOverwrite:
    def test_a_new_document_is_not_an_overwrite(self, registry: StoreRegistry) -> None:
        _put(registry, FIRST, {"title": "t"})
        assert _overwrites(registry) == []

    def test_an_identical_re_put_stays_silent(self, registry: StoreRegistry) -> None:
        """Defective subject: return a record whenever ``prior`` exists, and
        this re-put records an overwrite."""
        _put(registry, FIRST, {"title": "t", "tags": ["a", "b"]})
        _put(registry, FIRST, {"title": "t", "tags": ["a", "b"]})
        assert _overwrites(registry) == []

    def test_a_content_change_is_recorded_by_digest_only(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, FIRST, {"title": "t"})
        result = _put(registry, SECOND, {"title": "t"})

        (event,) = _overwrites(registry)
        assert event.entity_id == ID
        assert event.entity_type == "document"
        payload = event.payload
        assert payload["doc_id"] == ID
        assert payload["command_id"] == result.command_id
        assert payload["operation"] == "evidence.ingest"
        assert payload["requested_by"] == "test:overwrite"
        assert payload["diff_state"] == "resolved"
        assert payload["content_changed"] is True
        assert payload["replaced_redaction_tombstone"] is False
        assert payload["old_content_sha256"] == content_digest(FIRST)
        assert payload["new_content_sha256"] == content_digest(SECOND)
        assert payload["metadata_keys_added"] == []
        assert payload["metadata_keys_removed"] == []
        assert payload["metadata_keys_changed"] == []
        rendered = json.dumps(payload)
        assert "Teal heron" not in rendered

    def test_metadata_changes_are_recorded_by_key_name_only(
        self, registry: StoreRegistry
    ) -> None:
        """Defective subject: compare only content, and a metadata-only
        replacement (the case #1319 is about) records nothing."""
        _put(
            registry,
            FIRST,
            {"summary": "violet summary", "keep": 1, "gone": "x", "zeta": "z"},
        )
        _put(
            registry,
            FIRST,
            {"summary": "crimson summary", "keep": 1, "zeta": "y", "alpha": "new"},
        )

        (event,) = _overwrites(registry)
        payload = event.payload
        assert payload["content_changed"] is False
        assert payload["old_content_sha256"] == payload["new_content_sha256"]
        assert payload["metadata_keys_added"] == ["alpha"]
        assert payload["metadata_keys_removed"] == ["gone"]
        assert payload["metadata_keys_changed"] == ["summary", "zeta"]
        rendered = json.dumps(payload)
        for value in ("violet", "crimson", '"new"'):
            assert value not in rendered

    def test_the_requesting_claim_rides_along(self, registry: StoreRegistry) -> None:
        _put(registry, FIRST)
        _put(
            registry,
            SECOND,
            requested_by="api:key-1",
            command_metadata={"requested_by_claim": "claimed-agent"},
        )
        (event,) = _overwrites(registry)
        assert event.payload["requested_by"] == "api:key-1"
        assert event.payload["requested_by_claim"] == "claimed-agent"

    def test_the_mutation_executed_payload_is_unchanged(
        self, registry: StoreRegistry
    ) -> None:
        """The overwrite is a second event; the executor's own stays as it was."""
        _put(registry, FIRST)
        _put(registry, SECOND)
        executed = registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED, limit=10
        )
        assert len(executed) == 2
        assert executed[0].payload.keys() == executed[1].payload.keys()
        assert not any("content_changed" in e.payload for e in executed)


class TestVolatileKeys:
    def test_classifier_restamp_on_an_idempotent_re_ingest_is_not_a_change(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """With classify-on-ingest on, each write stamps fresh times into
        ``content_tags``. Defective subject: drop the volatile-field filter
        and the second write records ``content_tags`` as changed."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        store = registry.knowledge.document_store
        _put(registry, FIRST, {"title": "t"})
        first_tags = store.get(ID)["metadata"]["content_tags"]
        time.sleep(0.01)
        _put(registry, FIRST, {"title": "t"})
        second_tags = store.get(ID)["metadata"]["content_tags"]

        # The premise: the stamp really moved between the two writes.
        assert first_tags["importance_scored_at"] != second_tags["importance_scored_at"]
        assert _overwrites(registry) == []

    def test_only_the_freshness_stamps_are_volatile(self) -> None:
        prior = {
            "content": FIRST,
            "metadata": {
                "content_tags": {
                    "signal_quality": "standard",
                    "classified_at": "2026-01-01T00:00:00Z",
                    "importance_scored_at": "2026-01-01T00:00:00Z",
                }
            },
        }
        restamped = {
            "content_tags": {
                "signal_quality": "standard",
                "classified_at": "2026-02-02T00:00:00Z",
                "importance_scored_at": "2026-02-02T00:00:00Z",
            }
        }
        assert resolve_overwrite_record(prior, FIRST, restamped) is None

        retagged = {
            "content_tags": {**restamped["content_tags"], "signal_quality": "noise"}
        }
        record = resolve_overwrite_record(prior, FIRST, retagged)
        assert record is not None
        assert record["metadata_keys_changed"] == ["content_tags"]


class TestRedactionTombstone:
    def test_a_flagged_reingest_says_it_replaced_a_tombstone(
        self, registry: StoreRegistry
    ) -> None:
        """Defective subject: hard-code ``replaced_redaction_tombstone`` to
        ``False`` and this reads as an ordinary content edit."""
        make_tombstone(
            registry.knowledge.document_store, resolve_vector_store(registry), ID
        )
        _put(registry, SECOND, {"title": "t"}, reingest_redacted=True)

        (event,) = _overwrites(registry)
        payload = event.payload
        assert payload["replaced_redaction_tombstone"] is True
        assert payload["content_changed"] is True
        assert payload["old_content_sha256"] == content_digest("")
        # The guard's stamp is in the bag written, so it is named as added.
        assert REINGEST_STAMP_KEY in payload["metadata_keys_added"]
        assert "title" in payload["metadata_keys_added"]


class TestAdvisory:
    def test_an_undiffable_prior_still_yields_a_record(self) -> None:
        """Defective subject: return ``None`` on failure, and an overwrite
        that could not be compared disappears from the audit trail."""
        record = resolve_overwrite_record(
            ["not", "a", "row"],  # type: ignore[arg-type]
            FIRST,
            {"k": 1},
            doc_id=ID,
        )
        assert record == {"diff_state": DIFF_UNRESOLVED}

    def test_a_raising_record_never_fails_the_write(
        self, registry: StoreRegistry
    ) -> None:
        """Defective subject: drop the blanket ``except`` in
        ``resolve_overwrite_record`` and this write fails after landing."""
        _put(registry, FIRST)
        with patch(
            "trellis.mutate.overwrite_record._overwrite_record",
            side_effect=RuntimeError("boom"),
        ):
            _put(registry, SECOND)
        assert registry.knowledge.document_store.get(ID)["content"] == SECOND
        (event,) = _overwrites(registry)
        assert event.payload["diff_state"] == DIFF_UNRESOLVED

    def test_a_dead_event_log_is_a_warning_not_a_failure(
        self, registry: StoreRegistry
    ) -> None:
        _put(registry, FIRST)
        event_log = registry.operational.event_log
        real_emit = event_log.emit

        def emit(event_type: Any, *args: Any, **kwargs: Any) -> Any:
            if event_type == EventType.DOCUMENT_OVERWRITTEN:
                msg = "event log down"
                raise RuntimeError(msg)
            return real_emit(event_type, *args, **kwargs)

        with patch.object(event_log, "emit", side_effect=emit):
            result = _put(registry, SECOND)
        assert registry.knowledge.document_store.get(ID)["content"] == SECOND
        assert any(EventType.DOCUMENT_OVERWRITTEN in w for w in result.warnings)


class TestNoExtraRead:
    def test_the_new_document_path_reads_the_row_no_more_than_before(
        self, registry: StoreRegistry
    ) -> None:
        """The record reuses the row ``put_document`` read for its tombstone
        guard. Defective subject: read the row again in the handler, and a new
        document's write takes three reads instead of two (``refuse_overwrite``
        and the tombstone guard)."""
        store = registry.knowledge.document_store
        real_get = store.get
        calls: list[str] = []

        def get(doc_id: str) -> Any:
            calls.append(doc_id)
            return real_get(doc_id)

        with patch.object(store, "get", side_effect=get):
            _put(registry, FIRST)
        assert calls.count(ID) == 2


#: Every key a resolved ``DOCUMENT_OVERWRITTEN`` payload may carry.
RESOLVED_PAYLOAD_KEYS = {
    "doc_id",
    "command_id",
    "operation",
    "requested_by",
    "diff_state",
    "replaced_redaction_tombstone",
    "content_changed",
    "old_content_sha256",
    "new_content_sha256",
    "metadata_keys_added",
    "metadata_keys_added_truncated",
    "metadata_keys_removed",
    "metadata_keys_removed_truncated",
    "metadata_keys_changed",
    "metadata_keys_changed_truncated",
}
SENTINEL = "QX7SENTINELZZ"


class TestNoContentReachesThePayload:
    def test_the_payload_is_exactly_digests_and_key_names(
        self, registry: StoreRegistry
    ) -> None:
        """Defective subject: add any field to the payload in
        ``_record_overwrite`` (``payload["old_title"] = ...``), and the key
        set or the sentinel check fails."""
        _put(
            registry,
            f"{FIRST} {SENTINEL}",
            {"title": f"old {SENTINEL}", "gone": SENTINEL, "keep": [SENTINEL]},
        )
        _put(
            registry,
            f"{SECOND} {SENTINEL}",
            {"title": f"new {SENTINEL}", "fresh": SENTINEL, "keep": [SENTINEL]},
        )

        (event,) = _overwrites(registry)
        assert set(event.payload) == RESOLVED_PAYLOAD_KEYS
        assert SENTINEL not in json.dumps(event.payload)
        assert event.payload["metadata_keys_added"] == ["fresh"]
        assert event.payload["metadata_keys_removed"] == ["gone"]
        assert event.payload["metadata_keys_changed"] == ["title"]


class TestKeyNamesAreBounded:
    def test_two_thousand_keys_give_a_bounded_record(self) -> None:
        """Defective subject: drop the list cap, and all 2001 names land in
        the event log."""
        prior = {"content": FIRST, "metadata": {}}
        metadata = {f"k{i:04d}": i for i in range(2001)}
        record = resolve_overwrite_record(prior, FIRST, metadata)
        assert record is not None
        assert len(record["metadata_keys_added"]) == MAX_NAMED_KEYS
        assert record["metadata_keys_added"] == sorted(metadata)[:MAX_NAMED_KEYS]
        assert record["metadata_keys_added_truncated"] == 2001 - MAX_NAMED_KEYS
        assert record["metadata_keys_removed_truncated"] == 0
        assert len(json.dumps(record)) < 4096

    def test_a_long_name_is_recorded_as_a_digest_never_a_prefix(self) -> None:
        """Defective subject: cut a long name to a prefix (or keep it whole),
        and caller text reaches the event log."""
        long_name = f"{SENTINEL}_" + "x" * MAX_KEY_CHARS
        prior = {"content": FIRST, "metadata": {long_name: 1, "short": 1}}
        record = resolve_overwrite_record(prior, FIRST, {"short": 2})
        assert record is not None
        assert record["metadata_keys_removed"] == [
            f"sha256:{content_digest(long_name)}"
        ]
        assert record["metadata_keys_changed"] == ["short"]
        assert SENTINEL not in json.dumps(record)


class TestOverwriteCountIsNotASubsetOfAccepted:
    def test_a_strict_embed_failure_still_counts_its_overwrite(
        self, registry: StoreRegistry
    ) -> None:
        """A ``strict`` write replaces the row before its embed fails: the
        command is FAILED, the overwrite stands and is recorded."""
        _put(registry, FIRST)

        def broken_embedder(_content: str) -> list[float]:
            msg = "embedder unavailable"
            raise RuntimeError(msg)

        executor = MutationExecutor(
            event_log=registry.operational.event_log,
            handlers={
                "evidence.ingest": EvidenceIngestHandler(
                    registry, embed="strict", embedding_fn=broken_embedder
                )
            },
        )
        command = build_evidence_ingest_command(
            doc_id=ID,
            content=SECOND,
            requested_by="test:overwrite",
            embed_mode="strict",
            derive_idempotency=False,
        )
        result = executor.execute(command)

        assert result.status is CommandStatus.FAILED
        assert registry.knowledge.document_store.get(ID)["content"] == SECOND
        report = summarize_write_health(registry.operational.event_log, days=1)
        assert report.overwrites == 1
        assert report.accepted == 1
        assert report.executor_rejected == 1
