"""``content_tags.lift_noise`` through the executor every surface builds (#1456)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import trellis.mutate.handlers.content_tags as ct_mod
from trellis.classify.feedback import apply_noise_tags
from trellis.errors import ValidationError
from trellis.ingest_corpus.models import chunk_doc_id
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandResult, CommandStatus, Operation
from trellis.mutate.handlers.content_tags import (
    LIFT_NOT_RECORDED_MARKER,
    LIFT_NOT_RECORDED_WARNING,
    ContentTagsLiftNoiseHandler,
)
from trellis.schemas.classification import DATA_CLASSIFICATION_KEY
from trellis.stores.base.event_log import EventType
from trellis.stores.null.event_log import NullEventLog
from trellis.stores.registry import StoreRegistry


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    return StoreRegistry(stores_dir=stores)


def _demote(reg: StoreRegistry, doc_id: str, metadata: dict[str, Any]) -> None:
    reg.knowledge.document_store.put(doc_id, f"content of {doc_id}", metadata)
    result = apply_noise_tags(
        [doc_id], reg.knowledge.document_store, reg.knowledge.vector_store
    )
    assert result.updated == 1


def _quality(reg: StoreRegistry, doc_id: str) -> Any:
    row = reg.knowledge.document_store.get(doc_id)
    assert row is not None
    return row["metadata"]["content_tags"]["signal_quality"]


def _lift(
    reg: StoreRegistry, doc_id: str, *, clearance: str = "restricted"
) -> CommandResult:
    return build_curate_executor(reg, clearance=clearance).execute(  # type: ignore[arg-type]
        Command(
            operation=Operation.CONTENT_TAGS_LIFT_NOISE,
            args={"doc_id": doc_id, "reason": "reviewed"},
            requested_by="test",
        )
    )


def _lift_events(reg: StoreRegistry) -> list[Any]:
    return reg.operational.event_log.get_events(
        event_type=EventType.CONTENT_TAGS_NOISE_LIFTED, limit=10
    )


def test_a_document_above_clearance_reads_as_missing(registry: StoreRegistry) -> None:
    _demote(registry, "doc-r", {DATA_CLASSIFICATION_KEY: {"sensitivity": "restricted"}})
    hidden = _lift(registry, "doc-r", clearance="internal")
    missing = _lift(registry, "doc-none", clearance="internal")
    assert hidden.status is missing.status is CommandStatus.REJECTED
    assert hidden.message.replace("doc-r", "X") == missing.message.replace(
        "doc-none", "X"
    )
    assert _quality(registry, "doc-r") == "noise"
    assert _lift_events(registry) == []


def test_an_internal_caller_lifts_the_visible_chunks(registry: StoreRegistry) -> None:
    """A chunk is read at the caller's clearance too; an unlabelled one is seen."""
    _demote(registry, "doc-p", {"chunk_count": 1})
    chunk = chunk_doc_id("doc-p", 0)
    _demote(registry, chunk, {})
    result = _lift(registry, "doc-p", clearance="internal")
    assert result.status is CommandStatus.SUCCESS, result.message
    assert _lift_events(registry)[0].payload["lifted_chunk_ids"] == [chunk]


def test_refuses_a_null_event_log(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _demote(registry, "doc-a", {})
    monkeypatch.setattr(
        type(registry.operational),
        "event_log",
        property(lambda _self: NullEventLog()),
    )
    with pytest.raises(ValidationError) as exc:
        ContentTagsLiftNoiseHandler(registry).handle(
            Command(
                operation=Operation.CONTENT_TAGS_LIFT_NOISE,
                args={"doc_id": "doc-a", "reason": "r"},
            )
        )
    assert exc.value.code == "lift_noise_requires_event_log"
    assert _quality(registry, "doc-a") == "noise"


@pytest.mark.parametrize(
    ("doc_id", "reason", "code"),
    [
        ("", "r", "lift_noise_id_required"),
        ("doc-a", "", "lift_noise_reason_required"),
        ("doc-a", "x" * 2001, "lift_noise_reason_too_long"),
        ("doc-std", "r", "lift_noise_not_noise"),
        ("doc-none", "r", "lift_noise_not_found"),
    ],
)
def test_refusal_codes(
    registry: StoreRegistry, doc_id: str, reason: str, code: str
) -> None:
    _demote(registry, "doc-a", {})
    registry.knowledge.document_store.put(
        "doc-std", "x", {"content_tags": {"signal_quality": "standard"}}
    )
    with pytest.raises(ValidationError) as exc:
        ContentTagsLiftNoiseHandler(registry).handle(
            Command(
                operation=Operation.CONTENT_TAGS_LIFT_NOISE,
                args={"doc_id": doc_id, "reason": reason},
            )
        )
    assert exc.value.code == code
    assert _quality(registry, "doc-a") == "noise"


def _chunked(reg: StoreRegistry, parent: str, n: int) -> list[str]:
    """A demoted parent with ``n`` demoted chunks, each with a vector row."""
    ids = [chunk_doc_id(parent, i) for i in range(n)]
    for doc_id, meta in [(parent, {"chunk_count": n})] + [
        (c, {"parent_doc_id": parent}) for c in ids
    ]:
        reg.knowledge.document_store.put(doc_id, f"content of {doc_id}", meta)
        reg.knowledge.vector_store.upsert(doc_id, [1.0, 0.0, 0.5], meta)
    result = apply_noise_tags(
        [parent, *ids], reg.knowledge.document_store, reg.knowledge.vector_store
    )
    assert result.updated == n + 1
    return ids


def _flaky_put(monkeypatch: pytest.MonkeyPatch, fail_on_call: int) -> None:
    """Make the handler's ``put_document`` raise on its ``fail_on_call``-th call."""
    real = ct_mod.put_document
    calls = {"n": 0}

    def flaky(*args: Any, **kwargs: Any) -> Any:
        calls["n"] += 1
        if calls["n"] == fail_on_call:
            msg = "store went away"
            raise RuntimeError(msg)
        return real(*args, **kwargs)

    monkeypatch.setattr(ct_mod, "put_document", flaky)


class TestPartialFailure:
    """A write that raises part-way is recorded, and a retry can finish it."""

    def test_a_failure_part_way_is_recorded_and_a_retry_finishes(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunks = _chunked(registry, "doc-p", 3)
        real = ct_mod.put_document
        _flaky_put(monkeypatch, 3)  # the parent, chunk 0, then chunk 1 raises
        first = _lift(registry, "doc-p")
        assert first.status is CommandStatus.FAILED
        assert [_quality(registry, i) for i in ["doc-p", *chunks]] == [
            "standard",
            "standard",
            "noise",
            "noise",
        ]
        (event,) = _lift_events(registry)
        payload = event.payload
        assert payload["doc_lifted"] is True
        assert payload["lifted_chunk_ids"] == [chunks[0]]
        assert payload["unfinished_ids"] == chunks[1:]
        assert payload["error"] == "RuntimeError"
        assert payload["reason"] == "reviewed"

        monkeypatch.setattr(ct_mod, "put_document", real)
        retry = _lift(registry, "doc-p")
        assert retry.status is CommandStatus.SUCCESS, retry.message
        assert [_quality(registry, i) for i in ["doc-p", *chunks]] == ["standard"] * 4
        latest = max(_lift_events(registry), key=lambda e: e.occurred_at).payload
        assert latest["doc_lifted"] is False
        assert latest["lifted_chunk_ids"] == chunks[1:]
        assert latest["vector_mirror"] is None
        assert "unfinished_ids" not in latest
        assert "error" not in latest

    def test_a_failure_on_the_first_write_lifts_nothing_and_says_so(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        chunks = _chunked(registry, "doc-p", 2)
        _flaky_put(monkeypatch, 1)
        assert _lift(registry, "doc-p").status is CommandStatus.FAILED
        (event,) = _lift_events(registry)
        assert event.payload["doc_lifted"] is False
        assert event.payload["lifted_chunk_ids"] == []
        assert event.payload["unfinished_ids"] == ["doc-p", *chunks]

    def test_neither_the_parent_nor_a_chunk_noise_is_refused(
        self, registry: StoreRegistry
    ) -> None:
        _chunked(registry, "doc-p", 1)
        assert _lift(registry, "doc-p").status is CommandStatus.SUCCESS
        again = _lift(registry, "doc-p")
        assert again.status is CommandStatus.REJECTED
        assert len(_lift_events(registry)) == 1


def test_a_redaction_tombstone_is_refused(registry: StoreRegistry) -> None:
    tombstone = {
        "content_tags": {"signal_quality": "noise"},
        "lifecycle": {"state": "archived", "deprecation_reason": "redacted"},
    }
    registry.knowledge.document_store.put("doc-t", "", tombstone)
    with pytest.raises(ValidationError) as exc:
        ContentTagsLiftNoiseHandler(registry).handle(
            Command(
                operation=Operation.CONTENT_TAGS_LIFT_NOISE,
                args={"doc_id": "doc-t", "reason": "r"},
            )
        )
    assert exc.value.code == "lift_noise_redacted"
    assert _quality(registry, "doc-t") == "noise"
    assert _lift_events(registry) == []


def test_a_tombstoned_chunk_is_left_alone(registry: StoreRegistry) -> None:
    chunks = _chunked(registry, "doc-p", 2)
    registry.knowledge.document_store.put(
        chunks[1],
        "",
        {
            "content_tags": {"signal_quality": "noise"},
            "lifecycle": {"state": "archived", "deprecation_reason": "redacted"},
        },
    )
    result = _lift(registry, "doc-p")
    assert result.status is CommandStatus.SUCCESS, result.message
    assert _lift_events(registry)[0].payload["lifted_chunk_ids"] == [chunks[0]]
    assert _quality(registry, chunks[1]) == "noise"


def test_a_failed_parent_mirror_is_reported(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parent's own failed vector mirror is named in the event and a warning."""
    _chunked(registry, "doc-p", 1)

    def boom(*_args: Any, **_kwargs: Any) -> None:
        msg = "vector store down"
        raise RuntimeError(msg)

    monkeypatch.setattr(type(registry.knowledge.vector_store), "upsert", boom)
    result = _lift(registry, "doc-p")
    assert result.status is CommandStatus.SUCCESS, result.message
    payload = _lift_events(registry)[0].payload
    assert payload["vector_mirror"] == "failed"
    assert payload["vector_mirror_failed_ids"] == ["doc-p", chunk_doc_id("doc-p", 0)]
    assert len(result.warnings) == 1


def test_a_chunk_lift_stamps_fresh_and_keeps_updated_at(
    registry: StoreRegistry,
) -> None:
    chunks = _chunked(registry, "doc-p", 1)
    before = registry.knowledge.document_store.get(chunks[0])
    assert before is not None
    result = _lift(registry, "doc-p")
    assert result.status is CommandStatus.SUCCESS, result.message
    parent = registry.knowledge.document_store.get("doc-p")
    after = registry.knowledge.document_store.get(chunks[0])
    assert parent is not None
    assert after is not None
    tags, old = after["metadata"]["content_tags"], before["metadata"]["content_tags"]
    for key in ("classified_at", "importance_scored_at"):
        assert tags[key] == parent["metadata"]["content_tags"][key]
        assert tags[key] != old.get(key)
    assert after["updated_at"] == before["updated_at"]


def test_an_audit_emit_failure_does_not_fail_the_lift(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _demote(registry, "doc-a", {})
    log_type = type(registry.operational.event_log)
    real_emit = log_type.emit

    def emit(self: Any, event_type: Any, *args: Any, **kwargs: Any) -> Any:
        if event_type == EventType.CONTENT_TAGS_NOISE_LIFTED:
            msg = "event log full"
            raise RuntimeError(msg)
        return real_emit(self, event_type, *args, **kwargs)

    monkeypatch.setattr(log_type, "emit", emit)
    result = _lift(registry, "doc-a")
    assert result.status is CommandStatus.SUCCESS, result.message
    assert _quality(registry, "doc-a") == "standard"
    # The gate's only record of the lift is gone, and the result says so.
    assert [w for w in result.warnings if w.startswith(LIFT_NOT_RECORDED_MARKER)] == [
        LIFT_NOT_RECORDED_WARNING
    ]
    assert LIFT_NOT_RECORDED_MARKER in result.message


def test_a_recorded_lift_carries_no_not_recorded_warning(
    registry: StoreRegistry,
) -> None:
    _demote(registry, "doc-a", {})
    result = _lift(registry, "doc-a")
    assert result.status is CommandStatus.SUCCESS, result.message
    assert not [w for w in result.warnings if LIFT_NOT_RECORDED_MARKER in w]
