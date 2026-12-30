"""``content_tags.lift_noise`` through the executor every surface builds (#1456)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trellis.classify.feedback import apply_noise_tags
from trellis.errors import ValidationError
from trellis.ingest_corpus.models import chunk_doc_id
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandResult, CommandStatus, Operation
from trellis.mutate.handlers.content_tags import ContentTagsLiftNoiseHandler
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
