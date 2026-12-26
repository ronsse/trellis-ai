"""Every legitimate non-sweep writer of a capture row still works (#1448).

No caller door may create or rewrite a ``capture:`` row any more. The writers
that change one without being the sweep must keep working on it: the
supersession stamps (``save_memory(supersedes=)``, the reconcile verdict,
``trellis curate corrections apply``), ``retention.archive`` / ``restore`` and
the restore's re-stamp, ``apply_noise_tags``, ``classification.set``,
``redaction.apply`` and ``trellis admin resync-vector-metadata``. Each test
writes a capture the way the sweep does, runs one writer, and checks that the
writer's change landed and every key the sweep wrote is still there, so the
backfill still reads the row as the sweep's. The backfill and the sweep's own
re-put are pinned in ``tests/unit/workers/session_capture``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

import trellis.mcp.server as server_mod
from tests.capture_namespace import OWN_SESSION, sweep_capture
from tests.unit.mcp.conftest import unwrap_tool
from tests.unit.mcp.test_sensitivity_surfaces import as_http
from trellis.classify.feedback import apply_noise_tags
from trellis.core.reserved_doc_ids import is_sweep_shaped_capture
from trellis.feedback.corrections import CORRECTIONS_CLI_SURFACE
from trellis.mcp.reconcile import mark_document_superseded
from trellis.mcp.supersession import supersede_document
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.schemas.classification import LIFECYCLE_KEY, Lifecycle
from trellis_cli.admin_resync_vector_metadata import run_resync_vector_metadata

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)
execute_mutation = unwrap_tool(server_mod.execute_mutation)

KEY = "domain_resolution"
RECORD = {"raw": "gadget-app", "resolved": "gadget-app", "how": "exact", "v": 2}
SUCCESSOR_TEXT = "an unrelated successor about queues and retry budgets. " * 4


@pytest.fixture
def capture_id(temp_registry: StoreRegistry) -> str:
    return sweep_capture(temp_registry, extra={KEY: dict(RECORD)})


def _meta(registry: StoreRegistry, doc_id: str) -> dict[str, Any]:
    row = registry.knowledge.document_store.get(doc_id)
    assert row is not None
    return dict(row["metadata"])


def _sweep_keys_kept(registry: StoreRegistry, doc_id: str) -> None:
    meta = _meta(registry, doc_id)
    assert meta["session_id"] == OWN_SESSION
    assert meta[KEY] == RECORD
    assert is_sweep_shaped_capture(doc_id, meta)


def _successor(registry: StoreRegistry, doc_id: str = "doc-successor") -> str:
    registry.knowledge.document_store.put(doc_id, SUCCESSOR_TEXT, {"title": "next"})
    return doc_id


def test_save_memory_supersedes_stamps_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    with as_http(["ingest"]):
        reply = save_memory(content=SUCCESSOR_TEXT, supersedes=capture_id)

    meta = _meta(temp_registry, capture_id)
    assert "superseded" in reply.lower() or "saved" in reply.lower(), reply
    assert meta[LIFECYCLE_KEY]["state"] == "superseded"
    _sweep_keys_kept(temp_registry, capture_id)


def test_the_corrections_stamp_lands_on_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    """``corrections apply`` stamps its target with ``supersede_document``."""
    successor = _successor(temp_registry)

    error = supersede_document(
        temp_registry,
        doc_id=capture_id,
        successor=successor,
        requested_by=CORRECTIONS_CLI_SURFACE,
        clearance="restricted",
    )

    assert error is None
    assert _meta(temp_registry, capture_id)[LIFECYCLE_KEY]["superseded_by"] == (
        successor
    )
    _sweep_keys_kept(temp_registry, capture_id)


def test_the_reconcile_verdict_stamp_lands_on_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    successor = _successor(temp_registry)

    refusal = mark_document_superseded(
        temp_registry.knowledge.document_store,
        old_doc_id=capture_id,
        new_doc_id=successor,
        vector_store=temp_registry.knowledge.vector_store,
    )

    assert refusal is None
    assert _meta(temp_registry, capture_id)[LIFECYCLE_KEY]["state"] == "superseded"
    _sweep_keys_kept(temp_registry, capture_id)


def test_archive_and_restore_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    with as_http(["mutate", "admin"]):
        execute_mutation(
            operation="retention.archive", args={"doc_id": capture_id, "reason": "t"}
        )
    assert _meta(temp_registry, capture_id)[LIFECYCLE_KEY]["state"] == "archived"
    _sweep_keys_kept(temp_registry, capture_id)

    with as_http(["mutate", "admin"]):
        execute_mutation(
            operation="retention.restore",
            args={"item_ids": [capture_id], "reason": "t"},
        )

    assert _meta(temp_registry, capture_id)[LIFECYCLE_KEY]["state"] == "current"
    _sweep_keys_kept(temp_registry, capture_id)


def test_restore_re_stamps_a_capture_target(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    """Archiving a successor clears its target's stamp; restoring puts it back
    through ``evidence.ingest``, the one capture write the handler accepts."""
    successor = _successor(temp_registry)
    store = temp_registry.knowledge.document_store
    row = store.get(capture_id)
    stamp = Lifecycle(state="superseded", superseded_by=successor)
    store.put(
        capture_id,
        row["content"],
        {**row["metadata"], LIFECYCLE_KEY: stamp.model_dump(mode="json")},
        preserve_updated_at=True,
    )
    executor = build_curate_executor(temp_registry, clearance="restricted")

    archived = executor.execute(
        Command(
            operation=Operation.RETENTION_ARCHIVE,
            args={"doc_id": successor, "reason": "withdrawn"},
            target_id=successor,
            target_type="document",
            requested_by="test:archive",
        )
    )
    assert archived.status is CommandStatus.SUCCESS, archived.message
    assert LIFECYCLE_KEY not in _meta(temp_registry, capture_id)
    restored = executor.execute(
        Command(
            operation=Operation.RETENTION_RESTORE,
            args={"item_ids": [successor], "reason": "undo"},
            requested_by="test:restore",
        )
    )

    assert restored.status is CommandStatus.SUCCESS, restored.message
    assert f"re-stamped {capture_id} superseded again" in restored.message
    assert _meta(temp_registry, capture_id)[LIFECYCLE_KEY]["superseded_by"] == (
        successor
    )
    _sweep_keys_kept(temp_registry, capture_id)


def test_noise_tags_and_a_label_write_on_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    result = apply_noise_tags(
        [capture_id],
        temp_registry.knowledge.document_store,
        temp_registry.knowledge.vector_store,
    )
    assert result.updated == 1
    with as_http(["mutate", "confidential"]):
        execute_mutation(
            operation="classification.set",
            args={"doc_id": capture_id, "sensitivity": "confidential"},
        )

    meta = _meta(temp_registry, capture_id)
    assert meta["content_tags"]["signal_quality"] == "noise"
    assert meta["data_classification"]["sensitivity"] == "confidential"
    _sweep_keys_kept(temp_registry, capture_id)


def test_redaction_blanks_a_capture(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    # Redaction targets a graph node whose id is a document id (memory
    # extraction mints one per document) and blanks that document too.
    temp_registry.knowledge.graph_store.upsert_node(
        node_id=capture_id, node_type="concept", properties={"name": "x"}
    )
    result = build_curate_executor(temp_registry, clearance="restricted").execute(
        Command(
            operation=Operation.REDACTION_APPLY,
            args={"target_id": capture_id, "reason": "leaked a token"},
        )
    )

    assert result.status is CommandStatus.SUCCESS, result.message
    row = temp_registry.knowledge.document_store.get(capture_id)
    assert row is not None
    assert row["content"] == ""


def test_resync_vector_metadata_repairs_a_capture_vector_row(
    temp_registry: StoreRegistry, capture_id: str
) -> None:
    vectors = temp_registry.knowledge.vector_store
    vectors.upsert(capture_id, [0.1, 0.2, 0.3], {"excerpt": "x"})
    store = temp_registry.knowledge.document_store
    row = store.get(capture_id)
    # An archive that reached only the document row: a divergent vector row.
    store.put(
        capture_id,
        row["content"],
        {**row["metadata"], LIFECYCLE_KEY: {"state": "archived"}},
        preserve_updated_at=True,
    )
    before = store.get(capture_id)

    summary = run_resync_vector_metadata(temp_registry)

    assert summary["repaired"] == 1
    vector = vectors.get(capture_id)
    assert vector is not None
    assert vector["metadata"][LIFECYCLE_KEY]["state"] == "archived"
    assert store.get(capture_id) == before
    _sweep_keys_kept(temp_registry, capture_id)
