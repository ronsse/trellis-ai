"""MCP doors and the ``capture:`` namespace (#1448).

``save_memory(doc_id=...)`` and ``execute_mutation("evidence.ingest")`` each
take a caller-chosen document id. Under ``capture:`` neither may create a row
or rewrite one, because ``trellis worker backfill-project-records`` would join
the row to whatever session its ``session_id`` names. Both variants per door,
then the backfill. Real SQLite stores and the real tools.

Defective subject: drop the ``capture_write_refusal`` call in
``EvidenceIngestHandler.handle`` and each write below is stored.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from mcp.shared.exceptions import MCPError

import trellis.mcp.server as server_mod
from tests.capture_namespace import (
    PLANTED_ID,
    VICTIM_SESSION,
    run_backfill,
    sweep_capture,
    write_both_sessions,
)
from tests.unit.mcp.conftest import unwrap_tool
from tests.unit.mcp.test_sensitivity_surfaces import as_http
from trellis.ops.domain_resolution import clear_domain_vocabulary_cache
from trellis_workers.session_capture import backfill

if TYPE_CHECKING:
    from pathlib import Path

    from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)
execute_mutation = unwrap_tool(server_mod.execute_mutation)

KEY = "domain_resolution"
TEXT = "caller text filed in the sweep's namespace, through MCP. " * 4


@pytest.fixture(autouse=True)
def _backfill_reads_tmp(monkeypatch: pytest.MonkeyPatch) -> None:
    clear_domain_vocabulary_cache()
    monkeypatch.setattr(backfill, "is_ephemeral_project", lambda _p, _r: False)


def _write(door: str, doc_id: str, metadata: dict, content: str = TEXT) -> str:
    """Drive one door; its reply text, or the refusal's message."""
    try:
        if door == "save_memory":
            with as_http(["ingest"]):
                return str(
                    save_memory(content=content, doc_id=doc_id, metadata=metadata)
                )
        with as_http(["mutate"]):
            return str(
                execute_mutation(
                    operation="evidence.ingest",
                    args={
                        "evidence": {
                            "doc_id": doc_id,
                            "content": content,
                            "metadata": metadata,
                        }
                    },
                )
            )
    except MCPError as exc:
        return f"REFUSED {exc}"


def _refused(reply: str) -> bool:
    return "session-capture sweep" in reply and (
        reply.startswith("REFUSED") or '"status": "rejected"' in reply
    )


DOORS = ["save_memory", "execute_mutation"]


@pytest.mark.parametrize("door", DOORS)
def test_a_caller_cannot_create_a_row_in_the_capture_namespace(
    temp_registry: StoreRegistry, tmp_path: Path, door: str
) -> None:
    root = write_both_sessions(tmp_path)

    reply = _write(door, PLANTED_ID, {"title": "mine", "session_id": VICTIM_SESSION})
    report = run_backfill(temp_registry, root)

    assert _refused(reply), reply
    assert temp_registry.knowledge.document_store.get(PLANTED_ID) is None
    assert report.captures_scanned == 0


@pytest.mark.parametrize("door", DOORS)
def test_a_caller_cannot_re_point_a_sweep_capture_at_another_session(
    temp_registry: StoreRegistry, tmp_path: Path, door: str
) -> None:
    root = write_both_sessions(tmp_path)
    doc_id = sweep_capture(temp_registry)
    store = temp_registry.knowledge.document_store
    before = store.get(doc_id)
    stolen = {**before["metadata"], "session_id": VICTIM_SESSION}

    # The same content (a pure metadata re-put) and new content alike.
    # ``save_memory`` answers the same content with its exact-hash dedup,
    # before any write, which leaves the row as it is too.
    for content in (before["content"], TEXT):
        reply = _write(door, doc_id, stolen, content=content)
        if door == "save_memory" and content == before["content"]:
            assert reply.startswith("Memory already exists"), reply
        else:
            assert _refused(reply), reply
        assert store.get(doc_id) == before
    report = run_backfill(temp_registry, root)

    assert report.outcomes["written"] == 1
    assert store.get(doc_id)["metadata"][KEY]["raw"] == "gadget-app"


def test_a_lifecycle_only_change_through_execute_mutation_is_accepted(
    temp_registry: StoreRegistry,
) -> None:
    """The documented undo: the stored bag, ``lifecycle`` set ``current``."""
    doc_id = sweep_capture(temp_registry)
    store = temp_registry.knowledge.document_store
    row = store.get(doc_id)
    stamped = {
        **row["metadata"],
        "lifecycle": {"state": "superseded", "superseded_by": "doc-next"},
    }
    store.put(doc_id, row["content"], stamped, preserve_updated_at=True)
    bag = {**stamped, "lifecycle": {"state": "current"}}

    reply = _write("execute_mutation", doc_id, bag, content=row["content"])

    assert '"status": "success"' in reply, reply
    assert store.get(doc_id)["metadata"]["lifecycle"]["state"] == "current"
