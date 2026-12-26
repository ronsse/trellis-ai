"""MCP document writes and the ``domain_resolution`` record (#1448).

``metadata["domain_resolution"]`` says which project a document was written in,
and the demotion pass reads it under ``TRELLIS_DEMOTION_CITATION_SCOPE=
own_project``, so a caller must not plant one. The key sits in
``DOCUMENT_POINTER_REFUSALS`` beside ``lifecycle`` and ``evidence_ref``, and each
MCP door refuses it the way it refuses them: ``save_memory`` whatever the value,
``execute_mutation``'s ``evidence.ingest`` unless the stored row already holds
the same record. ``save_knowledge`` has no metadata argument, so its evidence
document cannot carry one. Real SQLite stores and the real tools.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS

import trellis.mcp.server as server_mod
from tests.unit.mcp.conftest import unwrap_tool
from tests.unit.mcp.test_sensitivity_surfaces import as_http, as_stdio

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)
save_knowledge = unwrap_tool(server_mod.save_knowledge)
execute_mutation = unwrap_tool(server_mod.execute_mutation)

#: The key, spelled by hand rather than imported from the table under test.
KEY = "domain_resolution"
OLD = "rotation notes old: rotate the signing key, then the verifier. " * 4
NEW = "rotation notes new: rotate the verifier first, then the key. " * 4
MUTATE = ["mutate"]
#: The shape the capture sweep writes (invented project names).
SWEEP_RECORD = {
    "raw": "demo-project",
    "resolved": "demo-project",
    "how": "exact",
    "project_from": "cwd",
    "v": 1,
}
FORGED = {"raw": "nowhere", "resolved": "nowhere", "how": "exact"}


def _footprint(registry: StoreRegistry, *doc_ids: str) -> dict[str, Any]:
    """Everything a write could touch: documents, vectors and events."""
    knowledge = registry.knowledge
    return {
        "documents": knowledge.document_store.count(),
        "rows": {d: knowledge.document_store.get(d) for d in doc_ids},
        "vectors": {d: knowledge.vector_store.get(d) for d in doc_ids},
        "events": registry.operational.event_log.count(),
    }


@pytest.fixture(autouse=True)
def _seeded(temp_registry: StoreRegistry) -> None:
    documents = temp_registry.knowledge.document_store
    documents.put("doc-old", OLD, {"title": "Old"})
    documents.put("doc-captured", OLD, {"title": "Cap", KEY: SWEEP_RECORD})


class TestSaveMemory:
    @pytest.mark.parametrize(
        "value", [FORGED, SWEEP_RECORD, {}, "demo-project", None], ids=str
    )
    @pytest.mark.parametrize(
        "doc_id", ["doc-fresh", "doc-old", "doc-captured", None], ids=str
    )
    def test_any_record_is_refused_and_nothing_is_written(
        self, temp_registry: StoreRegistry, value: Any, doc_id: str | None
    ) -> None:
        ids = ("doc-fresh", "doc-old", "doc-captured")
        before = _footprint(temp_registry, *ids)
        with as_http(MUTATE), pytest.raises(MCPError) as err:
            save_memory(content=NEW, doc_id=doc_id, metadata={"title": "t", KEY: value})
        assert err.value.error.code == INVALID_PARAMS
        message = err.value.error.message
        assert message.startswith("metadata.domain_resolution may not be set")
        assert "session-capture sweep" in message
        assert message.endswith("Nothing was written")
        assert err.value.error.data == {
            "field": f"metadata.{KEY}",
            "tool": "save_memory",
        }
        assert _footprint(temp_registry, *ids) == before

    def test_stdio_is_held_to_the_same_rule(self, temp_registry: StoreRegistry) -> None:
        before = _footprint(temp_registry, "doc-fresh")
        with as_stdio(), pytest.raises(MCPError) as err:
            save_memory(content=NEW, doc_id="doc-fresh", metadata={KEY: FORGED})
        assert "metadata.domain_resolution may not be set" in err.value.error.message
        assert _footprint(temp_registry, "doc-fresh") == before

    def test_a_write_without_the_key_is_stored_as_before(
        self, temp_registry: StoreRegistry
    ) -> None:
        with as_http(MUTATE):
            save_memory(content=NEW, doc_id="doc-fresh", metadata={"title": "t"})
        stored = temp_registry.knowledge.document_store.get("doc-fresh")
        assert stored is not None
        assert stored["metadata"]["title"] == "t"
        assert KEY not in stored["metadata"]


class TestSaveKnowledge:
    def test_its_evidence_document_carries_no_record(
        self, temp_registry: StoreRegistry
    ) -> None:
        """No metadata door: a ``properties`` key lands on the node only."""
        with as_http(MUTATE):
            save_knowledge(
                name="demo-service",
                content=NEW,
                properties={KEY: FORGED},
            )
        documents = temp_registry.knowledge.document_store
        rows = [
            documents.get(d["doc_id"])
            for d in documents.list_documents(limit=50)
            if d["doc_id"] not in ("doc-old", "doc-captured")
        ]
        assert rows, "save_knowledge wrote no evidence document"
        for row in rows:
            assert row is not None
            assert KEY not in (row.get("metadata") or {})


def _ingest(metadata: Any, doc_id: str) -> dict[str, Any]:
    return {"evidence": {"doc_id": doc_id, "content": NEW, "metadata": metadata}}


class TestExecuteMutation:
    @pytest.mark.parametrize("value", [FORGED, SWEEP_RECORD, None], ids=str)
    @pytest.mark.parametrize("doc_id", ["doc-fresh", "doc-old"])
    def test_a_new_record_is_refused_and_nothing_is_written(
        self, temp_registry: StoreRegistry, value: Any, doc_id: str
    ) -> None:
        before = _footprint(temp_registry, "doc-fresh", "doc-old")
        with as_http(MUTATE), pytest.raises(MCPError) as err:
            execute_mutation(
                operation="evidence.ingest", args=_ingest({KEY: value}, doc_id)
            )
        assert err.value.error.code == INVALID_PARAMS
        assert "metadata.domain_resolution may not be set" in err.value.error.message
        assert err.value.error.data == {
            "field": f"args.evidence.metadata.{KEY}",
            "operation": "evidence.ingest",
        }
        assert _footprint(temp_registry, "doc-fresh", "doc-old") == before

    def test_a_changed_record_is_refused(self, temp_registry: StoreRegistry) -> None:
        before = _footprint(temp_registry, "doc-captured")
        with as_http(MUTATE), pytest.raises(MCPError):
            execute_mutation(
                operation="evidence.ingest",
                args=_ingest({"title": "Cap", KEY: FORGED}, "doc-captured"),
            )
        assert _footprint(temp_registry, "doc-captured") == before

    def test_a_round_tripped_record_is_accepted_and_kept(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The precedent's restore form: the stored bag sent back keeps working."""
        with as_http(MUTATE):
            out = json.loads(
                execute_mutation(
                    operation="evidence.ingest",
                    args=_ingest({"title": "Cap", KEY: SWEEP_RECORD}, "doc-captured"),
                )
            )
        assert out["status"] == "success", out
        stored = temp_registry.knowledge.document_store.get("doc-captured")
        assert stored is not None
        assert stored["metadata"][KEY] == SWEEP_RECORD
