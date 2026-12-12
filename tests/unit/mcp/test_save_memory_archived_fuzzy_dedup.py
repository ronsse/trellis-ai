"""``save_memory``'s fuzzy (MinHash) dedup ignores archived documents (#1391).

The index is in-process and only this process adds to it, while an archive
runs from the CLI in another process. So a long-lived server kept matching a
row after it was archived: a re-save answered ``Fuzzy duplicate``, stored
nothing, and the memory was never served. Unlike the stage-1 tests, nothing
here resets the index between saves: that reset is what hid the defect.
"""

from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.exceptions import MCPError

import trellis.mcp.server as server_mod
import trellis.mcp.tools.memory as memory_tools_mod
import trellis.mcp.wiring as wiring_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.classify.dedup.minhash import MinHashIndex
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.lifecycle import is_archived
from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)
get_context = unwrap_tool(server_mod.get_context)

# Invented near-duplicates: each pair clears the 0.85 MinHash threshold and
# none is byte-identical to another, so stage 1 never answers for them.
_TEXT = (
    "invented runbook note: the staging object bucket rotates its access "
    "keys every ninety days and the rotation job pages the storage rota"
)
_NEAR = _TEXT.replace("ninety days", "ninety-one days")
_NEAR_B = _TEXT.replace("ninety days", "ninety-two days")
_INTENT = "staging object bucket access keys rotation"


def _doc_id(reply: str) -> str:
    return reply.splitlines()[0].rsplit(":", 1)[-1].strip()


def _archive(reg: StoreRegistry, doc_id: str) -> None:
    """Archive one document the way ``trellis curate archive`` does."""
    result = build_curate_executor(reg, clearance="restricted").execute(
        Command(
            operation=Operation.RETENTION_ARCHIVE,
            args={"doc_id": doc_id, "reason": "withdrawn"},
            target_id=doc_id,
            target_type="document",
            requested_by="test:archive",
        )
    )
    assert result.status is CommandStatus.SUCCESS, result.message


def _index(reg: StoreRegistry) -> MinHashIndex:
    index = wiring_mod._get_minhash_index(reg)
    assert isinstance(index, MinHashIndex)
    return index


def _indexed(reg: StoreRegistry, doc_id: str) -> bool:
    return doc_id in _index(reg)._signatures


@pytest.fixture(params=["deterministic", "reconcile"])
def tier(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """Both write tiers, as the stage-1 tests run them.

    The reconcile tier hands a near-match to a judge instead of dropping the
    save; with no model it stores the memory as a fallback ADD.
    """
    if request.param == "reconcile":
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        monkeypatch.setattr(
            memory_tools_mod, "_build_llm_client", lambda _registry, _consumer: None
        )
    return str(request.param)


class TestLongLivedServer:
    """Save, archive through the governed path, re-save: one process."""

    @pytest.mark.parametrize("resave", [_NEAR, _TEXT], ids=["near", "identical"])
    def test_a_resave_after_archive_is_stored_and_served(
        self, temp_registry: StoreRegistry, tier: str, resave: str
    ) -> None:
        first = _doc_id(save_memory(_TEXT))
        assert _indexed(temp_registry, first)
        _archive(temp_registry, first)

        reply = save_memory(resave)

        assert reply.startswith("Memory saved:"), reply
        new = _doc_id(reply)
        assert new != first
        stored = temp_registry.knowledge.document_store.get(new)
        assert stored is not None
        assert not is_archived(stored["metadata"])
        pack = get_context(_INTENT)
        assert f"`{new}`" in pack
        assert first not in pack

    def test_the_archived_match_is_evicted(self, temp_registry: StoreRegistry) -> None:
        first = _doc_id(save_memory(_TEXT))
        _archive(temp_registry, first)

        new = _doc_id(save_memory(_NEAR))

        assert not _indexed(temp_registry, first)
        assert _indexed(temp_registry, new)


class TestArchivedAndLiveCandidates:
    def test_the_live_candidate_wins_over_a_better_archived_one(
        self, temp_registry: StoreRegistry
    ) -> None:
        store = temp_registry.knowledge.document_store
        index = _index(temp_registry)
        # The archived row is the best match (identical text, similarity 1.0),
        # the live one is second.
        store.put("doc-arch", _NEAR)
        index.add("doc-arch", _NEAR)
        _archive(temp_registry, "doc-arch")
        store.put("doc-live", _TEXT)
        index.add("doc-live", _TEXT)
        ranked = [doc_id for doc_id, _ in index.query(_NEAR)]
        assert ranked == ["doc-arch", "doc-live"]

        reply = save_memory(_NEAR)

        assert reply.startswith("Fuzzy duplicate"), reply
        assert _doc_id(reply) == "doc-live"
        assert store.count() == 2
        assert not _indexed(temp_registry, "doc-arch")


class TestDeletedMatch:
    def test_a_deleted_match_is_no_match(self, temp_registry: StoreRegistry) -> None:
        store = temp_registry.knowledge.document_store
        first = _doc_id(save_memory(_TEXT))
        assert store.delete(first)

        reply = save_memory(_NEAR)

        assert reply.startswith("Memory saved:"), reply
        assert _doc_id(reply) != first
        assert not _indexed(temp_registry, first)


class TestLiveNearDuplicate:
    def test_a_live_near_duplicate_dedups_as_before(
        self, temp_registry: StoreRegistry
    ) -> None:
        first = _doc_id(save_memory(_TEXT))

        reply = save_memory(_NEAR)

        assert reply.startswith("Fuzzy duplicate (similarity "), reply
        assert _doc_id(reply) == first
        assert temp_registry.knowledge.document_store.count() == 1
        assert _indexed(temp_registry, first)

    def test_two_live_near_duplicates_answer_with_the_best(
        self, temp_registry: StoreRegistry
    ) -> None:
        store = temp_registry.knowledge.document_store
        index = _index(temp_registry)
        store.put("doc-a", _NEAR)
        index.add("doc-a", _NEAR)
        store.put("doc-b", _NEAR_B)
        index.add("doc-b", _NEAR_B)
        best = index.query(_NEAR)[0][0]

        reply = save_memory(_NEAR.replace("access keys", "access  keys"))

        assert _doc_id(reply) == best


class TestLifecycleReadFailure:
    """A store error on the match read fails the save, as stage 1's does."""

    def test_a_failing_read_raises_rather_than_storing(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = temp_registry.knowledge.document_store
        first = _doc_id(save_memory(_TEXT))
        real_get = store.get

        def _get(doc_id: str, *args: Any, **kwargs: Any) -> Any:
            if doc_id == first:
                msg = "invented store outage"
                raise RuntimeError(msg)
            return real_get(doc_id, *args, **kwargs)

        monkeypatch.setattr(store, "get", _get)

        with pytest.raises(MCPError, match="fuzzy dedup query failed"):
            save_memory(_NEAR)
        assert store.count() == 1
        assert _indexed(temp_registry, first)


class TestSeedWalk:
    def test_archived_rows_are_not_seeded(self, temp_registry: StoreRegistry) -> None:
        store = temp_registry.knowledge.document_store
        store.put("doc-arch", _TEXT)
        _archive(temp_registry, "doc-arch")
        store.put("doc-live", _NEAR_B)
        index = MinHashIndex()

        rows_read = wiring_mod._seed_minhash_index(index, store, max_docs=100)

        assert rows_read == 2
        assert "doc-arch" not in index._signatures
        assert "doc-live" in index._signatures
