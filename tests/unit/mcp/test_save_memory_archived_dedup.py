"""``save_memory``'s exact-text dedup ignores archived documents (#1389).

Before the fix an archived-only holder of the text answered "Memory already
exists: <archived id>" and stored nothing, so ``get_context`` never served
the memory. These drive the real tools against temp stores.

The MinHash fuzzy index is reset before the second save: unseeded (the
shipped default) it holds only rows the same process wrote, and an archive
is an operator command run in another process. A long-lived process that
wrote the row itself still has it in that index; see the PR's follow-up.
"""

from __future__ import annotations

import pytest

import trellis.mcp.server as server_mod
import trellis.mcp.tools.memory as memory_tools_mod
import trellis.mcp.wiring as wiring_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.lifecycle import is_archived
from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)
get_context = unwrap_tool(server_mod.get_context)

_TEXT = (
    "invented runbook note: the staging object bucket rotates its access "
    "keys every ninety days and the rotation job pages the storage rota"
)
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


def _later_process() -> None:
    """Forget this process's fuzzy index, as a later session would."""
    wiring_mod._minhash_index = None


def _reconcile_tier(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    monkeypatch.setattr(
        memory_tools_mod, "_build_llm_client", lambda _registry, _consumer: None
    )


@pytest.fixture(params=["deterministic", "reconcile"])
def tier(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    if request.param == "reconcile":
        _reconcile_tier(monkeypatch)
    return str(request.param)


class TestArchivedOnly:
    def test_a_new_row_is_stored_and_served(
        self, temp_registry: StoreRegistry, tier: str
    ) -> None:
        first = _doc_id(save_memory(_TEXT))
        _archive(temp_registry, first)
        _later_process()

        reply = save_memory(_TEXT)

        assert reply.startswith("Memory saved:"), reply
        new = _doc_id(reply)
        assert new != first
        stored = temp_registry.knowledge.document_store.get(new)
        assert stored is not None
        assert not is_archived(stored["metadata"])
        pack = get_context(_INTENT)
        assert f"`{new}`" in pack
        assert first not in pack


class TestManyArchivedHolders:
    """Round 1 of #1390: no bound on the walk past archived holders.

    Archived holders are older than any later live one and ``get_by_hash``
    answers the oldest first, so a walk that gave up after N archived rows
    never reached the live row and every save stored another duplicate.
    """

    def test_the_second_save_dedups_onto_the_first(
        self, temp_registry: StoreRegistry, tier: str
    ) -> None:
        store = temp_registry.knowledge.document_store
        for i in range(20):
            store.put(f"doc-arch-{i:02d}", _TEXT)
            _archive(temp_registry, f"doc-arch-{i:02d}")

        first = save_memory(_TEXT)
        assert first.startswith("Memory saved:"), first
        live = _doc_id(first)
        _later_process()

        second = save_memory(_TEXT)

        assert second == f"Memory already exists: {live}"
        assert store.count() == 21


class TestRestoringAnArchivedHolder:
    """Pins today's behaviour; a later fix has to change it on purpose.

    Save X as A, archive A, save X again as B, then restore A: two live
    rows hold X. Restore does not check for a live holder of the same
    text (``retention_handlers.py`` is not changed here). The pack serves
    one of them, B, withholding A under ``semantic_dedup``, and a later
    re-save answers with A, the oldest live holder.
    """

    def test_two_live_holders_the_pack_serves_one(
        self, temp_registry: StoreRegistry
    ) -> None:
        a = _doc_id(save_memory(_TEXT))
        _archive(temp_registry, a)
        _later_process()
        b = _doc_id(save_memory(_TEXT))
        assert b != a
        restored = build_curate_executor(temp_registry, clearance="restricted").execute(
            Command(
                operation=Operation.RETENTION_RESTORE,
                args={"item_ids": [a], "reason": "undo"},
            )
        )
        assert restored.status is CommandStatus.SUCCESS, restored.message
        store = temp_registry.knowledge.document_store
        for doc_id in (a, b):
            row = store.get(doc_id)
            assert row is not None
            assert not is_archived(row["metadata"])

        pack = get_context(_INTENT)

        assert f"`{b}`" in pack
        assert f"`{a}`" not in pack
        _later_process()
        assert save_memory(_TEXT) == f"Memory already exists: {a}"
        assert store.count() == 2


class TestArchivedAndLive:
    def test_archived_older_live_newer_dedups_onto_the_live_one(
        self, temp_registry: StoreRegistry, tier: str
    ) -> None:
        store = temp_registry.knowledge.document_store
        store.put("doc-arch", _TEXT)
        _archive(temp_registry, "doc-arch")
        store.put("doc-live", _TEXT)

        reply = save_memory(_TEXT)

        assert reply == "Memory already exists: doc-live"
        assert store.count() == 2

    def test_live_older_archived_newer_dedups_onto_the_live_one(
        self, temp_registry: StoreRegistry, tier: str
    ) -> None:
        store = temp_registry.knowledge.document_store
        store.put("doc-live", _TEXT)
        store.put("doc-arch", _TEXT)
        _archive(temp_registry, "doc-arch")

        reply = save_memory(_TEXT)

        assert reply == "Memory already exists: doc-live"
        assert store.count() == 2


class TestLiveOnly:
    def test_a_live_holder_dedups_as_before(
        self, temp_registry: StoreRegistry, tier: str
    ) -> None:
        first = _doc_id(save_memory(_TEXT))

        reply = save_memory(_TEXT)

        assert reply == f"Memory already exists: {first}"
        assert temp_registry.knowledge.document_store.count() == 1


class TestTheReconcileReverify:
    """Phase C's exact re-check under the lock takes the same live-only view."""

    def test_an_archived_exact_holder_does_not_drop_the_judged_write(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        near = _TEXT.replace("ninety days", "ninety-one days")
        near_id = _doc_id(save_memory(near))  # in the fuzzy index: a candidate
        store = temp_registry.knowledge.document_store
        store.put("doc-arch", _TEXT)  # not in the fuzzy index
        _archive(temp_registry, "doc-arch")
        _reconcile_tier(monkeypatch)

        reply = save_memory(_TEXT)

        assert reply.startswith("Memory saved"), reply
        assert _doc_id(reply) not in {near_id, "doc-arch"}


class TestTheEntitySupersessionPlan:
    """The plan predicts the evidence document ``save_knowledge`` will use."""

    def test_an_archived_holder_is_not_the_predicted_successor(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.mcp import supersession

        temp_registry.knowledge.document_store.put("doc-ev", _TEXT)
        _archive(temp_registry, "doc-ev")
        node_id = temp_registry.knowledge.graph_store.upsert_node(
            None, "concept", {"name": "n", "evidence_ref": "doc-ev"}
        )

        plan = supersession.plan_entity_supersession(
            temp_registry,
            node_id,
            content=_TEXT,
            evidence_ref=None,
            clearance="restricted",
        )

        # ensure_evidence_document writes a new document for this text, so
        # the entity does not supersede itself (before #1389 this was refused
        # with "an entity cannot supersede itself"), and the archived
        # evidence document is left as it is.
        assert isinstance(plan, supersession.EntityPlan), plan
        assert plan.t_doc == "doc-ev"
        assert plan.t_doc_skip == "it is archived"
