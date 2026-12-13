"""The reconcile tier and the seed walk ignore archived MinHash matches (#1396).

#1395 made the deterministic stage 2 skip archived and deleted near-matches.
The reconcile tier (``TRELLIS_ENABLE_RECONCILE_ON_WRITE``) read only the top
match, so an archived one reached the label check, which refused the save,
and the judge, while a live lower-ranked match was never judged. The seed
walk's empty-index warning read an all-archived store as the #402 defect.
"""

from __future__ import annotations

from typing import Any

import pytest
from mcp.shared.exceptions import MCPError

import trellis.mcp.auth as auth_mod
import trellis.mcp.server as server_mod
import trellis.mcp.tools.memory as memory_tools_mod
import trellis.mcp.wiring as wiring_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.classify.dedup.minhash import MinHashIndex
from trellis.core.error_sanitize import SUPPRESSED_MARKER
from trellis.core.write_config import MINHASH_SEED_MAX_DOCS_ENV
from trellis.mcp.reconcile import (
    ReconcileCandidate,
    ReconcileDecision,
    ReconcileOutcome,
    mark_document_superseded,
)
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.lifecycle import is_archived
from trellis.schemas.classification import lifecycle_state_of, sensitivity_of
from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(server_mod.save_memory)

# Invented near-duplicates: each pair clears the 0.85 MinHash threshold and
# none is byte-identical to another, so stage 1 never answers for them.
_TEXT = (
    "invented runbook note: the staging object bucket rotates its access "
    "keys every ninety days and the rotation job pages the storage rota"
)
_NEAR = _TEXT.replace("ninety days", "ninety-one days")
_NEAR_B = _TEXT.replace("ninety days", "ninety-two days")
#: Invented, SQL-shaped driver text: what a store error must not leak.
_DRIVER_TEXT = "SELECT content FROM documents WHERE doc_id = 'invented-x'"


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


class _JudgeSpy:
    """Stands in for ``judge_reconcile`` and records each candidate it sees."""

    def __init__(self) -> None:
        self.candidates: list[ReconcileCandidate] = []

    def __call__(
        self, _client: Any, *, candidate: ReconcileCandidate, **_kw: Any
    ) -> ReconcileOutcome:
        self.candidates.append(candidate)
        return ReconcileOutcome(
            decision=ReconcileDecision.ADD, confidence=0.9, model_id="invented-judge"
        )


@pytest.fixture
def judge(monkeypatch: pytest.MonkeyPatch) -> _JudgeSpy:
    """The reconcile tier on, a client that builds, and a recording judge."""
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    monkeypatch.setattr(
        memory_tools_mod, "_build_llm_client", lambda _registry, _consumer: object()
    )
    spy = _JudgeSpy()
    monkeypatch.setattr(memory_tools_mod, "judge_reconcile", spy)
    return spy


class TestReconcileTier:
    def test_the_issue_repro_stores_rather_than_refusing(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A restricted caller re-saves an archived text at a higher label."""
        # Enforcement off reads as the trusted-local ``restricted`` clearance;
        # the autouse auth fixture restores it.
        auth_mod.set_auth_enforced(enforced=False)
        assert server_mod.current_clearance() == "restricted"
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        monkeypatch.setattr(
            memory_tools_mod, "_build_llm_client", lambda _registry, _consumer: None
        )
        first = _doc_id(save_memory(_TEXT, sensitivity="internal"))
        _archive(temp_registry, first)

        reply = save_memory(_NEAR, sensitivity="confidential")

        assert reply.startswith("Memory saved:"), reply
        new = _doc_id(reply)
        assert new != first
        stored = temp_registry.knowledge.document_store.get(new)
        assert stored is not None
        assert not is_archived(stored["metadata"])
        assert sensitivity_of(stored["metadata"]) == "confidential"
        assert not _indexed(temp_registry, first)

    def test_the_judge_sees_the_live_candidate_behind_an_archived_one(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        store = temp_registry.knowledge.document_store
        index = _index(temp_registry)
        # The archived row is the best match (identical text), the live one
        # is second.
        store.put("doc-arch", _NEAR)
        index.add("doc-arch", _NEAR)
        _archive(temp_registry, "doc-arch")
        store.put("doc-live", _TEXT)
        index.add("doc-live", _TEXT)
        assert [d for d, _ in index.query(_NEAR)] == ["doc-arch", "doc-live"]

        reply = save_memory(_NEAR)

        assert reply.startswith("Memory saved:"), reply
        assert [c.doc_id for c in judge.candidates] == ["doc-live"]
        assert judge.candidates[0].content == _TEXT
        assert not _indexed(temp_registry, "doc-arch")

    def test_archived_only_candidates_store_without_a_judge_call(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        first = _doc_id(save_memory(_TEXT))
        second = _doc_id(save_memory(_NEAR_B))
        assert judge.candidates  # the live pair was judged
        judge.candidates.clear()
        _archive(temp_registry, first)
        _archive(temp_registry, second)

        reply = save_memory(_NEAR)

        assert judge.candidates == []
        assert reply.startswith("Memory saved:"), reply
        new = _doc_id(reply)
        assert new not in (first, second)
        stored = temp_registry.knowledge.document_store.get(new)
        assert stored is not None
        assert not is_archived(stored["metadata"])

    def test_a_deleted_candidate_is_skipped_too(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        store = temp_registry.knowledge.document_store
        first = _doc_id(save_memory(_TEXT))
        assert store.delete(first)

        reply = save_memory(_NEAR)

        assert judge.candidates == []
        assert reply.startswith("Memory saved:"), reply
        assert not _indexed(temp_registry, first)

    def test_a_store_error_on_the_candidate_read_fails_the_save(
        self,
        temp_registry: StoreRegistry,
        judge: _JudgeSpy,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        store = temp_registry.knowledge.document_store
        first = _doc_id(save_memory(_TEXT))
        real_get = store.get

        def _get(doc_id: str, *args: Any, **kwargs: Any) -> Any:
            if doc_id == first:
                raise RuntimeError(_DRIVER_TEXT)
            return real_get(doc_id, *args, **kwargs)

        monkeypatch.setattr(store, "get", _get)

        with pytest.raises(MCPError) as info:
            save_memory(_NEAR)
        msg = info.value.error.message
        assert msg.startswith("fuzzy dedup query failed"), msg
        # The driver's text never reaches the caller, as at stage 2.
        assert SUPPRESSED_MARKER in msg
        assert "SELECT" not in msg
        assert "invented-x" not in msg
        assert info.value.error.data == {"stage": "minhash_find"}
        assert judge.candidates == []
        assert store.count() == 1
        assert _indexed(temp_registry, first)


class TestSupersededMatchIsLive:
    def test_a_superseded_match_still_fuzzy_dedups(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Superseded is a lifecycle state, not a withdrawal: stage 2 keeps it."""
        store = temp_registry.knowledge.document_store
        old = _doc_id(save_memory(_TEXT))
        store.put("doc-successor", "an invented, unrelated successor note")
        assert (
            mark_document_superseded(
                store, old_doc_id=old, new_doc_id="doc-successor", vector_store=None
            )
            is None
        )
        superseded = store.get(old)
        assert superseded is not None
        assert lifecycle_state_of(superseded["metadata"]) == "superseded"

        reply = save_memory(_NEAR)

        assert reply.startswith("Fuzzy duplicate"), reply
        assert _doc_id(reply) == old
        assert _indexed(temp_registry, old)


def _supersede(store: Any, old: str) -> None:
    store.put("doc-successor", "an invented, unrelated successor note")
    assert (
        mark_document_superseded(
            store, old_doc_id=old, new_doc_id="doc-successor", vector_store=None
        )
        is None
    )
    row = store.get(old)
    assert row is not None
    assert lifecycle_state_of(row["metadata"]) == "superseded"


#: Against ``_NEAR`` this ranks above ``_TEXT``; neither is byte-identical to it.
_NEAR_SUPERSEDED = _NEAR.replace("rota", "rota.")


class TestReconcileGatherSkipsNonCurrent:
    """The judge is shown the best ``current`` match (#1402 item 2).

    Phase C downgrades any verdict against a non-``current`` candidate to an
    ADD, so judging a superseded top match spent the call and left a live
    lower-ranked match unjudged. The gather skips it without evicting it.
    """

    def _seed(self, reg: StoreRegistry) -> None:
        store = reg.knowledge.document_store
        index = _index(reg)
        store.put("doc-sup", _NEAR_SUPERSEDED)
        index.add("doc-sup", _NEAR_SUPERSEDED)
        _supersede(store, "doc-sup")
        store.put("doc-cur", _TEXT)
        index.add("doc-cur", _TEXT)
        assert [d for d, _ in index.query(_NEAR)][:2] == ["doc-sup", "doc-cur"]

    def test_the_judge_gets_the_lower_ranked_current_match(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        self._seed(temp_registry)

        reply = save_memory(_NEAR)

        assert reply.startswith("Memory saved:"), reply
        assert [c.doc_id for c in judge.candidates] == ["doc-cur"]
        assert judge.candidates[0].content == _TEXT
        # Skipped, not evicted: stage 2 still needs to see it.
        assert _indexed(temp_registry, "doc-sup")

    def test_a_superseded_only_match_is_stored_without_a_judge_call(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        store = temp_registry.knowledge.document_store
        old = _doc_id(save_memory(_TEXT))
        judge.candidates.clear()
        _supersede(store, old)

        reply = save_memory(_NEAR)

        assert judge.candidates == []
        assert reply.startswith("Memory saved:"), reply
        assert _doc_id(reply) != old
        assert _indexed(temp_registry, old)

    def test_stage_two_still_dedups_against_the_skipped_superseded_row(
        self,
        temp_registry: StoreRegistry,
        judge: _JudgeSpy,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """After the reconcile tier skips it, the deterministic tier still sees it."""
        self._seed(temp_registry)
        save_memory(_NEAR)
        assert [c.doc_id for c in judge.candidates] == ["doc-cur"]
        monkeypatch.delenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE")
        query = _NEAR_SUPERSEDED.replace("storage rota", "storage  rota")

        reply = save_memory(query)

        assert reply.startswith("Fuzzy duplicate"), reply
        assert _doc_id(reply) == "doc-sup"


class TestReconcileLabelCheckFollowsTheGatheredCandidate:
    """The label refusal runs on the candidate the judge would see (#1402).

    A labelled save that a lower-labelled near-match would swallow is refused
    before the judge, because a NOOP verdict would leave the content served
    at the old label. Since the gather passes over non-``current`` rows, the
    check runs on the best ``current`` match, not on the top-ranked row.
    """

    @pytest.fixture(autouse=True)
    def _restricted_caller(self) -> None:
        # Enforcement off reads as the trusted-local ``restricted`` clearance,
        # so every label below is writable and readable; the autouse auth
        # fixture restores it.
        auth_mod.set_auth_enforced(enforced=False)
        assert server_mod.current_clearance() == "restricted"

    def _seed(
        self, reg: StoreRegistry, judge: _JudgeSpy, *, sup: str, cur: str
    ) -> tuple[str, str]:
        """A superseded row labelled ``sup`` ranked above a current one at ``cur``."""
        store = reg.knowledge.document_store
        sup_id = _doc_id(save_memory(_NEAR_SUPERSEDED, sensitivity=sup))
        cur_id = _doc_id(save_memory(_TEXT, sensitivity=cur))
        assert sup_id != cur_id
        _supersede(store, sup_id)
        assert [d for d, _ in _index(reg).query(_NEAR)][:2] == [sup_id, cur_id]
        judge.candidates.clear()
        return sup_id, cur_id

    def _assert_refused(self, reg: StoreRegistry, judge: _JudgeSpy) -> None:
        store = reg.knowledge.document_store
        before = store.count()
        with pytest.raises(MCPError) as info:
            save_memory(_NEAR, sensitivity="confidential")
        assert "lower sensitivity" in info.value.error.message
        assert info.value.error.data == {"field": "sensitivity"}
        assert judge.candidates == []
        assert store.count() == before

    def test_a_lower_labelled_current_match_behind_a_superseded_top_refuses(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        """Effect (a): the top row is at the requested label, the current one below."""
        self._seed(temp_registry, judge, sup="confidential", cur="internal")

        self._assert_refused(temp_registry, judge)

    def test_lower_labelled_superseded_only_matches_store_unjudged(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        """Effect (b): no ``current`` match, so nothing is checked or judged."""
        store = temp_registry.knowledge.document_store
        old = _doc_id(save_memory(_TEXT, sensitivity="internal"))
        _supersede(store, old)
        before = store.get(old)
        assert before is not None
        judge.candidates.clear()

        reply = save_memory(_NEAR, sensitivity="confidential")

        assert reply.startswith("Memory saved:"), reply
        new = _doc_id(reply)
        assert new != old
        assert judge.candidates == []
        stored = store.get(new)
        assert stored is not None
        assert sensitivity_of(stored["metadata"]) == "confidential"
        after = store.get(old)
        assert after is not None
        assert after["content"] == before["content"]
        assert after["metadata"] == before["metadata"]
        assert sensitivity_of(after["metadata"]) == "internal"

    def test_a_lower_labelled_current_top_match_refuses(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        """Control: the shape main refused already."""
        save_memory(_TEXT, sensitivity="internal")
        judge.candidates.clear()

        self._assert_refused(temp_registry, judge)

    def test_a_same_labelled_current_top_match_is_judged(
        self, temp_registry: StoreRegistry, judge: _JudgeSpy
    ) -> None:
        """Control: a match at the requested label reaches the judge.

        ``internal``, because the egress gate withholds a ``confidential``
        pair from a non-local judge, which would also leave the spy empty.
        """
        cur = _doc_id(save_memory(_TEXT, sensitivity="internal"))
        judge.candidates.clear()

        reply = save_memory(_NEAR, sensitivity="internal")

        assert reply.startswith("Memory saved:"), reply
        assert [c.doc_id for c in judge.candidates] == [cur]


class _ListingStore:
    """A document listing in a fixed, tie-free ``created_at DESC`` order."""

    def __init__(self, rows: list[dict[str, Any]]) -> None:
        self._rows = rows

    def list_documents(
        self, *, limit: int, offset: int, include_chunks: bool
    ) -> list[dict[str, Any]]:
        assert include_chunks is False
        return self._rows[offset : offset + limit]


_ARCHIVED = {"lifecycle": {"state": "archived"}}


class TestSeedWalkPages:
    def test_a_full_newest_page_of_archived_rows_still_counts_as_fresh(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Counted as fresh, the archived page does not end the walk as stalled."""
        monkeypatch.setattr(wiring_mod, "_MINHASH_SEED_PAGE_SIZE", 2)
        warnings: list[str] = []
        monkeypatch.setattr(
            wiring_mod.logger, "warning", lambda event, **_kw: warnings.append(event)
        )
        store = _ListingStore(
            [
                {"doc_id": "arch-1", "content": _NEAR, "metadata": _ARCHIVED},
                {"doc_id": "arch-2", "content": _NEAR_B, "metadata": _ARCHIVED},
                {"doc_id": "live-1", "content": _TEXT, "metadata": {}},
                {"doc_id": "live-2", "content": "an invented, unrelated live note"},
            ]
        )
        index = MinHashIndex()
        tally = wiring_mod.SeedTally()

        rows_read = wiring_mod._seed_minhash_index(
            index, store, max_docs=100, tally=tally
        )

        assert rows_read == 4
        assert set(index._signatures) == {"live-1", "live-2"}
        assert (tally.live, tally.archived) == (2, 2)
        assert "minhash_seed_walk_stalled" not in warnings


@pytest.fixture
def _fresh_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wiring_mod, "_minhash_index", None)


@pytest.mark.usefixtures("_fresh_index")
class TestSeedWarning:
    def _record(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> list[tuple[str, str, dict[str, Any]]]:
        recorded: list[tuple[str, str, dict[str, Any]]] = []
        for level in ("warning", "info"):
            monkeypatch.setattr(
                wiring_mod.logger,
                level,
                lambda event, _level=level, **kw: recorded.append((_level, event, kw)),
            )
        return recorded

    def test_an_all_archived_store_is_not_reported_as_an_empty_seed(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        store = temp_registry.knowledge.document_store
        store.put("doc-a", _TEXT)
        store.put("doc-b", "an invented, unrelated note about rota handover")
        _archive(temp_registry, "doc-a")
        _archive(temp_registry, "doc-b")
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        recorded = self._record(monkeypatch)

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_empty" not in events
        (fields,) = [
            kw
            for level, event, kw in recorded
            if event == "minhash_index_seed_all_archived"
        ]
        assert [
            level
            for level, event, _kw in recorded
            if event == "minhash_index_seed_all_archived"
        ] == ["info"]
        assert fields["archived_rows"] == 2
        assert fields["rows_read"] == 2

    def test_a_genuinely_empty_seed_still_warns(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Live rows below the entropy filter: seeding ran and indexed nothing."""
        store = temp_registry.knowledge.document_store
        store.put("tiny-a", "ab")
        store.put("tiny-b", "cd")
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        recorded = self._record(monkeypatch)

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_empty" in events
        assert "minhash_index_seed_all_archived" not in events

    def test_live_rows_past_the_bound_still_warn(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A bound that read only archived rows has not seen the live ones."""
        store = temp_registry.knowledge.document_store
        # Older live rows first, newer archived rows after: the newest-first
        # walk, bounded at two, reads only the archived pair.
        store.put("live-old-1", _TEXT)
        store.put("live-old-2", "an invented, unrelated note about rota handover")
        store.put("arch-new-1", _NEAR_B)
        store.put("arch-new-2", "an invented, unrelated archived note, again")
        _archive(temp_registry, "arch-new-1")
        _archive(temp_registry, "arch-new-2")
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "2")
        recorded = self._record(monkeypatch)

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        # Two live rows exist and were never read: fuzzy dedup covers none
        # of the corpus, which is what the warning exists to say.
        (fields,) = [
            kw
            for level, event, kw in recorded
            if (level, event) == ("warning", "minhash_index_seed_empty")
        ]
        assert fields["archived_rows"] == 2
        assert fields["stored_documents"] == 4
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_all_archived" not in events

    def test_a_bound_one_row_short_of_the_store_still_warns(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1402 item 3: the walk saw every row but one, and that one is live.

        Stored 3, bound 2: the newest-first walk reads the two archived rows
        and stops before the oldest, live one. It pins the comparison at the
        edge, ``archived == stored - 1``, where ``archived + 1 >= stored``
        would read the store as all archived.
        """
        store = temp_registry.knowledge.document_store
        store.put("live-old", _TEXT)
        store.put("arch-new-1", _NEAR_B)
        store.put("arch-new-2", "an invented, unrelated archived note, again")
        _archive(temp_registry, "arch-new-1")
        _archive(temp_registry, "arch-new-2")
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "2")
        recorded = self._record(monkeypatch)

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        (fields,) = [
            kw
            for level, event, kw in recorded
            if (level, event) == ("warning", "minhash_index_seed_empty")
        ]
        assert fields["archived_rows"] == 2
        assert fields["rows_read"] == 2
        assert fields["stored_documents"] == 3
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_all_archived" not in events

    def test_overlapping_pages_that_skip_a_live_row_still_warn(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#1402 item 4: the distinct tally decides, never ``rows_read``.

        Offset paging over a tie-prone order can repeat a row and skip
        another. Here the second page repeats an archived row and the live
        row is never listed: three rows read against three stored, but only
        two distinct, both archived. ``rows_read >= stored`` would call that
        store all archived while a live row went unindexed.
        """
        store = temp_registry.knowledge.document_store
        store.put("live-1", _TEXT)
        store.put("arch-1", _NEAR_B)
        store.put("arch-2", "an invented, unrelated archived note, again")
        _archive(temp_registry, "arch-1")
        _archive(temp_registry, "arch-2")
        listing = [store.get("arch-1"), store.get("arch-2"), store.get("arch-2")]
        assert all(row is not None for row in listing)
        monkeypatch.setattr(wiring_mod, "_MINHASH_SEED_PAGE_SIZE", 2)
        monkeypatch.setattr(
            store,
            "list_documents",
            lambda *, limit, offset, include_chunks: listing[offset : offset + limit],
        )
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        recorded = self._record(monkeypatch)

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        (fields,) = [
            kw
            for level, event, kw in recorded
            if (level, event) == ("warning", "minhash_index_seed_empty")
        ]
        assert fields["rows_read"] == 3
        assert fields["archived_rows"] == 2
        assert fields["stored_documents"] == 3
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_all_archived" not in events

    def test_the_402_shape_listing_reads_nothing_still_warns(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Seeding ran, the listing returned nothing, and the store has rows."""
        store = temp_registry.knowledge.document_store
        store.put("doc-a", _TEXT)
        store.put("doc-b", "an invented, unrelated note about rota handover")
        monkeypatch.setattr(store, "list_documents", lambda **_kw: [])
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        recorded = self._record(monkeypatch)

        server_mod._get_minhash_index(temp_registry)

        assert ("warning", "minhash_index_seed_empty") in [
            (level, event) for level, event, _kw in recorded
        ], recorded
        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_all_archived" not in events

    def test_an_empty_store_says_nothing_about_archived_rows(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No rows at all is a fresh install, not an all-archived store."""
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        recorded = self._record(monkeypatch)

        server_mod._get_minhash_index(temp_registry)

        events = [event for _level, event, _kw in recorded]
        assert "minhash_index_seed_all_archived" not in events
        assert "minhash_index_seed_empty" not in events
