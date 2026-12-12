"""``live_document_by_hash``: exact-text dedup that never lands on an archived row.

#1389: ``get_by_hash`` has no lifecycle filter, so a dedup decision taken on
its answer could land on an archived document, which retrieval never serves.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import Any

import pytest

from trellis.core.hashing import content_hash
from trellis.retrieve.lifecycle import live_document_by_hash
from trellis.schemas.classification import LIFECYCLE_KEY
from trellis.stores.sqlite.document import SQLiteDocumentStore

TEXT = "an invented note about rotating the build cache every sixth day"
CHASH = content_hash(TEXT)
ARCHIVED = {LIFECYCLE_KEY: {"state": "archived", "reason": "test"}}


@pytest.fixture
def store(tmp_path: Path) -> SQLiteDocumentStore:
    return SQLiteDocumentStore(tmp_path / "docs.db")


class _OldPluginStore:
    """A plugin store whose ``get_by_hash`` predates ``exclude_ids``."""

    def __init__(self, inner: SQLiteDocumentStore) -> None:
        self._inner = inner
        self.calls = 0

    def get_by_hash(self, content_hash: str) -> dict[str, Any] | None:
        self.calls += 1
        return self._inner.get_by_hash(content_hash)


class _CountingStore:
    """Records each ``get_by_hash`` call's ``exclude_ids``."""

    def __init__(self, inner: SQLiteDocumentStore) -> None:
        self._inner = inner
        self.excludes: list[list[str] | None] = []

    def get_by_hash(
        self, content_hash: str, **kwargs: Collection[str]
    ) -> dict[str, Any] | None:
        exclude = kwargs.get("exclude_ids")
        self.excludes.append(None if exclude is None else list(exclude))
        return self._inner.get_by_hash(content_hash, **kwargs)


class TestLiveDocumentByHash:
    def test_no_holder_is_none(self, store: SQLiteDocumentStore) -> None:
        assert live_document_by_hash(store, CHASH) is None

    def test_a_live_holder_is_returned(self, store: SQLiteDocumentStore) -> None:
        store.put("doc-live", TEXT)
        found = live_document_by_hash(store, CHASH)
        assert found is not None
        assert found["doc_id"] == "doc-live"

    def test_an_archived_only_holder_is_none(self, store: SQLiteDocumentStore) -> None:
        store.put("doc-arch", TEXT, ARCHIVED)
        assert store.get_by_hash(CHASH) is not None
        assert live_document_by_hash(store, CHASH) is None

    @pytest.mark.parametrize("archived_first", [True, False])
    def test_a_live_holder_wins_in_either_insertion_order(
        self, store: SQLiteDocumentStore, *, archived_first: bool
    ) -> None:
        if archived_first:
            store.put("doc-arch", TEXT, ARCHIVED)
            store.put("doc-live", TEXT)
        else:
            store.put("doc-live", TEXT)
            store.put("doc-arch", TEXT, ARCHIVED)
        found = live_document_by_hash(store, CHASH)
        assert found is not None
        assert found["doc_id"] == "doc-live"

    def test_steps_past_several_archived_holders(
        self, store: SQLiteDocumentStore
    ) -> None:
        for i in range(3):
            store.put(f"doc-arch-{i}", TEXT, ARCHIVED)
        store.put("doc-live", TEXT)
        counting = _CountingStore(store)
        found = live_document_by_hash(counting, CHASH)  # type: ignore[arg-type]
        assert found is not None
        assert found["doc_id"] == "doc-live"
        # The first lookup passes no exclude_ids at all; each later one
        # names every archived holder seen so far.
        assert counting.excludes == [
            None,
            ["doc-arch-0"],
            ["doc-arch-0", "doc-arch-1"],
            ["doc-arch-0", "doc-arch-1", "doc-arch-2"],
        ]

    def test_the_walk_has_no_bound(self, store: SQLiteDocumentStore) -> None:
        """Round 1 of #1390: a bound stranded the newer live holder.

        Archived holders are older than the live one and ``get_by_hash``
        answers the oldest first, so a walk that stopped after N archived
        rows never reached the live row and every save stored a duplicate.
        """
        for i in range(20):
            store.put(f"doc-arch-{i:02d}", TEXT, ARCHIVED)
        store.put("doc-live", TEXT)
        counting = _CountingStore(store)
        found = live_document_by_hash(counting, CHASH)  # type: ignore[arg-type]
        assert found is not None
        assert found["doc_id"] == "doc-live"
        assert len(counting.excludes) == 21

    def test_a_store_ignoring_exclude_ids_ends_the_walk(
        self, store: SQLiteDocumentStore
    ) -> None:
        """No bound means termination rests on ``exclude_ids`` being honoured.

        A store that keeps answering an excluded id would loop forever; the
        walk stops at the first repeat and reads it as no live holder.
        """
        store.put("doc-arch", TEXT, ARCHIVED)
        store.put("doc-live", TEXT)

        class _Deaf:
            def __init__(self) -> None:
                self.calls = 0

            def get_by_hash(
                self, content_hash: str, *, exclude_ids: Collection[str] = ()
            ) -> dict[str, Any] | None:
                self.calls += 1
                return store.get_by_hash(content_hash)

        deaf = _Deaf()
        assert live_document_by_hash(deaf, CHASH) is None  # type: ignore[arg-type]
        assert deaf.calls == 2

    def test_a_malformed_lifecycle_record_reads_as_live(
        self, store: SQLiteDocumentStore
    ) -> None:
        """The collect seam's rule: a bad record never hides an item."""
        store.put("doc-odd", TEXT, {LIFECYCLE_KEY: "archived"})
        found = live_document_by_hash(store, CHASH)
        assert found is not None
        assert found["doc_id"] == "doc-odd"


class TestAnOldPluginStore:
    """``exclude_ids`` is passed only when non-empty, as in #1378."""

    def test_a_live_holder_still_dedups(self, store: SQLiteDocumentStore) -> None:
        store.put("doc-live", TEXT)
        old = _OldPluginStore(store)
        found = live_document_by_hash(old, CHASH)  # type: ignore[arg-type]
        assert found is not None
        assert found["doc_id"] == "doc-live"
        assert old.calls == 1

    def test_no_holder_still_reads_as_absent(self, store: SQLiteDocumentStore) -> None:
        old = _OldPluginStore(store)
        assert live_document_by_hash(old, CHASH) is None  # type: ignore[arg-type]
        assert old.calls == 1
