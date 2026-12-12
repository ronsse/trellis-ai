"""DocumentStore contract test suite — runs against every backend.

Mirrors the shape of :mod:`graph_store_contract`. This base class
defines the shared semantics that every ``DocumentStore`` backend must
honour. Backend-specific test files (``test_sqlite_document_contract``,
``test_postgres_document_contract``) subclass
:class:`DocumentStoreContractTests` and provide a ``store`` fixture.

The harness deliberately:

* Does **not** test backend-specific schema / index / FTS-tokenizer
  behaviour — those tests live in the per-backend
  ``tests/unit/stores/test_document_store.py`` (SQLite-only) and stay
  where they are. The contract suite is *additive*.
* Uses only the public ``DocumentStore`` ABC surface — no
  ``_conn`` / ``_pool`` access. If a contract assertion needs
  something the ABC doesn't expose, the ABC needs the missing
  method, not the harness.
* Tests overwrite (last-write-wins) semantics on ``put`` because both
  reference implementations use ``ON CONFLICT … DO UPDATE``. The ABC's
  prose docstring ("Store or update a document") is consistent with
  this. There is no SCD-2 / versioning contract here — by design.

Subclass shape::

    class TestSQLiteDocumentContract(DocumentStoreContractTests):
        @pytest.fixture
        def store(self, tmp_path):
            store = SQLiteDocumentStore(tmp_path / "docs.db")
            yield store
            store.close()
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import pytest

from tests.chunk_corpus import seed_chunk_favouring
from trellis.schemas.classification import LIST_FACETS

if TYPE_CHECKING:
    from trellis.stores.base.document import DocumentStore


class DocumentStoreContractTests:
    """Contract tests every ``DocumentStore`` backend must pass.

    Subclasses must provide a pytest fixture named ``store`` that
    yields a fresh, empty
    :class:`~trellis.stores.base.document.DocumentStore` instance and
    tears it down afterwards.
    """

    # ------------------------------------------------------------------
    # put / get — basic CRUD
    # ------------------------------------------------------------------

    def test_put_returns_id_when_id_omitted(self, store: DocumentStore) -> None:
        did = store.put(None, "hello world")
        assert isinstance(did, str)
        assert did

    def test_put_uses_explicit_id_when_provided(self, store: DocumentStore) -> None:
        did = store.put("explicit_id", "hello")
        assert did == "explicit_id"

    def test_get_round_trip_preserves_all_fields(self, store: DocumentStore) -> None:
        store.put("d1", "the content", {"tag": "test", "domain": "platform"})
        doc = store.get("d1")
        assert doc is not None
        assert doc["doc_id"] == "d1"
        assert doc["content"] == "the content"
        assert doc["metadata"] == {"tag": "test", "domain": "platform"}
        # Hash + timestamps are populated by the backend, not the caller.
        assert doc["content_hash"]
        assert doc["created_at"]
        assert doc["updated_at"]

    def test_get_returns_none_for_missing(self, store: DocumentStore) -> None:
        assert store.get("does_not_exist") is None

    def test_put_with_no_metadata_yields_empty_dict(self, store: DocumentStore) -> None:
        store.put("d1", "content")
        doc = store.get("d1")
        assert doc is not None
        assert doc["metadata"] == {}

    # ------------------------------------------------------------------
    # updated_at semantics — the recency-decay input
    # ------------------------------------------------------------------

    def test_put_bumps_updated_at_by_default(self, store: DocumentStore) -> None:
        """A plain re-put marks the row modified. The default must not change.

        ``updated_at`` is what ``retrieve.strategies.KeywordSearch`` feeds to
        its recency decay, so this is a retrieval-visible property, not
        bookkeeping.
        """
        store.put("d1", "v1", {"a": 1})
        first = store.get("d1")
        assert first is not None
        store.put("d1", "v2", {"a": 2})
        second = store.get("d1")
        assert second is not None
        assert str(second["updated_at"]) > str(first["updated_at"])

    def test_put_preserve_updated_at_keeps_prior_stamp(
        self, store: DocumentStore
    ) -> None:
        """``preserve_updated_at`` lets a writer attach derived metadata
        without re-ranking the document.

        Without it, a whole-corpus pass that only adds derived metadata (the
        shadow-tagging pass in ``trellis.classify.shadow``) stamps every row
        with the same fresh timestamp and flattens recency ordering across the
        entire store.
        """
        store.put("d1", "v1", {"a": 1})
        original = store.get("d1")
        assert original is not None

        store.put("d1", "v1", {"a": 1, "derived": "x"}, preserve_updated_at=True)
        after = store.get("d1")
        assert after is not None
        assert str(after["updated_at"]) == str(original["updated_at"])
        # The write still landed — this is a preserved stamp, not a no-op.
        assert after["metadata"] == {"a": 1, "derived": "x"}
        assert str(after["created_at"]) == str(original["created_at"])

    def test_preserve_updated_at_still_stamps_a_new_row(
        self, store: DocumentStore
    ) -> None:
        """On insert there is no prior stamp to preserve, so one is minted."""
        store.put("fresh", "content", {}, preserve_updated_at=True)
        doc = store.get("fresh")
        assert doc is not None
        assert doc["updated_at"]
        assert doc["created_at"]

    # ------------------------------------------------------------------
    # Idempotency / overwrite — last-write-wins on put
    # ------------------------------------------------------------------

    def test_repeated_put_same_id_overwrites_content(
        self, store: DocumentStore
    ) -> None:
        store.put("d1", "v1")
        store.put("d1", "v2")
        doc = store.get("d1")
        assert doc is not None
        assert doc["content"] == "v2"

    def test_repeated_put_same_id_overwrites_metadata(
        self, store: DocumentStore
    ) -> None:
        store.put("d1", "v1", {"a": 1})
        store.put("d1", "v1", {"b": 2})
        doc = store.get("d1")
        assert doc is not None
        # New metadata fully replaces old (no merge).
        assert doc["metadata"] == {"b": 2}

    def test_repeated_put_same_id_keeps_count_at_one(
        self, store: DocumentStore
    ) -> None:
        store.put("d1", "v1")
        store.put("d1", "v2")
        store.put("d1", "v3")
        assert store.count() == 1

    def test_repeated_put_identical_content_is_idempotent(
        self, store: DocumentStore
    ) -> None:
        """Putting the same (id, content, metadata) twice still yields one row
        with identical content_hash — the canonical idempotency case."""
        store.put("d1", "stable content", {"k": "v"})
        first = store.get("d1")
        store.put("d1", "stable content", {"k": "v"})
        second = store.get("d1")
        assert first is not None
        assert second is not None
        assert first["content_hash"] == second["content_hash"]
        assert store.count() == 1

    # ------------------------------------------------------------------
    # delete
    # ------------------------------------------------------------------

    def test_delete_returns_true_when_existed(self, store: DocumentStore) -> None:
        store.put("d1", "content")
        assert store.delete("d1") is True
        assert store.get("d1") is None

    def test_delete_returns_false_for_missing(self, store: DocumentStore) -> None:
        assert store.delete("ghost") is False

    def test_delete_then_put_recreates_document(self, store: DocumentStore) -> None:
        store.put("d1", "first")
        store.delete("d1")
        store.put("d1", "second")
        doc = store.get("d1")
        assert doc is not None
        assert doc["content"] == "second"

    # ------------------------------------------------------------------
    # Metadata round-trip — mixed types
    # ------------------------------------------------------------------

    def test_metadata_round_trip_mixed_types(self, store: DocumentStore) -> None:
        metadata = {
            "string_field": "platform",
            "int_field": 42,
            "float_field": 3.14,
            "bool_field": True,
            "list_field": ["a", "b", "c"],
            "dict_field": {"nested_key": "nested_value", "n": 7},
        }
        store.put("d1", "content", metadata)
        doc = store.get("d1")
        assert doc is not None
        assert doc["metadata"] == metadata

    def test_metadata_round_trip_nested_content_tags(
        self, store: DocumentStore
    ) -> None:
        """Mirrors the shape ``ClassifierPipeline`` writes — a nested
        ``content_tags`` dict with a list facet (``domain``) and scalar
        facets (``content_type``, ``signal_quality``, ``scope``)."""
        metadata = {
            "content_tags": {
                "domain": ["data-pipeline", "infrastructure"],
                "content_type": "pattern",
                "scope": "team",
                "signal_quality": "high",
            },
        }
        store.put("d1", "content", metadata)
        doc = store.get("d1")
        assert doc is not None
        assert doc["metadata"] == metadata

    # ------------------------------------------------------------------
    # list_documents
    # ------------------------------------------------------------------

    def test_list_documents_empty_store_returns_empty_list(
        self, store: DocumentStore
    ) -> None:
        assert store.list_documents() == []

    def test_list_documents_returns_all_when_under_limit(
        self, store: DocumentStore
    ) -> None:
        store.put("a", "x")
        store.put("b", "y")
        store.put("c", "z")
        docs = store.list_documents(limit=50)
        assert {d["doc_id"] for d in docs} == {"a", "b", "c"}

    def test_list_documents_respects_limit(self, store: DocumentStore) -> None:
        for i in range(5):
            store.put(f"d{i}", f"content {i}")
        docs = store.list_documents(limit=3)
        assert len(docs) == 3

    def test_list_documents_respects_offset(self, store: DocumentStore) -> None:
        for i in range(5):
            store.put(f"d{i}", f"content {i}")
        first_page = store.list_documents(limit=2, offset=0)
        second_page = store.list_documents(limit=2, offset=2)
        assert len(first_page) == 2
        assert len(second_page) == 2
        # Pages must not overlap — offset moves the window.
        first_ids = {d["doc_id"] for d in first_page}
        second_ids = {d["doc_id"] for d in second_page}
        assert first_ids.isdisjoint(second_ids)

    def test_list_documents_breaks_a_created_at_tie_by_doc_id(
        self, store: DocumentStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rows sharing a ``created_at`` page in a fixed order: no repeat, no skip.

        The clock is pinned in the store's own module (both backends read
        ``utc_now`` there), so every row lands on one timestamp. The ids go in
        out of order so insertion order is not the answer by accident.
        """
        module = sys.modules[type(store).__module__]
        pinned = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr(module, "utc_now", lambda: pinned)
        ids = ["d3", "d0", "d6", "d2", "d5", "d1", "d4"]
        for doc_id in ids:
            store.put(doc_id, f"content {doc_id}")

        paged: list[str] = []
        for offset in range(0, len(ids) + 3, 3):
            paged += [d["doc_id"] for d in store.list_documents(limit=3, offset=offset)]

        assert paged == sorted(ids, reverse=True)

    # ------------------------------------------------------------------
    # include_chunks — chunk documents are excluded on request (#385)
    # ------------------------------------------------------------------

    @staticmethod
    def _seed_chunked_corpus(store: DocumentStore, parents: int, per_parent: int):
        """``parents`` parent docs, each followed by ``per_parent`` chunks."""
        parent_ids = []
        for p in range(parents):
            parent_id = f"corpus:notes:doc{p}"
            store.put(parent_id, f"parent {p} searchable body")
            parent_ids.append(parent_id)
            for c in range(per_parent):
                store.put(
                    f"{parent_id}#chunk-{c}",
                    f"parent {p} searchable body slice {c}",
                    {"parent_doc_id": parent_id, "chunk_index": c},
                )
        return parent_ids

    def test_list_documents_includes_chunks_by_default(
        self, store: DocumentStore
    ) -> None:
        self._seed_chunked_corpus(store, parents=2, per_parent=2)
        ids = {d["doc_id"] for d in store.list_documents(limit=50)}
        assert any("#chunk-" in i for i in ids)
        assert len(ids) == 6

    def test_list_documents_can_exclude_chunks(self, store: DocumentStore) -> None:
        parent_ids = self._seed_chunked_corpus(store, parents=2, per_parent=2)
        ids = {
            d["doc_id"] for d in store.list_documents(limit=50, include_chunks=False)
        }
        assert ids == set(parent_ids)

    def test_excluding_chunks_still_fills_the_page(self, store: DocumentStore) -> None:
        """A ``limit=N`` read returns N *non-chunk* rows, not N-minus-chunks.

        The regression this pins is filtering after the read instead of
        during it: with 3 chunks per parent, a post-hoc filter over a
        20-row page yields 5 rows, and the caller cannot distinguish that
        from the end of the data.
        """
        self._seed_chunked_corpus(store, parents=20, per_parent=3)
        page = store.list_documents(limit=20, offset=0, include_chunks=False)
        assert len(page) == 20
        assert not [d for d in page if "#chunk-" in d["doc_id"]]

    def test_excluding_chunks_keeps_offset_pages_disjoint(
        self, store: DocumentStore
    ) -> None:
        self._seed_chunked_corpus(store, parents=10, per_parent=3)
        first = store.list_documents(limit=5, offset=0, include_chunks=False)
        second = store.list_documents(limit=5, offset=5, include_chunks=False)
        assert len(first) == len(second) == 5
        assert {d["doc_id"] for d in first}.isdisjoint({d["doc_id"] for d in second})

    def test_count_can_exclude_chunks(self, store: DocumentStore) -> None:
        self._seed_chunked_corpus(store, parents=3, per_parent=4)
        assert store.count() == 15
        assert store.count(include_chunks=False) == 3

    def test_search_can_exclude_chunks(self, store: DocumentStore) -> None:
        """Chunks drop out; the parent they were sliced from still matches."""
        parent_ids = self._seed_chunked_corpus(store, parents=2, per_parent=3)
        unfiltered = store.search("searchable", limit=50)
        assert any("#chunk-" in d["doc_id"] for d in unfiltered)

        filtered = store.search("searchable", limit=50, include_chunks=False)
        assert {d["doc_id"] for d in filtered} == set(parent_ids)

    def test_excluding_chunks_still_fills_the_search_limit(
        self, store: DocumentStore
    ) -> None:
        """A ``limit=N`` search returns N *non-chunk* rows, not N-minus-chunks.

        The ``list_documents`` sibling of this test pins the same property
        for the listing; this one pins it for search, which is where
        ``GET /api/v1/search`` reads (#396). The regression it catches is
        filtering the result set instead of the query: with chunks ranking
        above parents, a post-hoc filter over a 20-row page yields *zero*
        rows, and a caller who asked for 20 cannot tell that from "nothing
        matched". The predicate has to run before ``LIMIT`` for the count
        the caller gets back to mean anything.
        """
        seed_chunk_favouring(store, parents=25, term="searchable")

        # Precondition: chunks really do outrank parents here, so the
        # assertion below is testing the pushdown and not the fixture.
        unfiltered = store.search("searchable", limit=20)
        assert all("#chunk-" in d["doc_id"] for d in unfiltered)

        page = store.search("searchable", limit=20, include_chunks=False)
        assert len(page) == 20
        assert not [d for d in page if "#chunk-" in d["doc_id"]]

    def test_chunk_exclusion_composes_with_metadata_filters(
        self, store: DocumentStore
    ) -> None:
        """Both predicates land in one parameter list, in the right order.

        Each backend appends the chunk predicate and then the metadata
        filter conditions to the same positional-parameter list. Swap the
        two appends and SQLite does not raise — the ``LIKE`` pattern lands
        in a ``json_extract(...) = ?`` comparison and the query quietly
        returns the wrong rows. Nothing exercised the combination, so this
        pins the composition rather than either half.
        """
        for domain in ("infra", "product"):
            parent = f"corpus:notes:{domain}"
            store.put(parent, f"{domain} searchable body", {"domain": domain})
            for c in range(2):
                store.put(
                    f"{parent}#chunk-{c}",
                    f"{domain} searchable body slice {c}",
                    {"domain": domain, "parent_doc_id": parent, "chunk_index": c},
                )

        both = store.search("searchable", limit=50, filters={"domain": "infra"})
        assert {d["doc_id"] for d in both} == {
            "corpus:notes:infra",
            "corpus:notes:infra#chunk-0",
            "corpus:notes:infra#chunk-1",
        }

        filtered = store.search(
            "searchable", limit=50, filters={"domain": "infra"}, include_chunks=False
        )
        assert {d["doc_id"] for d in filtered} == {"corpus:notes:infra"}

    def test_chunk_documents_remain_addressable_when_excluded(
        self, store: DocumentStore
    ) -> None:
        """Exclusion is a listing choice, never a deletion."""
        self._seed_chunked_corpus(store, parents=1, per_parent=1)
        assert store.get("corpus:notes:doc0#chunk-0") is not None

    # ------------------------------------------------------------------
    # count
    # ------------------------------------------------------------------

    def test_count_empty_store_is_zero(self, store: DocumentStore) -> None:
        assert store.count() == 0

    def test_count_increments_on_put(self, store: DocumentStore) -> None:
        store.put("a", "x")
        store.put("b", "y")
        assert store.count() == 2

    def test_count_decrements_on_delete(self, store: DocumentStore) -> None:
        store.put("a", "x")
        store.put("b", "y")
        store.delete("a")
        assert store.count() == 1

    # ------------------------------------------------------------------
    # get_by_hash — content-addressed dedup lookup
    # ------------------------------------------------------------------

    def test_get_by_hash_round_trip(self, store: DocumentStore) -> None:
        store.put("d1", "unique content")
        doc = store.get("d1")
        assert doc is not None
        chash = doc["content_hash"]
        assert chash
        found = store.get_by_hash(chash)
        assert found is not None
        assert found["doc_id"] == "d1"
        assert found["content"] == "unique content"

    def test_get_by_hash_returns_none_for_missing(self, store: DocumentStore) -> None:
        assert store.get_by_hash("nonexistent_hash") is None

    def test_get_by_hash_skips_excluded_ids(self, store: DocumentStore) -> None:
        """``exclude_ids`` skips the named holders and finds any other one."""
        store.put("d1", "shared content")
        store.put("d2", "shared content")
        chash = store.get("d1")["content_hash"]  # type: ignore[index]
        found = store.get_by_hash(chash, exclude_ids=["d1"])
        assert found is not None
        assert found["doc_id"] == "d2"
        assert store.get_by_hash(chash, exclude_ids=["d1", "d2"]) is None
        assert store.get_by_hash(chash, exclude_ids=["d-other"]) is not None
        assert store.get_by_hash(chash, exclude_ids=[]) is not None

    def test_get_by_hash_returns_the_oldest_holder(self, store: DocumentStore) -> None:
        """Several holders: the oldest, whatever the ids or the query plan.

        ``d2`` is written first, so ``created_at`` and ``doc_id`` order
        disagree and the test tells them apart (#1389).
        """
        store.put("d2", "shared content")
        store.put("d1", "shared content")
        store.put("d3", "shared content")
        chash = store.get("d1")["content_hash"]  # type: ignore[index]
        assert store.get_by_hash(chash)["doc_id"] == "d2"  # type: ignore[index]
        found = store.get_by_hash(chash, exclude_ids=["d2"])
        assert found is not None
        assert found["doc_id"] == "d1"

    def test_get_by_hash_orders_by_created_at_not_insertion(
        self, store: DocumentStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The older ``created_at`` wins though it was written second.

        The clock is pinned in the store's own module, as in
        :meth:`test_list_documents_breaks_a_created_at_tie_by_doc_id`, so
        insertion order, ``doc_id`` order and ``created_at`` order all
        disagree and only an ``ORDER BY created_at`` gives ``z-old``.
        """
        module = sys.modules[type(store).__module__]
        clock = {"now": datetime(2026, 1, 2, tzinfo=UTC)}
        monkeypatch.setattr(module, "utc_now", lambda: clock["now"])
        store.put("a-new", "shared content")
        clock["now"] = datetime(2026, 1, 1, tzinfo=UTC)
        store.put("z-old", "shared content")
        chash = store.get("a-new")["content_hash"]  # type: ignore[index]
        assert store.get_by_hash(chash)["doc_id"] == "z-old"  # type: ignore[index]

    def test_get_by_hash_breaks_a_created_at_tie_by_doc_id(
        self, store: DocumentStore, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Holders sharing a ``created_at``: the lowest ``doc_id``, not the first."""
        module = sys.modules[type(store).__module__]
        pinned = datetime(2026, 1, 1, tzinfo=UTC)
        monkeypatch.setattr(module, "utc_now", lambda: pinned)
        store.put("d-b", "shared content")
        store.put("d-a", "shared content")
        chash = store.get("d-a")["content_hash"]  # type: ignore[index]
        assert store.get_by_hash(chash)["doc_id"] == "d-a"  # type: ignore[index]

    def test_get_by_hash_after_overwrite_uses_new_content(
        self, store: DocumentStore
    ) -> None:
        """Overwriting changes the content_hash; the old hash no longer
        resolves and the new hash does."""
        store.put("d1", "first content")
        old_doc = store.get("d1")
        assert old_doc is not None
        old_hash = old_doc["content_hash"]

        store.put("d1", "second content")
        new_doc = store.get("d1")
        assert new_doc is not None
        new_hash = new_doc["content_hash"]
        assert new_hash != old_hash

        assert store.get_by_hash(old_hash) is None
        found = store.get_by_hash(new_hash)
        assert found is not None
        assert found["content"] == "second content"

    # ------------------------------------------------------------------
    # search — minimal contract (per-backend tokenizers tested elsewhere)
    # ------------------------------------------------------------------

    def test_search_empty_query_returns_empty_list(self, store: DocumentStore) -> None:
        store.put("d1", "indexed content")
        assert store.search("") == []

    def test_search_empty_store_returns_empty_list(self, store: DocumentStore) -> None:
        assert store.search("anything") == []

    def test_search_results_carry_rank(self, store: DocumentStore) -> None:
        store.put("d1", "python programming language")
        results = store.search("python")
        assert len(results) >= 1
        # Per ABC: search results "with a rank key".
        assert "rank" in results[0]

    def test_search_matches_on_some_terms_not_all(self, store: DocumentStore) -> None:
        """A multi-word query matches documents carrying *some* of its terms.

        Callers pass natural-language intents — ``get_context(intent=...)``
        hands the whole sentence to this method — so requiring every term to
        co-occur makes recall fall toward zero as the intent gets more
        specific, which is backwards.

        Postgres did exactly that: ``plainto_tsquery`` ANDs its terms, and on
        the production corpus ``"implement the classify layer tagging
        pipeline"`` matched **0** documents under AND and 267 under OR.
        SQLite had always OR-ed, so the two backends disagreed and every test
        was written against the permissive one. Ranking, not exclusion, is
        what sorts a loose match down.
        """
        store.put("d1", "the classify layer handles tagging for the pipeline")
        store.put("d2", "an unrelated note about kitchen renovation")

        results = store.search("implement the classify layer tagging pipeline")

        assert [r["doc_id"] for r in results][:1] == ["d1"], (
            "a document matching most query terms must be returned and ranked first"
        )

    def test_search_ranks_a_fuller_match_higher(self, store: DocumentStore) -> None:
        """OR semantics without ranking would be useless; pin the ordering."""
        store.put("weak", "a document mentioning only pipeline")
        store.put("strong", "classify layer tagging pipeline all together here")

        results = store.search("classify layer tagging pipeline")
        ids = [r["doc_id"] for r in results]

        assert "strong" in ids
        assert ids.index("strong") < ids.index("weak")

    def test_search_tag_filter_default_passes_valueless_facets(
        self, store: DocumentStore
    ) -> None:
        """A facet with no value never excludes — missing *or* empty.

        Every backend default-passes a missing facet so untagged items stay
        retrievable. An empty list facet (``domain: []``) carries no value
        either and must behave identically: the classify-on-write path
        persists exactly that shape (``domain`` is the one hard-excluding
        facet, so it is never auto-assigned — see
        :mod:`trellis.classify.ingest`), so a backend that reads ``[]`` as a
        value hides every tagged document from every domain-scoped query.
        """
        store.put("untagged", "python programming language")
        store.put(
            "empty_facet",
            "python programming language",
            {"content_tags": {"domain": [], "signal_quality": "standard"}},
        )
        results = store.search(
            "python",
            filters={"content_tags": {"domain": {"in": ["engineering"]}}},
        )
        assert {r["doc_id"] for r in results} == {"untagged", "empty_facet"}

    def test_search_list_facet_matches_a_tagged_document(
        self, store: DocumentStore
    ) -> None:
        """A list facet must MATCH, not merely default-pass.

        This suite pinned only the default-pass half — missing and empty
        facets stay visible — and never asserted that a document carrying a
        value is *returned* for it. Postgres consequently read
        ``metadata -> 'content_tags' ->> 'domain'`` as the text
        ``'["finance"]'``, which is not NULL, is not ``'[]'``, and is not in
        ``('finance')``: all three branches false, so a correctly tagged
        document was hard-excluded from its own domain query on the deployed
        backend, with CI green throughout.

        Every facet in :data:`LIST_FACETS` is covered rather than ``domain``
        alone, because the divergence that hid this was one backend keeping
        its own narrower idea of which facets are lists.
        """
        for facet in sorted(LIST_FACETS):
            store.put(
                f"match-{facet}",
                "python programming language",
                {"content_tags": {facet: ["alpha", "beta"]}},
            )
            store.put(
                f"other-{facet}",
                "python programming language",
                {"content_tags": {facet: ["gamma"]}},
            )

        for facet in sorted(LIST_FACETS):
            results = store.search(
                "python", filters={"content_tags": {facet: {"in": ["alpha"]}}}
            )
            found = {r["doc_id"] for r in results}
            assert f"match-{facet}" in found, (
                f"{facet}: a document tagged with the queried value was excluded"
            )
            assert f"other-{facet}" not in found, (
                f"{facet}: a document tagged with a different value was returned"
            )

    def test_search_list_facet_not_in_excludes_a_match(
        self, store: DocumentStore
    ) -> None:
        """``not_in`` on a list facet is the inverse, and still default-passes."""
        store.put("untagged", "python programming language")
        store.put(
            "noisy",
            "python programming language",
            {"content_tags": {"domain": ["spam"]}},
        )
        store.put(
            "wanted",
            "python programming language",
            {"content_tags": {"domain": ["engineering"]}},
        )
        results = store.search(
            "python", filters={"content_tags": {"domain": {"not_in": ["spam"]}}}
        )
        assert {r["doc_id"] for r in results} == {"untagged", "wanted"}

    def test_search_list_facet_tolerates_a_scalar_stored_shape(
        self, store: DocumentStore
    ) -> None:
        """``domain`` is legally ``list[str] | str | None`` on the metadata model.

        A backend that assumes the list shape can do worse than mis-filter:
        Postgres' ``jsonb_array_elements_text`` *raises* on a scalar, which
        takes down the whole query rather than returning the wrong rows. The
        scalar must match by equality — the shape #282's shredding failure
        was about.
        """
        store.put(
            "scalar",
            "python programming language",
            {"content_tags": {"domain": "engineering"}},
        )
        store.put(
            "scalar_other",
            "python programming language",
            {"content_tags": {"domain": "finance"}},
        )
        results = store.search(
            "python", filters={"content_tags": {"domain": {"in": ["engineering"]}}}
        )
        found = {r["doc_id"] for r in results}
        assert "scalar" in found
        assert "scalar_other" not in found

    # ------------------------------------------------------------------
    # Metadata filters — predicates on the query, not on the page (#409)
    # ------------------------------------------------------------------

    @staticmethod
    def _seed_filter_favouring(
        store: DocumentStore,
        *,
        matching: int = 25,
        decoys: int = 40,
        term: str = "filterable",
        metadata: dict[str, Any] | None = None,
    ) -> set[str]:
        """Seed a corpus whose *non-matching* documents outrank the matching ones.

        The ranking is the point, for the reason
        :func:`tests.chunk_corpus.seed_chunk_favouring` spells out: a
        post-``LIMIT`` filter is only distinguishable from a pushdown when
        the top-N is dominated by rows the filter removes. Decoys carry
        *term* three times in a short body; matches carry it once in a long
        one, which puts decoys first on term frequency (Postgres
        ``ts_rank``) and on frequency *and* brevity (SQLite ``bm25``).

        Returns the ids that should survive the filter.
        """
        wanted = metadata if metadata is not None else {"tags": ["target"]}
        for d in range(decoys):
            store.put(f"decoy{d}", f"{term} {term} {term}", {"tags": ["other"]})
        matched = set()
        for m in range(matching):
            doc_id = f"match{m}"
            filler = " ".join(f"filler{m}x{i}" for i in range(40))
            store.put(doc_id, f"{term} body {m} {filler}", dict(wanted))
            matched.add(doc_id)
        return matched

    def test_search_list_filter_fills_the_limit(self, store: DocumentStore) -> None:
        """A ``limit=N`` filtered search returns N *matching* rows.

        This is #409. SQLite pushed scalars and ``content_tags`` into
        ``WHERE`` and applied every other shape — a list here — to the
        rows ``LIMIT`` had already returned. With decoys outranking
        matches the post-hoc filter yields **zero** rows, and the caller
        cannot tell that from "nothing matched" while 25 matching
        documents sit just past the window.

        The assertion is on the count, not on non-emptiness: against the
        unfixed source this returns *some* rows for other fixtures, so a
        truthiness check passes against the bug.
        """
        matched = self._seed_filter_favouring(store)

        # Precondition: decoys really do outrank matches, so the assertion
        # below tests the pushdown and not the fixture.
        unfiltered = store.search("filterable", limit=20)
        assert all(d["doc_id"].startswith("decoy") for d in unfiltered)

        page = store.search("filterable", limit=20, filters={"tags": ["target"]})
        assert len(page) == 20
        assert {d["doc_id"] for d in page} <= matched

    def test_search_list_filter_excludes_non_matches(
        self, store: DocumentStore
    ) -> None:
        """A list filter filters. Postgres used to ignore the shape entirely.

        ``isinstance(value, str | int | float | bool)`` guarded the only
        non-tag branch there, so a list-valued filter added no condition
        and every row came back — the mirror image of SQLite's short page.
        """
        store.put("a", "filterable body", {"tags": ["target"]})
        store.put("b", "filterable body", {"tags": ["other"]})
        results = store.search("filterable", filters={"tags": ["target"]})
        assert {d["doc_id"] for d in results} == {"a"}

    def test_search_list_filter_is_order_sensitive(self, store: DocumentStore) -> None:
        """Arrays compare element-wise: ``["a", "b"] != ["b", "a"]``.

        Python's ``==`` over the parsed JSON is the specified semantics,
        and for arrays that is order-sensitive.
        """
        store.put("ab", "filterable body", {"tags": ["a", "b"]})
        store.put("ba", "filterable body", {"tags": ["b", "a"]})
        results = store.search("filterable", filters={"tags": ["a", "b"]})
        assert {d["doc_id"] for d in results} == {"ab"}

    def test_search_dict_filter_ignores_key_order(self, store: DocumentStore) -> None:
        """Objects compare structurally: key order is not part of the value.

        This is the shape that rules out the obvious SQLite pushdown.
        ``json_extract`` hands an object back as *text* in its stored key
        order, so a text comparison would call these two unequal — while
        Python and Postgres ``jsonb`` both call them equal.
        """
        store.put("doc", "filterable body", {"span": {"start": 1, "end": 9}})
        store.put("other", "filterable body", {"span": {"start": 2, "end": 9}})
        results = store.search("filterable", filters={"span": {"end": 9, "start": 1}})
        assert {d["doc_id"] for d in results} == {"doc"}

    def test_search_none_filter_matches_absent_and_null(
        self, store: DocumentStore
    ) -> None:
        """``None`` matches a missing key as well as a stored JSON null.

        ``metadata.get(key) == None`` was the post-hoc semantics on SQLite
        and it is what the pushdown has to reproduce — on Postgres a bare
        ``metadata -> key = 'null'`` misses the absent case, because the
        left side is SQL NULL and the comparison is neither true nor false.
        """
        store.put("absent", "filterable body", {"other": 1})
        store.put("null", "filterable body", {"parent_doc_id": None})
        store.put("present", "filterable body", {"parent_doc_id": "p"})
        results = store.search("filterable", filters={"parent_doc_id": None})
        assert {d["doc_id"] for d in results} == {"absent", "null"}

    def test_search_bool_filter_matches(self, store: DocumentStore) -> None:
        """A bool filter selects the documents storing that bool.

        Postgres compared ``metadata->>key`` (the text ``'true'``) against
        ``str(value)`` (the Python repr ``'True'``), so a bool filter
        matched nothing there while SQLite matched correctly — a
        divergence no test covered.
        """
        store.put("yes", "filterable body", {"archived": True})
        store.put("no", "filterable body", {"archived": False})
        assert {
            d["doc_id"] for d in store.search("filterable", filters={"archived": True})
        } == {"yes"}
        assert {
            d["doc_id"] for d in store.search("filterable", filters={"archived": False})
        } == {"no"}

    def test_search_scalar_filter_fills_the_limit(self, store: DocumentStore) -> None:
        """The pushed-down shapes keep their guarantee too.

        Scalars already became ``WHERE`` conditions on both backends; this
        pins that they stay there, so a later refactor cannot quietly move
        them into a page filter alongside the shapes #409 moved out of one.
        """
        matched = self._seed_filter_favouring(store, metadata={"domain": "infra"})
        page = store.search("filterable", limit=20, filters={"domain": "infra"})
        assert len(page) == 20
        assert {d["doc_id"] for d in page} <= matched

    def test_search_filters_compose_with_each_other(self, store: DocumentStore) -> None:
        """Two filters of different shapes AND together in one parameter list.

        Each condition appends its own placeholders to the same positional
        list, and the two backends order them differently (SQLite binds a
        key then a JSON value, Postgres a key then a jsonb cast). A
        mis-ordered append does not raise on either — it silently compares
        the wrong operands.
        """
        store.put("both", "filterable body", {"tags": ["target"], "kind": "note"})
        store.put("tag_only", "filterable body", {"tags": ["target"], "kind": "log"})
        store.put("kind_only", "filterable body", {"tags": ["other"], "kind": "note"})
        results = store.search(
            "filterable", filters={"tags": ["target"], "kind": "note"}
        )
        assert {d["doc_id"] for d in results} == {"both"}

    def test_search_filter_composes_with_chunk_exclusion_at_the_limit(
        self, store: DocumentStore
    ) -> None:
        """Both predicates run before ``LIMIT``, not one before and one after.

        ``test_chunk_exclusion_composes_with_metadata_filters`` pins that
        the two compose at all; this pins that they compose *in the
        query*, which is the half #409 broke.

        Two populations of decoy outrank the matches, one removed by each
        predicate: chunk rows that pass the filter, and whole rows that
        fail it. Run the chunk predicate in SQL and the filter over the
        page and the second population fills the window and is then
        stripped, leaving a short page.
        """
        for d in range(40):
            store.put(
                f"parent{d}#chunk-0",
                "filterable filterable filterable",
                {"tags": ["target"]},
            )
            store.put(
                f"decoy{d}", "filterable filterable filterable", {"tags": ["other"]}
            )
        wanted = set()
        for m in range(25):
            doc_id = f"match{m}"
            filler = " ".join(f"filler{m}x{i}" for i in range(40))
            store.put(doc_id, f"filterable body {m} {filler}", {"tags": ["target"]})
            wanted.add(doc_id)

        page = store.search(
            "filterable", limit=20, filters={"tags": ["target"]}, include_chunks=False
        )
        assert len(page) == 20
        assert {d["doc_id"] for d in page} <= wanted

    def test_search_filter_value_that_is_not_json_raises(
        self, store: DocumentStore
    ) -> None:
        """A filter value document metadata could never hold is an error.

        Both backends used to fail silently and in opposite directions —
        SQLite compared the value in Python and matched nothing, Postgres
        had no branch for the shape and matched everything (#409). The
        message names the offending key, because the raw
        ``json.dumps`` failure names only the type.
        """
        store.put("doc", "filterable body", {"tags": ["target"]})
        with pytest.raises(TypeError, match="tags"):
            store.search("filterable", filters={"tags": {"target"}})

    def test_search_scalar_filter_does_not_match_a_containers_json_text(
        self, store: DocumentStore
    ) -> None:
        """A string filter is not a way to spell an object or an array.

        SQLite's ``json_extract`` returns a container as its *minified
        text*, so a scalar comparison matched ``{"obj": "{\"x\":1}"}``
        against a document storing ``{"obj": {"x": 1}}`` — while Python
        ``==`` and Postgres ``jsonb`` equality both say no. A false *match*
        is worse than the silent misses the same branch already guards
        against: the caller is handed a document and has nothing to notice.
        Found by the #455 review gate; the two backends disagreed silently.
        """
        store.put("container", "filterable body", {"obj": {"x": 1}})
        store.put("sequence", "filterable body", {"arr": [1, 2]})

        assert store.search("filterable", filters={"obj": '{"x":1}'}) == []
        assert store.search("filterable", filters={"arr": "[1,2]"}) == []

        # The real thing still matches, so the guard is not a blanket block.
        matched = store.search("filterable", filters={"obj": {"x": 1}})
        assert {d["doc_id"] for d in matched} == {"container"}

    def test_search_filter_on_a_key_with_path_syntax(
        self, store: DocumentStore
    ) -> None:
        r"""A metadata key is a literal name, not a path expression.

        SQLite addresses a scalar filter through a JSON path, so a key
        holding a ``.`` reads as ``$.a.b`` — a nested lookup — unless the
        component is quoted, and even inside the quotes a ``"`` or a ``\``
        is read as path syntax rather than as part of the key. Postgres
        binds the key directly and reads none of them as path syntax. The
        contract is that the key means itself on both.
        """
        store.put("dotted", "filterable body", {"a.b": "x"})
        store.put("nested", "filterable body", {"a": {"b": "x"}})
        store.put("quoted", "filterable body", {'q"k': "x"})
        store.put("escaped", "filterable body", {"a\\b": "x"})

        dotted = store.search("filterable", filters={"a.b": "x"})
        assert {d["doc_id"] for d in dotted} == {"dotted"}

        quoted = store.search("filterable", filters={'q"k': "x"})
        assert {d["doc_id"] for d in quoted} == {"quoted"}

        escaped = store.search("filterable", filters={"a\\b": "x"})
        assert {d["doc_id"] for d in escaped} == {"escaped"}

    # ------------------------------------------------------------------
    # list_documents(filters=) -- the same predicate grammar as search
    # ------------------------------------------------------------------

    def test_list_documents_without_filters_is_unchanged(
        self, store: DocumentStore
    ) -> None:
        store.put("a", "body", {"k": "hit"})
        store.put("b", "body", {"k": "miss"})
        everything = {d["doc_id"] for d in store.list_documents(limit=50)}
        assert everything == {"a", "b"}
        assert {d["doc_id"] for d in store.list_documents(limit=50, filters=None)} == (
            everything
        )
        assert {d["doc_id"] for d in store.list_documents(limit=50, filters={})} == (
            everything
        )

    def test_list_documents_filter_is_a_predicate_not_a_pass_over_the_page(
        self, store: DocumentStore
    ) -> None:
        """A ``limit=N`` listing whose filter matches N rows returns N rows.

        The ``hit`` rows are the oldest, so a filter applied to the rows
        ``LIMIT`` had already returned would come back empty.
        """
        for i in range(4):
            store.put(f"hit-{i}", "body", {"k": "hit"})
        for i in range(12):
            store.put(f"miss-{i}", "body", {"k": "miss"})
        page = store.list_documents(limit=3, filters={"k": "hit"})
        assert len(page) == 3
        assert all(d["doc_id"].startswith("hit-") for d in page)
        assert len(store.list_documents(limit=50, filters={"k": "hit"})) == 4

    def test_list_documents_filter_offset_pages_the_filtered_rows(
        self, store: DocumentStore
    ) -> None:
        for i in range(5):
            store.put(f"hit-{i}", "body", {"k": "hit"})
            store.put(f"miss-{i}", "body", {"k": "miss"})
        first = store.list_documents(limit=2, offset=0, filters={"k": "hit"})
        second = store.list_documents(limit=2, offset=2, filters={"k": "hit"})
        third = store.list_documents(limit=2, offset=4, filters={"k": "hit"})
        ids = [d["doc_id"] for d in (*first, *second, *third)]
        assert len(ids) == 5
        assert len(set(ids)) == 5
        assert all(i.startswith("hit-") for i in ids)

    def test_list_documents_filter_takes_an_object_valued_filter(
        self, store: DocumentStore
    ) -> None:
        """Whole-object equality, order-insensitive, as ``search`` pins it."""
        store.put("a", "body", {"rec": {"x": 1, "y": ["p"]}})
        store.put("b", "body", {"rec": {"x": 1, "y": ["q"]}})
        store.put("c", "body", {"rec": "x"})
        got = store.list_documents(limit=50, filters={"rec": {"y": ["p"], "x": 1}})
        assert {d["doc_id"] for d in got} == {"a"}

    def test_list_documents_filter_takes_content_tags(
        self, store: DocumentStore
    ) -> None:
        store.put("noisy", "body", {"content_tags": {"signal_quality": "noise"}})
        store.put("plain", "body", {"content_tags": {"signal_quality": "standard"}})
        store.put("untagged", "body", {})
        got = store.list_documents(
            limit=50,
            filters={"content_tags": {"signal_quality": {"not_in": ["noise"]}}},
        )
        assert {d["doc_id"] for d in got} == {"plain", "untagged"}

    def test_list_documents_filter_composes_with_chunk_exclusion(
        self, store: DocumentStore
    ) -> None:
        parents = self._seed_chunked_corpus(store, parents=2, per_parent=2)
        store.put("flagged", "body", {"k": "hit"})
        store.put(f"{parents[0]}#chunk-9", "body", {"k": "hit"})
        with_chunks = store.list_documents(limit=50, filters={"k": "hit"})
        assert {d["doc_id"] for d in with_chunks} == {
            "flagged",
            f"{parents[0]}#chunk-9",
        }
        without = store.list_documents(
            limit=50, include_chunks=False, filters={"k": "hit"}
        )
        assert {d["doc_id"] for d in without} == {"flagged"}

    def test_list_documents_filter_none_matches_an_omitted_key(
        self, store: DocumentStore
    ) -> None:
        store.put("absent", "body", {})
        store.put("null", "body", {"k": None})
        store.put("set", "body", {"k": "v"})
        got = store.list_documents(limit=50, filters={"k": None})
        assert {d["doc_id"] for d in got} == {"absent", "null"}

    def test_list_documents_filter_that_is_not_json_raises(
        self, store: DocumentStore
    ) -> None:
        store.put("a", "body", {})
        with pytest.raises(TypeError):
            store.list_documents(limit=50, filters={"k": {1, 2}})
