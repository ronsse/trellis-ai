"""Idempotent corpus sync against real SQLite stores.

Covers the ADR §4 done-criteria: second run over an unchanged tree is
zero writes; an edited file re-puts and re-embeds only changed chunks;
a moved file is re-keyed via ``get_by_hash``; ``--prune`` removes
vanished documents; chunks are semantically retrievable once embedded.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

from tests.document_recency import fake_document_clock
from tests.redaction_tombstone import make_tombstone
from trellis.classify.feedback import apply_noise_tags
from trellis.classify.ingest import (
    CLASSIFY_METADATA_KEYS,
    CLASSIFY_ON_INGEST_FLAG,
)
from trellis.core.document_write import is_redaction_tombstone
from trellis.core.vector_metadata import (
    MIRRORED_METADATA_KEYS,
    vector_metadata_diverges,
)
from trellis.ingest_corpus.chunker import chunk_spans
from trellis.ingest_corpus.models import (
    chunk_doc_id,
    corpus_doc_id,
    is_chunk_doc_id,
)
from trellis.ingest_corpus.sync import sync_corpus
from trellis.retrieve.embed_ingest_hook import EMBED_ON_INGEST_FLAG
from trellis.retrieve.evaluate import BreadthScorer, EvaluationScenario
from trellis.retrieve.noise import exclude_noise
from trellis.retrieve.strategies import SemanticSearch
from trellis.schemas.pack import Pack, PackItem
from trellis.stores.base.event_log import EventType
from trellis.stores.sqlite.document import SQLiteDocumentStore
from trellis.stores.sqlite.event_log import SQLiteEventLog
from trellis.stores.sqlite.vector import SQLiteVectorStore

_DIMS = 64


def _embed(text: str) -> list[float]:
    """Deterministic bag-of-words hash embedding — real cosine geometry."""
    vector = [0.0] * _DIMS
    for word in text.lower().split():
        digest = hashlib.md5(word.encode(), usedforsecurity=False).digest()
        vector[digest[0] % _DIMS] += 1.0
    norm = sum(v * v for v in vector) ** 0.5 or 1.0
    return [v / norm for v in vector]


@pytest.fixture
def registry(tmp_path: Path) -> MagicMock:
    reg = MagicMock()
    reg.knowledge.document_store = SQLiteDocumentStore(tmp_path / "docs.db")
    reg.knowledge.vector_store = SQLiteVectorStore(tmp_path / "vectors.db")
    reg.operational.event_log = SQLiteEventLog(tmp_path / "events.db")
    reg.embedding_fn = _embed
    return reg


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    (root / "sub").mkdir(parents=True)
    (root / "note-a.md").write_text(
        "---\ntitle: Note A\n---\n\nAlpha content with a [[Link]].\n"
    )
    (root / "sub" / "note-b.md").write_text("Beta content.\n\nSecond paragraph.\n")
    return root


def _long_markdown(
    topics: tuple[str, ...] = ("kubernetes", "grapes", "violins"),
) -> str:
    sections = []
    for i, topic in enumerate(topics):
        para = (f"All about {topic}. The {topic} facts continue here. ") * 80
        sections.append(f"## Section {i}\n\n{para.strip()}")
    return "\n\n".join(sections)


class TestFirstRun:
    def test_ingests_parents_with_metadata_and_events(self, registry, vault):
        report = sync_corpus(registry, vault, source_system="obsidian")
        assert report.counts()["ingested"] == 2

        doc_id = corpus_doc_id("obsidian", "note-a.md")
        stored = registry.knowledge.document_store.get(doc_id)
        assert stored is not None
        assert stored["metadata"]["title"] == "Note A"
        assert stored["metadata"]["wikilinks"] == ["Link"]
        assert stored["metadata"]["source_path"] == "note-a.md"
        assert stored["metadata"]["source_system"] == "obsidian"
        # Parent stores the file text verbatim.
        assert stored["content"].startswith("---\ntitle: Note A")

        events = registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED
        )
        assert {e.entity_id for e in events} == {
            corpus_doc_id("obsidian", "note-a.md"),
            corpus_doc_id("obsidian", "sub/note-b.md"),
        }
        assert all(e.payload["action"] == "new" for e in events)

        summary = registry.operational.event_log.get_events(
            event_type=EventType.CORPUS_SYNCED
        )
        assert len(summary) == 1
        assert summary[0].payload["ingested"] == 2
        assert summary[0].payload["dry_run"] is False

    def test_long_document_stores_chunk_docs(self, registry, vault):
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = registry.knowledge.document_store.get(parent_id)
        count = parent["metadata"]["chunk_count"]
        assert count >= 2
        for index in range(count):
            chunk = registry.knowledge.document_store.get(
                chunk_doc_id(parent_id, index)
            )
            assert chunk is not None
            meta = chunk["metadata"]
            assert meta["parent_doc_id"] == parent_id
            assert meta["chunk_index"] == index
            assert meta["chunk_count"] == count
            assert meta["source_path"] == "long.md"
            start, end = meta["char_span"]
            assert chunk["content"] == parent["content"][start:end]

    def test_operator_tags_propagate_to_parent_and_chunks(self, registry, vault):
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(
            registry,
            vault,
            source_system="obsidian",
            extra_metadata={"domain": "ops", "team": "core"},
        )
        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = registry.knowledge.document_store.get(parent_id)
        chunk = registry.knowledge.document_store.get(chunk_doc_id(parent_id, 0))
        for doc in (parent, chunk):
            assert doc["metadata"]["domain"] == "ops"
            assert doc["metadata"]["team"] == "core"


class TestClassifyOnIngest:
    """Classify-on-write (flag-gated): ingested documents carry content_tags
    from the first write, so noise-exclusion / sectioning / importance have
    signal to work with instead of an all-untagged store."""

    def test_disabled_by_default_stores_no_content_tags(self, registry, vault):
        # No flag set — behaviour is exactly as before this feature.
        sync_corpus(registry, vault, source_system="obsidian")
        doc = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note-a.md")
        )
        assert "content_tags" not in doc["metadata"]
        assert "auto_importance" not in doc["metadata"]

    def test_enabled_tags_parent_and_chunks(self, registry, vault, monkeypatch):
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = registry.knowledge.document_store.get(parent_id)
        chunk = registry.knowledge.document_store.get(chunk_doc_id(parent_id, 0))
        for doc in (parent, chunk):
            ct = doc["metadata"]["content_tags"]
            # The full-document classification is stamped on the parent and
            # propagated to the chunk (the retrievable unit), so both carry the
            # same signal_quality and freshness stamp.
            assert ct["signal_quality"]
            assert ct["classified_at"]
            assert "auto_importance" in doc["metadata"]
        # Chunk inherits the parent's tags rather than being classified alone
        # (a short chunk in isolation would be marked low-signal).
        assert (
            chunk["metadata"]["content_tags"]["signal_quality"]
            == parent["metadata"]["content_tags"]["signal_quality"]
        )

    def test_enabled_does_not_auto_set_domain_facet(self, registry, vault, monkeypatch):
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        # Content the keyword/source-system classifiers would domain-tag.
        (vault / "infra.md").write_text(
            "# infra\n\n" + ("kubernetes helm terraform deployment pipeline. " * 40)
        )
        sync_corpus(registry, vault, source_system="obsidian")
        doc = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "infra.md")
        )
        # The hard-excluding facet is not auto-persisted.
        assert doc["metadata"]["content_tags"]["domain"] == []

    def test_explicit_operator_domain_survives_classification(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        sync_corpus(
            registry,
            vault,
            source_system="obsidian",
            extra_metadata={"domain": "personal"},
        )
        doc = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note-a.md")
        )
        # Operator's explicit scalar domain is a separate key from the dropped
        # content_tags.domain facet — it is untouched by classify-on-write.
        assert doc["metadata"]["domain"] == "personal"
        assert doc["metadata"]["content_tags"]["domain"] == []

    def test_reingest_preserves_existing_content_tags(
        self, registry, vault, monkeypatch
    ):
        """Fill-if-absent: a re-ingest must not clobber tags a prior run or the
        enrichment pass already wrote (both persist to content_tags)."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note = vault / "note-a.md"
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        store = registry.knowledge.document_store

        # Simulate an enrichment pass promoting the tags to high-confidence.
        doc = store.get(doc_id)
        meta = dict(doc["metadata"])
        meta["content_tags"] = {
            **meta["content_tags"],
            "signal_quality": "high",
            "enriched": True,
        }
        store.put(doc_id, doc["content"], meta)

        # Edit the file so the next sync is an update (re-put), not a skip.
        note.write_text("---\ntitle: Note A\n---\n\nAlpha content EDITED [[Link]].\n")
        sync_corpus(registry, vault, source_system="obsidian")

        after = store.get(doc_id)["metadata"]["content_tags"]
        assert after.get("enriched") is True
        assert after["signal_quality"] == "high"

    def test_reingest_keeps_chunks_tagged(self, registry, vault, monkeypatch):
        """The round trip that matters: editing a tagged document must not
        un-tag its chunks. Chunks are the retrievable unit, so a wiped chunk
        is invisible to noise-exclusion / sectioning / importance weighting —
        exactly for the documents being actively maintained."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        before = store.get(chunk_doc_id(parent_id, 0))["metadata"]
        assert before["content_tags"]["signal_quality"]

        # Edit the head of the document. Only the leading chunks reflow and get
        # re-put (the markdown chunker keeps the later sections byte-identical,
        # so they take the `continue` skip) — the assertion below covers both
        # paths. The second run classifies nothing (parent is already tagged),
        # so a re-put chunk's tags can only come from the parent's stored
        # metadata.
        note.write_text("Edited opening paragraph.\n\n" + _long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        parent_meta = store.get(parent_id)["metadata"]
        assert parent_meta["chunk_count"] >= 2
        for index in range(parent_meta["chunk_count"]):
            meta = store.get(chunk_doc_id(parent_id, index))["metadata"]
            assert meta["content_tags"] == before["content_tags"]
            assert meta["auto_importance"] == before["auto_importance"]
            # And still in step with the parent they derive from.
            assert meta["content_tags"] == parent_meta["content_tags"]
            assert meta["auto_importance"] == parent_meta["auto_importance"]

    def test_reingest_propagates_enrichment_tags_to_chunks(
        self, registry, vault, monkeypatch
    ):
        """Chunk tags derive from the post-merge parent metadata, so tags the
        LLM enrichment pass wrote onto the parent reach the chunks on the next
        re-ingest — not just tags this run's classifier produced."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = store.get(parent_id)
        store.put(
            parent_id,
            parent["content"],
            metadata={
                **parent["metadata"],
                "content_tags": {
                    **parent["metadata"]["content_tags"],
                    "signal_quality": "high",
                    "enriched": True,
                },
                "auto_importance": 0.91,
            },
        )

        note.write_text("Edited opening paragraph.\n\n" + _long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        chunk_meta = store.get(chunk_doc_id(parent_id, 0))["metadata"]
        assert chunk_meta["content_tags"]["enriched"] is True
        assert chunk_meta["content_tags"]["signal_quality"] == "high"
        assert chunk_meta["auto_importance"] == 0.91

    def test_tags_reach_chunks_when_classify_is_enabled_later(
        self, registry, vault, monkeypatch
    ):
        """The dominant real-world shape: a corpus ingested before
        classify-on-write, then re-synced with it on. Chunk bytes barely move,
        so a purely content-triggered propagation would leave most chunks —
        the retrievable unit — tag-dark while the parent looks tagged."""
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        chunk_count = store.get(parent_id)["metadata"]["chunk_count"]
        assert chunk_count >= 2
        assert "content_tags" not in store.get(chunk_doc_id(parent_id, 0))["metadata"]

        # Flag on, and an edit small enough that only the trailing chunk's
        # bytes change — every other chunk takes the skip path.
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note.write_text(_long_markdown() + " tail.")
        sync_corpus(registry, vault, source_system="obsidian")

        parent_meta = store.get(parent_id)["metadata"]
        assert parent_meta["content_tags"]
        for index in range(parent_meta["chunk_count"]):
            meta = store.get(chunk_doc_id(parent_id, index))["metadata"]
            assert meta["content_tags"] == parent_meta["content_tags"]
            assert meta["auto_importance"] == parent_meta["auto_importance"]

    def test_parent_tags_win_on_reput_but_untouched_chunks_keep_theirs(
        self, registry, vault, monkeypatch
    ):
        """Pins the precedence the propagation rests on.

        A chunk that is rewritten takes the parent's tags — the parent is
        authoritative, so parent and chunks can never disagree. A chunk the run
        does not touch keeps its own, because that is where the feedback loop's
        demote signal lives (``apply_noise_tags`` writes ``signal_quality:
        noise`` onto the served item, which is a chunk).
        """
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        last_index = store.get(parent_id)["metadata"]["chunk_count"] - 1
        assert last_index >= 1
        apply_noise_tags(
            [chunk_doc_id(parent_id, 0), chunk_doc_id(parent_id, last_index)], store
        )

        # Head edit: chunk 0 reflows and is re-put, the last chunk does not.
        note.write_text("Edited opening paragraph.\n\n" + _long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        parent_quality = store.get(parent_id)["metadata"]["content_tags"][
            "signal_quality"
        ]
        assert parent_quality != "noise"
        reput = store.get(chunk_doc_id(parent_id, 0))["metadata"]
        assert reput["content_tags"]["signal_quality"] == parent_quality
        skipped = store.get(chunk_doc_id(parent_id, last_index))["metadata"]
        assert skipped["content_tags"]["signal_quality"] == "noise"

    def test_tagged_chunks_still_answer_a_domain_scoped_search(
        self, registry, vault, monkeypatch
    ):
        """Tagging a document must never *hide* it.

        classify-on-write deliberately persists ``content_tags.domain == []``
        (the facet is the only hard-excluding one, so it is not auto-assigned).
        A store that treats an empty facet as a value rather than as absent
        turns propagation into a disappearing act: every chunk of every tagged
        document drops out of every domain-scoped query.
        """
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        note.write_text("Edited opening paragraph.\n\n" + _long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        assert store.get(chunk_doc_id(parent_id, 0))["metadata"]["content_tags"]

        hits = store.search(
            "kubernetes",
            filters={
                "content_tags": {
                    "domain": {"in": ["engineering"]},
                    "signal_quality": {"not_in": ["noise"]},
                }
            },
        )
        assert any(is_chunk_doc_id(hit["doc_id"]) for hit in hits)


class TestMetadataValidationSeam:
    """The ingest seam is where document metadata is validated.

    Shape-preserving by design — see
    :mod:`trellis.schemas.document_metadata`. These tests pin the three
    properties that make partial adoption safe: arbitrary frontmatter still
    stores flat, the only rewrite is the reconciled provenance key, and a
    document that has been rewritten still scores what it scored before.
    """

    def test_arbitrary_frontmatter_stores_flat_and_unchanged(
        self, registry, tmp_path: Path
    ):
        root = tmp_path / "frontmatter"
        root.mkdir()
        (root / "note.md").write_text(
            "---\n"
            "title: Odd Note\n"
            "rating: 4.5\n"
            "aliases:\n  - alt\n"
            "sprint: 14\n"
            "---\n\nBody.\n"
        )
        sync_corpus(registry, root, source_system="obsidian")

        metadata = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note.md")
        )["metadata"]
        assert metadata["title"] == "Odd Note"
        assert metadata["rating"] == 4.5
        assert metadata["aliases"] == ["alt"]
        assert metadata["sprint"] == 14
        assert "custom" not in metadata

    def test_a_frontmatter_domain_resolution_never_reaches_the_row(
        self, registry, tmp_path: Path
    ):
        """Namespaced on the first write and on a re-sync (#1448)."""
        root = tmp_path / "planted"
        root.mkdir()
        note = root / "note.md"
        note.write_text("---\ndomain_resolution:\n  resolved: nowhere\n---\n\nBody.\n")
        doc_id = corpus_doc_id("obsidian", "note.md")
        sync_corpus(registry, root, source_system="obsidian")
        metadata = registry.knowledge.document_store.get(doc_id)["metadata"]
        assert "domain_resolution" not in metadata
        assert metadata["frontmatter_domain_resolution"] == {"resolved": "nowhere"}

        note.write_text(
            "---\ndomain_resolution:\n  resolved: elsewhere\n---\n\nBody two.\n"
        )
        sync_corpus(registry, root, source_system="obsidian")
        metadata = registry.knowledge.document_store.get(doc_id)["metadata"]
        assert "domain_resolution" not in metadata
        assert metadata["frontmatter_domain_resolution"] == {"resolved": "elsewhere"}

    def test_frontmatter_lifecycle_and_evidence_ref_never_reach_the_row(
        self, registry, tmp_path: Path
    ):
        """A note cannot archive itself or name an evidence document, on the
        first write or on a re-sync."""
        root = tmp_path / "pointer-keys"
        root.mkdir()
        note = root / "note.md"
        note.write_text(
            "---\nlifecycle:\n  state: archived\nevidence_ref: doc-elsewhere\n"
            "---\n\nBody.\n"
        )
        doc_id = corpus_doc_id("obsidian", "note.md")
        sync_corpus(registry, root, source_system="obsidian")
        metadata = registry.knowledge.document_store.get(doc_id)["metadata"]
        assert "lifecycle" not in metadata
        assert "evidence_ref" not in metadata
        assert metadata["frontmatter_lifecycle"] == {"state": "archived"}
        assert metadata["frontmatter_evidence_ref"] == "doc-elsewhere"

        note.write_text(
            "---\nlifecycle:\n  state: superseded\n  superseded_by: doc-x\n"
            "---\n\nBody two.\n"
        )
        sync_corpus(registry, root, source_system="obsidian")
        metadata = registry.knowledge.document_store.get(doc_id)["metadata"]
        assert "lifecycle" not in metadata
        assert metadata["frontmatter_lifecycle"] == {
            "state": "superseded",
            "superseded_by": "doc-x",
        }

    def test_a_stored_lifecycle_survives_a_note_that_declares_one(
        self, registry, tmp_path: Path
    ):
        """The row's own lifecycle, written by a governed path, is kept on a
        re-sync whatever the note's frontmatter says."""
        root = tmp_path / "kept"
        root.mkdir()
        note = root / "note.md"
        note.write_text("Body.\n")
        doc_id = corpus_doc_id("obsidian", "note.md")
        sync_corpus(registry, root, source_system="obsidian")
        store = registry.knowledge.document_store
        stored = store.get(doc_id)
        governed = {"state": "archived", "reason": "retention"}
        store.put(
            doc_id, stored["content"], {**stored["metadata"], "lifecycle": governed}
        )

        note.write_text("---\nlifecycle:\n  state: current\n---\n\nBody two.\n")
        sync_corpus(registry, root, source_system="obsidian")
        metadata = store.get(doc_id)["metadata"]
        assert metadata["lifecycle"] == governed
        assert metadata["frontmatter_lifecycle"] == {"state": "current"}

    def test_non_string_title_does_not_break_ingest(self, registry, tmp_path: Path):
        root = tmp_path / "odd-title"
        root.mkdir()
        (root / "year.md").write_text("---\ntitle: 2026\n---\n\nBody.\n")
        report = sync_corpus(registry, root, source_system="obsidian")

        assert report.counts()["ingested"] == 1
        metadata = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "year.md")
        )["metadata"]
        # YAML parses a bare 2026 as an int; the value is preserved verbatim
        # (demoted to `custom`, re-flattened) rather than coerced or dropped.
        assert metadata["title"] == 2026

    def test_foreign_flat_content_type_is_reconciled_on_write(
        self, registry, tmp_path: Path
    ):
        # An operator ``--tag content_type=conversation`` is the same drift the
        # conversation reader used to produce; the seam normalises it.
        root = tmp_path / "tagged"
        root.mkdir()
        (root / "note.md").write_text("Body.\n")
        sync_corpus(
            registry,
            root,
            source_system="obsidian",
            extra_metadata={"content_type": "conversation"},
        )

        metadata = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note.md")
        )["metadata"]
        assert metadata["document_form"] == "conversation"
        assert "content_type" not in metadata

    def test_in_vocabulary_flat_content_type_is_left_alone(
        self, registry, tmp_path: Path
    ):
        root = tmp_path / "faceted"
        root.mkdir()
        (root / "note.md").write_text("Body.\n")
        sync_corpus(
            registry,
            root,
            source_system="obsidian",
            extra_metadata={"content_type": "decision"},
        )

        metadata = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note.md")
        )["metadata"]
        assert metadata["content_type"] == "decision"
        assert "document_form" not in metadata

    def test_ingested_document_scores_breadth_as_it_did_before(
        self, registry, tmp_path: Path
    ):
        # The composed property the rename can actually break: ingest through
        # the seam, read the stored metadata back, put it on a PackItem the way
        # retrieve.strategies does, and score it. "tutorial" is outside the
        # ContentType vocabulary — exactly the case the read-side fallback in
        # evaluate._item_content_type exists for — so the seam rewriting the
        # key must not move the score.
        root = tmp_path / "foreign"
        root.mkdir()
        (root / "note.md").write_text("---\ncontent_type: tutorial\n---\n\nBody.\n")
        sync_corpus(registry, root, source_system="obsidian")

        stored = registry.knowledge.document_store.get(
            corpus_doc_id("obsidian", "note.md")
        )["metadata"]
        assert stored["document_form"] == "tutorial"
        assert "content_type" not in stored

        pack = Pack(
            pack_id="p",
            intent="i",
            items=[
                PackItem(
                    item_id="doc-1",
                    item_type="document",
                    excerpt="Body.",
                    relevance_score=0.5,
                    metadata={"source_strategy": "keyword", **stored},
                )
            ],
        )
        scenario = EvaluationScenario(
            name="s", intent="i", expected_categories=["tutorial"]
        )
        assert BreadthScorer().score(pack, scenario) == 1.0

    def test_chunk_metadata_is_validated_too(self, registry, tmp_path: Path):
        root = tmp_path / "chunked"
        root.mkdir()
        (root / "long.md").write_text(_long_markdown())
        sync_corpus(
            registry,
            root,
            source_system="obsidian",
            extra_metadata={"content_type": "conversation"},
        )

        parent_id = corpus_doc_id("obsidian", "long.md")
        chunk = registry.knowledge.document_store.get(chunk_doc_id(parent_id, 0))
        assert chunk["metadata"]["document_form"] == "conversation"
        assert "content_type" not in chunk["metadata"]
        assert chunk["metadata"]["char_span"][0] == 0


class TestIdempotentResync:
    def test_second_run_over_unchanged_tree_is_zero_writes(self, registry, vault):
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        store = registry.knowledge.document_store
        before = {d["doc_id"]: d["updated_at"] for d in store.list_documents(limit=100)}

        report = sync_corpus(registry, vault, source_system="obsidian")

        counts = report.counts()
        assert counts["skipped_unchanged"] == 3
        assert counts["ingested"] == counts["updated"] == 0
        assert counts["chunks_written"] == 0
        after = {d["doc_id"]: d["updated_at"] for d in store.list_documents(limit=100)}
        assert after == before  # no row was touched
        memory_events = registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED
        )
        assert len(memory_events) == 3  # first run only

    def test_edited_file_reputs_and_reembeds_only_changed_chunks(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        old_count = store.get(parent_id)["metadata"]["chunk_count"]
        chunk0_before = store.get(chunk_doc_id(parent_id, 0))
        vec0_before = registry.knowledge.vector_store.get(chunk_doc_id(parent_id, 0))

        # Append a paragraph: earlier chunk spans are untouched by
        # construction (offsets before the edit point cannot move).
        (vault / "long.md").write_text(
            _long_markdown() + "\n\nA brand new closing paragraph about tubas.\n"
        )
        report = sync_corpus(registry, vault, source_system="obsidian")

        outcome = next(o for o in report.files if o.relpath == "long.md")
        assert outcome.action == "update"
        # Growing the doc bumps chunk_count, so unchanged chunks get a
        # metadata-refresh re-put — but only changed content re-embeds.
        assert outcome.chunks_written == old_count + 1
        chunk0_after = store.get(chunk_doc_id(parent_id, 0))
        assert chunk0_after["content_hash"] == chunk0_before["content_hash"]
        vec0_after = registry.knowledge.vector_store.get(chunk_doc_id(parent_id, 0))
        assert vec0_after["vector"] == vec0_before["vector"]  # not re-embedded
        # The changed tail chunk both exists and is embedded.
        last_id = chunk_doc_id(
            parent_id, store.get(parent_id)["metadata"]["chunk_count"] - 1
        )
        assert "tubas" in store.get(last_id)["content"]
        assert registry.knowledge.vector_store.get(last_id) is not None

    def test_shrunk_document_deletes_orphaned_chunks(self, registry, vault):
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        old_count = store.get(parent_id)["metadata"]["chunk_count"]
        assert old_count >= 2

        (vault / "long.md").write_text("Now a short note.\n")
        sync_corpus(registry, vault, source_system="obsidian")

        parent = store.get(parent_id)
        assert parent["content"] == "Now a short note.\n"
        assert "chunk_count" not in parent["metadata"]
        for index in range(old_count):
            assert store.get(chunk_doc_id(parent_id, index)) is None

    def test_enrichment_added_metadata_survives_an_update(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        store = registry.knowledge.document_store
        stored = store.get(doc_id)
        store.put(
            doc_id,
            stored["content"],
            metadata={**stored["metadata"], "signal_quality": "high"},
        )

        (vault / "note-a.md").write_text("---\ntitle: Note A\n---\n\nEdited body.\n")
        sync_corpus(registry, vault, source_system="obsidian")

        assert store.get(doc_id)["metadata"]["signal_quality"] == "high"

    def test_enrichment_added_chunk_metadata_survives_an_update(self, registry, vault):
        """Chunk re-puts honour the same merge contract as the parent: keys the
        run does not own (an earlier run's operator tags, a chunk-local flag)
        survive instead of being rebuilt away."""
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(
            registry,
            vault,
            source_system="obsidian",
            extra_metadata={"team": "core"},
        )
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        chunk_id = chunk_doc_id(parent_id, 0)
        stored = store.get(chunk_id)
        store.put(
            chunk_id,
            stored["content"],
            metadata={**stored["metadata"], "signal_quality": "high"},
        )

        # Re-ingest without the operator tag — as the parent does, the chunk
        # keeps what this run does not supply.
        (vault / "long.md").write_text(
            "Edited opening paragraph.\n\n" + _long_markdown()
        )
        sync_corpus(registry, vault, source_system="obsidian")

        chunk_meta = store.get(chunk_id)["metadata"]
        assert chunk_meta["signal_quality"] == "high"
        assert chunk_meta["team"] == "core"
        assert store.get(parent_id)["metadata"]["team"] == "core"


class TestBecomingChunkedRetiresTheWholeDocumentVectorRow:
    """A document has whole-document *or* chunk vector rows, never both (#567).

    The shrink direction was already handled — ``_apply_record`` deletes the
    orphaned chunks and re-embeds the whole document. The *grow* direction was
    not: on the unchunked→chunked transition the orphan loop's range is empty
    (``old_chunk_count`` is 0) and the re-embed sits on the other branch, so
    the row an earlier unchunked run wrote survived, still carrying the
    pre-edit embedding and excerpt.
    """

    def _grow_past_the_threshold(self, vault: Path) -> None:
        (vault / "note-a.md").write_text(_long_markdown())

    def test_becoming_chunked_retires_the_whole_document_row(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        vectors = registry.knowledge.vector_store
        # The row this test is about: written because the first run was short.
        assert vectors.get(doc_id) is not None

        self._grow_past_the_threshold(vault)
        sync_corpus(registry, vault, source_system="obsidian")

        count = registry.knowledge.document_store.get(doc_id)["metadata"]["chunk_count"]
        assert count >= 2
        assert vectors.get(doc_id) is None
        for index in range(count):
            assert vectors.get(chunk_doc_id(doc_id, index)) is not None

    def test_the_row_is_retired_even_with_embed_on_ingest_off(
        self, registry, vault, monkeypatch
    ):
        """The delete is not gated on the embed flag.

        A deployment that has since turned embedding off still carries rows an
        earlier run wrote, and the row's *writer* is not always this path — the
        invariant is about the shape of the store, not about who wrote it.
        """
        monkeypatch.delenv(EMBED_ON_INGEST_FLAG, raising=False)
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        vectors = registry.knowledge.vector_store
        assert vectors.get(doc_id) is None
        vectors.upsert(doc_id, _embed("planted by an earlier run"), metadata={})

        self._grow_past_the_threshold(vault)
        sync_corpus(registry, vault, source_system="obsidian")

        assert vectors.get(doc_id) is None

    def test_an_already_chunked_document_drops_a_row_from_another_writer(
        self, registry, vault, monkeypatch
    ):
        """Why the delete is not conditioned on ``old_chunk_count == 0``.

        That reads as the transition and is nearly right, but it assumes this
        path is the only writer that can put a row under a parent id. The
        invariant is a property of the store, so it is enforced on every
        chunked write rather than on the one transition that motivated it.
        """
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        self._grow_past_the_threshold(vault)
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        vectors = registry.knowledge.vector_store
        assert vectors.get(doc_id) is None
        vectors.upsert(doc_id, _embed("written by some other path"), metadata={})

        (vault / "note-a.md").write_text(_long_markdown(("otters", "trombones")))
        sync_corpus(registry, vault, source_system="obsidian")

        assert vectors.get(doc_id) is None

    def test_an_unchunked_document_keeps_its_whole_document_row(
        self, registry, vault, monkeypatch
    ):
        """The dangerous direction. A delete that is not conditioned on the
        chunked branch would wipe the whole-document row of every short
        document in the corpus — the semantic axis's only handle on them."""
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        vectors = registry.knowledge.vector_store
        assert vectors.get(doc_id) is not None

        (vault / "note-a.md").write_text("---\ntitle: Note A\n---\n\nEdited body.\n")
        sync_corpus(registry, vault, source_system="obsidian")

        assert vectors.get(doc_id) is not None

    def test_the_parent_document_itself_survives(self, registry, vault, monkeypatch):
        """Only the *vector* row goes. The parent document stays authoritative:
        it holds the full text, serves the keyword axis, and is what a re-run
        repairs the chunks from."""
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")

        self._grow_past_the_threshold(vault)
        sync_corpus(registry, vault, source_system="obsidian")

        parent = registry.knowledge.document_store.get(doc_id)
        assert parent is not None
        assert parent["content"] == _long_markdown()

    def test_shrinking_back_restores_the_whole_document_row(
        self, registry, vault, monkeypatch
    ):
        """The round trip. Retiring the row on the way up must not cost the
        document its semantic handle on the way back down."""
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        vectors = registry.knowledge.vector_store
        self._grow_past_the_threshold(vault)
        sync_corpus(registry, vault, source_system="obsidian")
        count = registry.knowledge.document_store.get(doc_id)["metadata"]["chunk_count"]

        (vault / "note-a.md").write_text("---\ntitle: Note A\n---\n\nShort again.\n")
        sync_corpus(registry, vault, source_system="obsidian")

        assert vectors.get(doc_id) is not None
        for index in range(count):
            assert vectors.get(chunk_doc_id(doc_id, index)) is None

    def test_a_broken_vector_backend_does_not_abort_the_sync(
        self, registry, vault, monkeypatch
    ):
        """Same graceful-degradation contract the chunk deletes already hold:
        a stale row degrades retrieval, a failed backend must not lose the
        document write that already landed."""
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")

        attempted: list[str] = []
        real = registry.knowledge.vector_store

        class _BrokenDelete:
            def __getattr__(self, name: str) -> Any:
                return getattr(real, name)

            def delete(self, item_id: str) -> bool:
                attempted.append(item_id)
                msg = "vector backend down"
                raise RuntimeError(msg)

        registry.knowledge.vector_store = _BrokenDelete()
        self._grow_past_the_threshold(vault)
        report = sync_corpus(registry, vault, source_system="obsidian")

        assert doc_id in attempted
        assert report.counts()["updated"] == 1
        parent = registry.knowledge.document_store.get(doc_id)
        assert parent["content"] == _long_markdown()

    def test_no_vector_store_is_a_no_op_and_logs_nothing(
        self, registry, vault, monkeypatch
    ):
        """An absent vector store is a configuration, not a failure.

        Routing ``None`` into the ``except`` arm would also "work" — the
        ``AttributeError`` is an ``Exception`` — while writing an exception
        traceback per chunked document on every deployment that runs without
        a vector backend.
        """
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        registry.knowledge.vector_store = None

        self._grow_past_the_threshold(vault)
        with capture_logs() as logs:
            report = sync_corpus(registry, vault, source_system="obsidian")

        assert report.counts()["updated"] == 1
        assert not [e for e in logs if e["event"] == "corpus_vector_delete_failed"]


class TestMoveDetection:
    def test_moved_file_is_rekeyed_not_duplicated(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        old_id = corpus_doc_id("obsidian", "note-a.md")
        content = (vault / "note-a.md").read_text()
        (vault / "note-a.md").unlink()
        (vault / "sub" / "renamed.md").write_text(content)

        report = sync_corpus(registry, vault, source_system="obsidian")

        outcome = next(o for o in report.files if o.relpath == "sub/renamed.md")
        assert outcome.action == "move"
        assert outcome.moved_from == old_id
        store = registry.knowledge.document_store
        assert store.get(old_id) is None
        new_doc = store.get(corpus_doc_id("obsidian", "sub/renamed.md"))
        assert new_doc is not None
        assert new_doc["content"] == content
        assert new_doc["metadata"]["source_path"] == "sub/renamed.md"


class TestPrune:
    def test_vanished_file_is_kept_without_prune(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        (vault / "note-a.md").unlink()
        report = sync_corpus(registry, vault, source_system="obsidian")
        assert report.pruned == []
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        assert registry.knowledge.document_store.get(doc_id) is not None

    def test_prune_deletes_vanished_document_tree(self, registry, vault, monkeypatch):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        count = store.get(parent_id)["metadata"]["chunk_count"]
        assert registry.knowledge.vector_store.get(chunk_doc_id(parent_id, 0))

        (vault / "long.md").unlink()
        report = sync_corpus(registry, vault, source_system="obsidian", prune=True)

        assert [p["doc_id"] for p in report.pruned] == [parent_id]
        assert store.get(parent_id) is None
        for index in range(count):
            cid = chunk_doc_id(parent_id, index)
            assert store.get(cid) is None
            assert registry.knowledge.vector_store.get(cid) is None

    def test_prune_ignores_other_source_systems(self, registry, vault):
        other_root = vault.parent / "other"
        other_root.mkdir()
        (other_root / "keep.md").write_text("Other corpus content.\n")
        sync_corpus(registry, other_root, source_system="wiki")
        sync_corpus(registry, vault, source_system="obsidian", prune=True)
        keep_id = corpus_doc_id("wiki", "keep.md")
        assert registry.knowledge.document_store.get(keep_id) is not None


class TestPruneKeepsWhatItCannotVerify:
    """A prune candidate is deleted only when its source is shown gone (#633)."""

    @pytest.mark.parametrize(
        ("extra", "recorded"),
        [({}, None), ({"source_path": ""}, "")],
        ids=["absent", "empty"],
    )
    def test_row_without_a_source_path_is_withheld(
        self, registry, vault, extra, recorded
    ):
        # An empty source_path joins to the root itself, which is present: read
        # as a path, the row would be kept silently instead of withheld.
        sync_corpus(registry, vault, source_system="t")
        store = registry.knowledge.document_store
        orphan_id = corpus_doc_id("t", "x.md")
        store.put(orphan_id, "Orphan row.", metadata={"source_system": "t", **extra})
        (vault / "note-a.md").unlink()

        report = sync_corpus(registry, vault, source_system="t", prune=True)

        assert [p["doc_id"] for p in report.pruned] == [corpus_doc_id("t", "note-a.md")]
        assert report.prune_withheld == [
            {
                "doc_id": orphan_id,
                "source_path": recorded,
                "detail": "no source_path recorded",
            }
        ]
        assert store.get(orphan_id) is not None

    def test_a_tombstoned_parent_is_withheld_not_pruned(self, registry, vault):
        """A redaction drops ``source_path``, so the corpus check cannot verify
        the parent and withholds it. The #1067 guard in ``_prune_vanished`` is
        for the checks that decide by id, and this pins that it changes nothing
        here."""
        sync_corpus(registry, vault, source_system="t")
        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("t", "note-a.md")
        make_tombstone(store, registry.knowledge.vector_store, parent_id)
        (vault / "note-a.md").unlink()

        report = sync_corpus(registry, vault, source_system="t", prune=True)

        assert report.pruned == []
        assert report.prune_withheld == [
            {
                "doc_id": parent_id,
                "source_path": None,
                "detail": "no source_path recorded",
            }
        ]
        assert [w for w in report.warnings if w["kind"] == "redaction_tombstone"] == []
        assert is_redaction_tombstone(store.get(parent_id))

    def test_missing_root_withholds_every_document(self, registry, vault, tmp_path):
        sync_corpus(registry, vault, source_system="t")
        store = registry.knowledge.document_store
        before = sorted(d["doc_id"] for d in store.list_documents(limit=100))
        vault.rename(tmp_path / "vault-moved")

        report = sync_corpus(registry, vault, source_system="t", prune=True)

        assert report.pruned == []
        assert sorted(e["source_path"] for e in report.prune_withheld) == [
            "note-a.md",
            "sub/note-b.md",
        ]
        for entry in report.prune_withheld:
            assert "root is not a directory" in entry["detail"]
        assert sorted(d["doc_id"] for d in store.list_documents(limit=100)) == before


class TestDryRun:
    def test_dry_run_writes_nothing_but_reports_plan(self, registry, vault):
        (vault / "long.md").write_text(_long_markdown())
        report = sync_corpus(registry, vault, source_system="obsidian", dry_run=True)

        assert report.counts()["ingested"] == 3
        assert next(o.chunk_count for o in report.files if o.relpath == "long.md") >= 2
        assert registry.knowledge.document_store.count() == 0
        memory_events = registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED
        )
        assert memory_events == []
        summary = registry.operational.event_log.get_events(
            event_type=EventType.CORPUS_SYNCED
        )
        assert len(summary) == 1
        assert summary[0].payload["dry_run"] is True

    def test_dry_run_prune_lists_but_keeps_documents(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        (vault / "note-a.md").unlink()
        report = sync_corpus(
            registry, vault, source_system="obsidian", dry_run=True, prune=True
        )
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        assert [p["doc_id"] for p in report.pruned] == [doc_id]
        assert registry.knowledge.document_store.get(doc_id) is not None


class TestNearDuplicates:
    def test_similar_files_warn_but_both_store(self, registry, vault):
        base = "The quarterly report covers revenue, churn and the roadmap. " * 10
        (vault / "dup-1.md").write_text(base)
        (vault / "dup-2.md").write_text(base.replace("roadmap", "Roadmap", 1))

        report = sync_corpus(registry, vault, source_system="obsidian")

        near = [w for w in report.warnings if w["kind"] == "near_duplicate"]
        assert len(near) == 1
        assert near[0]["path"] == "dup-2.md"
        store = registry.knowledge.document_store
        assert store.get(corpus_doc_id("obsidian", "dup-1.md")) is not None
        assert store.get(corpus_doc_id("obsidian", "dup-2.md")) is not None

    def test_equal_similarity_matches_are_listed_by_id(
        self, registry, vault, monkeypatch
    ):
        """A tie is listed by match id, not in the index's set order (#1457)."""
        from trellis.ingest_corpus import sync as sync_module

        real = sync_module.MinHashIndex.query

        def id_descending(self, content, **kwargs):  # type: ignore[no-untyped-def]
            return sorted(real(self, content, **kwargs), key=lambda m: m[0])[::-1]

        monkeypatch.setattr(sync_module.MinHashIndex, "query", id_descending)
        base = "The quarterly report covers revenue, churn and the roadmap. " * 10
        (vault / "dup-a.md").write_text(base)
        (vault / "dup-b.md").write_text(base)
        (vault / "dup-c.md").write_text(base.replace("roadmap", "Roadmap", 1))

        report = sync_corpus(registry, vault, source_system="obsidian")

        near = [
            (w["match_doc_id"], w["similarity"])
            for w in report.warnings
            if w["kind"] == "near_duplicate" and w["path"] == "dup-c.md"
        ]
        assert len(near) == 2
        assert near[0][1] == near[1][1]
        assert [m for m, _ in near] == sorted(m for m, _ in near)

    def test_matches_are_listed_by_similarity_before_id(
        self, registry, vault, monkeypatch
    ):
        """Highest similarity first; the id orders only a tie (#1457).

        The index answers in an order that opposes both keys, so a sort on the
        id alone, or ascending similarity, lists them differently.
        """
        from trellis.ingest_corpus import sync as sync_module

        def scripted(self, content, **kwargs):  # type: ignore[no-untyped-def]
            return [
                ("obsidian:zz-low", 0.81),
                ("obsidian:mm-high", 0.97),
                ("obsidian:aa-mid", 0.9),
                ("obsidian:bb-mid", 0.9),
            ]

        monkeypatch.setattr(sync_module.MinHashIndex, "query", scripted)
        (vault / "only.md").write_text("A note about the quarterly roadmap. " * 5)

        report = sync_corpus(registry, vault, source_system="obsidian")

        near = [
            (w["match_doc_id"], w["similarity"])
            for w in report.warnings
            if w["kind"] == "near_duplicate" and w["path"] == "only.md"
        ]
        assert near == [
            ("obsidian:mm-high", 0.97),
            ("obsidian:aa-mid", 0.9),
            ("obsidian:bb-mid", 0.9),
            ("obsidian:zz-low", 0.81),
        ]


class TestSemanticRetrieval:
    def test_chunks_are_semantically_retrievable_once_embedded(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        (vault / "long.md").write_text(
            _long_markdown(topics=("kubernetes", "grapes", "violins"))
        )
        sync_corpus(registry, vault, source_system="obsidian")

        hits = registry.knowledge.vector_store.query(_embed("violins"), top_k=1)
        assert hits
        top = hits[0]
        parent_id = corpus_doc_id("obsidian", "long.md")
        assert top["item_id"].startswith(f"{parent_id}#chunk-")
        doc = registry.knowledge.document_store.get(top["item_id"])
        assert "violins" in doc["content"]

    def test_short_document_embeds_the_parent_itself(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "sub/note-b.md")
        assert registry.knowledge.vector_store.get(doc_id) is not None


class TestChunkVectorMetadataMirror:
    """#388 — the metadata-only chunk re-put must reach the vector row.

    A vector row's metadata is a snapshot taken at embed time, and
    ``SemanticSearch`` builds its ``PackItem`` from that snapshot rather than
    from the document store. ``_write_chunks`` re-puts an unchanged chunk when
    it is missing a key the parent carries — and deliberately does not
    re-embed it — so before this was fixed the propagated tags landed in the
    document store alone and the semantic axis kept serving the chunk's
    pre-propagation tags. Third site of #338, after ``apply_noise_tags``
    (#343) and the curate/enrich paths (#386).

    Every assertion here is on the **row**, not on a call argument: the whole
    defect class is a mirror nobody performed while every document-store
    assertion still passed.
    """

    @staticmethod
    def _ingest_untagged_then_tag_parent(registry, vault, monkeypatch):
        """The dominant production shape, in three steps.

        1. Sync a long document with classify-on-write *off* — chunks are
           embedded and carry no ``content_tags`` at all.
        2. The enrichment pass tags the parent (a document-store write; the
           parent of a chunked document has no vector row of its own).
        3. A tail edit re-syncs: only the last chunk's bytes change, so every
           earlier chunk takes the ``tags_missing`` re-put — the branch that
           does not re-embed.

        Returns ``(parent_id, chunk_count)``.
        """
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = store.get(parent_id)
        chunk_count = parent["metadata"]["chunk_count"]
        assert chunk_count >= 3
        assert "content_tags" not in store.get(chunk_doc_id(parent_id, 0))["metadata"]

        store.put(
            parent_id,
            parent["content"],
            metadata={
                **parent["metadata"],
                # `signal_quality` is the facet the noise boundary acts on;
                # `importance_scored_at` is the stamp `_apply_importance`
                # requires beside a non-zero `auto_importance`, which is why
                # the two keys are mirrored together and never singly.
                "content_tags": {
                    "signal_quality": "noise",
                    "importance_scored_at": "2026-08-29T00:00:00+00:00",
                },
                "auto_importance": 0.91,
            },
        )

        note.write_text(_long_markdown() + " tail.")
        sync_corpus(registry, vault, source_system="obsidian")
        return parent_id, chunk_count

    def test_metadata_only_reput_mirrors_tags_onto_the_chunk_vector_row(
        self, registry, vault, monkeypatch
    ):
        parent_id, chunk_count = self._ingest_untagged_then_tag_parent(
            registry, vault, monkeypatch
        )
        store = registry.knowledge.document_store
        vectors = registry.knowledge.vector_store

        for index in range(chunk_count):
            cid = chunk_doc_id(parent_id, index)
            doc_meta = store.get(cid)["metadata"]
            row = vectors.get(cid)
            assert row is not None, cid
            # The same predicate the writer enforces, not a hand-rolled twin.
            assert not vector_metadata_diverges(doc_meta, row["metadata"]), cid
            assert row["metadata"]["content_tags"]["signal_quality"] == "noise"
            assert row["metadata"]["auto_importance"] == 0.91

    def test_mirror_is_metadata_only_and_keeps_the_embedding_and_excerpt(
        self, registry, vault, monkeypatch
    ):
        """The mirror is a re-upsert, so it must carry the vector through.

        Re-embedding here would be both a cost and a lie: the chunk's bytes
        did not change. The row's ``content`` excerpt is its own — cut at
        embed time by ``build_vector_row`` — and copying the document bag
        wholesale would clobber it.
        """
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        parent_id = corpus_doc_id("obsidian", "long.md")
        first_chunk = chunk_doc_id(parent_id, 0)
        before = registry.knowledge.vector_store.get(first_chunk)

        store = registry.knowledge.document_store
        parent = store.get(parent_id)
        store.put(
            parent_id,
            parent["content"],
            metadata={**parent["metadata"], "auto_importance": 0.42},
        )
        note.write_text(_long_markdown() + " tail.")
        sync_corpus(registry, vault, source_system="obsidian")

        after = registry.knowledge.vector_store.get(first_chunk)
        assert after["vector"] == before["vector"]
        assert after["metadata"]["content"] == before["metadata"]["content"]
        assert after["metadata"]["doc_id"] == before["metadata"]["doc_id"]
        assert after["metadata"]["created_at"] == before["metadata"]["created_at"]
        assert after["metadata"]["auto_importance"] == 0.42

    def test_demoted_chunks_stop_being_served_by_the_semantic_axis(
        self, registry, vault, monkeypatch
    ):
        """The consequence, end to end.

        ``exclude_noise`` reads ``content_tags.signal_quality`` off the
        ``PackItem``, and on the semantic axis that metadata *is* the vector
        row's snapshot. Un-mirrored, every chunk the parent demoted was still
        served.
        """
        parent_id, chunk_count = self._ingest_untagged_then_tag_parent(
            registry, vault, monkeypatch
        )
        semantic = SemanticSearch(registry.knowledge.vector_store, _embed)
        served = [
            item
            for item in semantic.search("kubernetes grapes violins facts", limit=50)
            if item.item_id.startswith(f"{parent_id}#chunk-")
        ]
        assert len(served) == chunk_count
        assert exclude_noise(served) == []

    def test_document_is_still_written_without_a_vector_store(
        self, registry, vault, monkeypatch
    ):
        """A deployment with no vector store must still propagate tags.

        The document store is the authority; the mirror is a best-effort
        second write. Losing it must never lose the tag.
        """
        registry.knowledge.vector_store = None
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        parent_id, chunk_count = self._ingest_untagged_then_tag_parent(
            registry, vault, monkeypatch
        )
        store = registry.knowledge.document_store
        for index in range(chunk_count):
            meta = store.get(chunk_doc_id(parent_id, index))["metadata"]
            assert meta["content_tags"]["signal_quality"] == "noise"


def test_classify_keys_are_covered_by_the_mirror() -> None:
    """The containment `_write_chunks`' mirror silently depends on.

    `_write_chunks` propagates ``CLASSIFY_METADATA_KEYS`` to chunk documents
    and mirrors with ``sync_vector_metadata``'s **default** key set,
    ``MIRRORED_METADATA_KEYS``. The two are equal today, and the docstring
    said so — but ``CLASSIFY_METADATA_KEYS``' own comment anticipates
    growth ("adding a facet here cannot silently stop propagating"). Add a
    third key there and the chunk document gets it while the vector row
    silently does not: #388 reintroduced, under a docstring asserting it
    cannot happen.

    Containment, not equality, is the real dependency — the mirror may
    legitimately carry keys the classify layer does not write. Fixing a
    failure here by passing ``keys=CLASSIFY_METADATA_KEYS`` would be the
    wrong repair: ``MIRRORED_METADATA_KEYS`` is deliberately narrow about what
    a vector row may receive, and coupling it to the classify layer subverts
    that. Widen the mirror's key set deliberately, or say why the new facet
    is document-only.
    """
    assert set(CLASSIFY_METADATA_KEYS) <= set(MIRRORED_METADATA_KEYS)


class TestVectorMirrorIsObservable:
    """A mirror that silently did nothing must say so (#388).

    The first cut of this fix reported the mirror on a per-document
    ``logger.debug`` line. That is a no-op under the CLI's default config —
    ``configure_stderr_logging`` installs
    ``make_filtering_bound_logger(INFO)``, under which ``debug`` is not
    merely filtered downstream but never constructed — so a corpus sync
    could propagate tags to thousands of chunk documents, mirror none of
    them, and say nothing at any visible level. Which is #338's failure
    wearing a fixed label.

    It is now one run-level line at a level that fires, and the count it
    reports is paired with the only denominator it *can* be a fraction of.
    """

    def test_absent_vector_store_warns_and_names_the_repair(
        self, registry, vault, monkeypatch
    ):
        registry.knowledge.vector_store = None
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        with capture_logs() as logs:
            TestChunkVectorMetadataMirror._ingest_untagged_then_tag_parent(
                registry, vault, monkeypatch
            )

        warnings = [
            entry
            for entry in logs
            if entry["event"] == "corpus_sync_vector_mirror_unavailable"
        ]
        assert len(warnings) == 1, "exactly one run-level line, not one per document"
        assert warnings[0]["log_level"] == "warning"
        assert warnings[0]["metadata_only_writes"] > 0
        # Loud is not enough — it has to be actionable.
        assert "resync-vector-metadata" in warnings[0]["consequence"]

    def test_mirror_count_is_reported_against_its_own_denominator(
        self, registry, vault, monkeypatch
    ):
        """``chunks_written`` is *not* the denominator of ``rows_synced``.

        Only the metadata-only branch can mirror, so pairing the mirror
        count with the total chunks written would print two numbers that
        look like a ratio and are not — a first sync that legitimately
        re-embeds every chunk would read ``N written, 0 synced`` and look
        broken.
        """
        with capture_logs() as logs:
            _, chunk_count = (
                TestChunkVectorMetadataMirror._ingest_untagged_then_tag_parent(
                    registry, vault, monkeypatch
                )
            )

        lines = [
            entry for entry in logs if entry["event"] == "corpus_sync_vector_mirror"
        ]
        assert len(lines) == 1
        # The level, not just the event. `capture_logs` swaps the processor
        # chain but leaves `wrapper_class` alone, so under pytest the bound
        # logger is `BoundLoggerFilteringAtNotset` and records `debug` too —
        # which means every assertion above passes just as well against the
        # `logger.debug` this fix exists to remove. Verified: flipping it
        # back leaves the rest of this class green. The sibling test asserts
        # `"warning"` for the same reason.
        assert lines[0]["log_level"] == "info"

        # Every chunk but the one whose bytes changed took the mirror path,
        # and every one of those was mirrored.
        assert lines[0]["metadata_only_writes"] == chunk_count - 1
        assert lines[0]["rows_synced"] == chunk_count - 1
        assert lines[0]["rows_absent"] == 0

    def test_a_run_with_nothing_to_mirror_stays_quiet(
        self, registry, vault, monkeypatch
    ):
        """A zero line on every sync trains the reader to skip it."""
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        (vault / "long.md").write_text(_long_markdown())
        with capture_logs() as logs:
            sync_corpus(registry, vault, source_system="obsidian")

        assert not [
            entry
            for entry in logs
            if entry["event"].startswith("corpus_sync_vector_mirror")
        ]

    def test_absent_rows_are_counted_apart_from_failed_mirrors(
        self, registry, vault, monkeypatch
    ):
        """``rows_synced=0`` must not read the same for two opposite causes.

        With embed-on-ingest off no chunk has a vector row at all — the
        expected, harmless case. Without ``rows_absent`` that is
        indistinguishable in the log from every mirror throwing, which is an
        outage. The vector store is present, so the WARNING branch does not
        fire and this line is the only report there is.
        """
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = store.get(parent_id)
        chunk_count = parent["metadata"]["chunk_count"]
        store.put(
            parent_id,
            parent["content"],
            metadata={**parent["metadata"], "auto_importance": 0.42},
        )

        note.write_text(_long_markdown() + " tail.")
        with capture_logs() as logs:
            sync_corpus(registry, vault, source_system="obsidian")

        lines = [
            entry for entry in logs if entry["event"] == "corpus_sync_vector_mirror"
        ]
        assert len(lines) == 1
        assert lines[0]["rows_synced"] == 0
        assert lines[0]["rows_absent"] == chunk_count - 1


class TestDemoteSurvivesAChunkCountChange:
    """A metadata-only re-put must not undo `apply_noise_tags` (#395-B1).

    The trigger and the write disagreed. `tags_missing` is missing-only —
    and the docstring promised the write was too — but the metadata dict
    splatted the parent's *whole* tag bag over the chunk's own on every
    path. `count_stale` alone is enough to reach it, and it fires on every
    byte-identical chunk of any document whose chunk count moved: append one
    section to a note and every earlier chunk was re-put with the parent's
    `signal_quality` over its own.

    This was pre-existing in the document store. What made it worth blocking
    a PR over is that mirroring the re-put onto the vector row carried it to
    the copy `SemanticSearch` actually serves — before the mirror the demote
    still held there, which is where it mattered.
    """

    @staticmethod
    def _sync(registry, vault, topics):
        (vault / "long.md").write_text(_long_markdown(topics=topics))
        sync_corpus(registry, vault, source_system="obsidian")

    def test_a_demoted_chunk_keeps_its_demote_when_the_chunk_count_moves(
        self, registry, vault, monkeypatch
    ):
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        self._sync(registry, vault, ("kubernetes", "grapes", "violins"))

        store = registry.knowledge.document_store
        vectors = registry.knowledge.vector_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        demoted = chunk_doc_id(parent_id, 0)

        # The feedback loop demotes the *served* item, which is a chunk. Both
        # stores agree on `noise` before the re-sync (#343 fixed that half).
        apply_noise_tags([demoted], store, vector_store=vectors)
        assert store.get(demoted)["metadata"]["content_tags"]["signal_quality"] == (
            "noise"
        )
        assert vectors.get(demoted)["metadata"]["content_tags"]["signal_quality"] == (
            "noise"
        )
        parent_quality = store.get(parent_id)["metadata"]["content_tags"][
            "signal_quality"
        ]
        assert parent_quality != "noise", (
            "the parent must disagree with the chunk, or nothing is proved"
        )

        # Append sections: chunk 0's bytes are untouched, but chunk_count
        # moves, so `count_stale` re-puts it.
        before_count = store.get(parent_id)["metadata"]["chunk_count"]
        self._sync(
            registry,
            vault,
            ("kubernetes", "grapes", "violins", "sourdough", "kayaks"),
        )
        assert store.get(parent_id)["metadata"]["chunk_count"] > before_count

        # The demote survives in both stores.
        assert store.get(demoted)["metadata"]["content_tags"]["signal_quality"] == (
            "noise"
        )
        assert vectors.get(demoted)["metadata"]["content_tags"]["signal_quality"] == (
            "noise"
        )

    def test_the_demoted_chunk_is_still_withheld_from_the_semantic_axis(
        self, registry, vault, monkeypatch
    ):
        """The consequence, on the axis the mirror exists to reach."""
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        self._sync(registry, vault, ("kubernetes", "grapes", "violins"))
        parent_id = corpus_doc_id("obsidian", "long.md")
        apply_noise_tags(
            [chunk_doc_id(parent_id, 0)],
            registry.knowledge.document_store,
            vector_store=registry.knowledge.vector_store,
        )
        self._sync(
            registry,
            vault,
            ("kubernetes", "grapes", "violins", "sourdough", "kayaks"),
        )

        semantic = SemanticSearch(registry.knowledge.vector_store, _embed)
        served = [
            item
            for item in semantic.search("kubernetes grapes violins facts", limit=50)
            if item.item_id.startswith(f"{parent_id}#chunk-")
        ]
        kept = exclude_noise(served)
        assert len(kept) == len(served) - 1
        assert chunk_doc_id(parent_id, 0) not in {item.item_id for item in kept}

    def test_a_missing_key_is_still_filled_on_the_same_path(
        self, registry, vault, monkeypatch
    ):
        """The repair must not disable the propagation #388 exists for.

        Gap-fill and overwrite are different operations. A chunk that lacks
        `content_tags` entirely still receives the parent's.
        """
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        self._sync(registry, vault, ("kubernetes", "grapes", "violins"))
        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        assert "content_tags" not in store.get(chunk_doc_id(parent_id, 0))["metadata"]

        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        self._sync(
            registry,
            vault,
            ("kubernetes", "grapes", "violins", "sourdough", "kayaks"),
        )
        parent_tags = store.get(parent_id)["metadata"]["content_tags"]
        for index in range(store.get(parent_id)["metadata"]["chunk_count"]):
            meta = store.get(chunk_doc_id(parent_id, index))["metadata"]
            assert meta["content_tags"] == parent_tags


class TestChunkRefreshPreservesRecency:
    """``_write_chunks``' one ``put`` serves two branches, so the flag is
    conditional (#406).

    A chunk re-put on ``count_stale`` or ``tags_missing`` alone is
    metadata-only by the code's own label — the bytes are identical and it
    deliberately does not re-embed — so it must not re-date the row. A chunk
    whose content genuinely changed *is* modified and must bump. Both halves
    are pinned, because an unconditional ``preserve_updated_at=True`` is as
    wrong as omitting the flag and is the obvious way to get this wrong while
    the first test stays green.

    Widest of the five by row count — chunks are 56% of the corpus and the
    trigger fires for **every** chunk of any document whose parent gained tags
    or whose chunk count moved — but narrowest by *consumer*, and only the
    keyword axis is pinned here. ``mutate.retention``'s age gate is not
    reachable: no in-tree writer puts a ``superseded`` / ``deprecated`` /
    ``draft`` lifecycle on a chunk row, and the states that do occur return
    before the gate. ``retrieve.file_context`` skips chunk rows outright
    (``is_chunk_doc_id``), so ``newest_item_at`` never sees one.

    Both of those are universal negatives over *writers*, which is the shape
    of claim this issue keeps getting wrong — so they are stated, not
    asserted. Unlike the branch-order premise in
    ``tests/unit/mutate/test_retention_handler.py`` there is nothing local to
    pin them against short of inventing the writer they deny.
    """

    @classmethod
    def _sync_then_tag_parent_and_edit_the_tail(cls, registry, vault, monkeypatch):
        """The production shape, with an exact clock on each of the two syncs.

        1. Sync a long document a year ago — six chunks, no ``content_tags``.
        2. The enrichment pass tags the parent (a document-store write; the
           parent of a chunked document has no vector row of its own).
        3. Today, append a few bytes. Only the *last* chunk's content moves —
           offsets before the edit point cannot — and the chunk count is
           unchanged, so every earlier chunk takes the ``tags_missing``
           metadata-only re-put and the last takes the content-changed one.

        Returns ``(parent_id, chunk_count, before_stamps, t0, t1)``.
        """
        from datetime import timedelta

        clock = fake_document_clock(monkeypatch)
        t1 = clock["now"]
        t0 = t1 - timedelta(days=365)

        clock["now"] = t0
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        parent = store.get(parent_id)
        chunk_count = parent["metadata"]["chunk_count"]
        assert chunk_count >= 3
        before = {i: store.get(chunk_doc_id(parent_id, i)) for i in range(chunk_count)}
        assert all(d["updated_at"] == t0.isoformat() for d in before.values())

        store.put(
            parent_id,
            parent["content"],
            metadata={
                **parent["metadata"],
                "content_tags": {"signal_quality": "standard"},
                "auto_importance": 0.91,
            },
        )

        clock["now"] = t1
        note.write_text(_long_markdown() + " tail.")
        report = sync_corpus(registry, vault, source_system="obsidian")

        outcome = next(o for o in report.files if o.relpath == "long.md")
        # Every chunk took the put — none hit the `continue`. Without this the
        # tests below could pass by nothing having happened at all.
        assert outcome.chunks_written == chunk_count
        # And the count did not move, so the last chunk is an *update*. On an
        # insert `preserve_updated_at` is documented as ignored, which would
        # make the bump half of this class vacuous.
        assert store.get(parent_id)["metadata"]["chunk_count"] == chunk_count
        return parent_id, chunk_count, before, t0, t1

    def test_metadata_only_chunk_refresh_keeps_the_prior_updated_at(
        self, registry, vault, monkeypatch
    ):
        """Fails against a call site that omits the flag entirely."""
        parent_id, chunk_count, before, t0, _t1 = (
            self._sync_then_tag_parent_and_edit_the_tail(registry, vault, monkeypatch)
        )
        store = registry.knowledge.document_store

        for index in range(chunk_count - 1):
            cid = chunk_doc_id(parent_id, index)
            after = store.get(cid)
            # The refresh landed — the parent's tags reached the chunk...
            assert after["metadata"]["content_tags"]["signal_quality"] == "standard"
            # ...on bytes that did not change...
            assert after["content_hash"] == before[index]["content_hash"]
            # ...so the row must not claim to have been modified.
            assert after["updated_at"] == t0.isoformat(), cid

    def test_a_content_changed_chunk_still_bumps_updated_at(
        self, registry, vault, monkeypatch
    ):
        """Fails against an *unconditional* ``preserve_updated_at=True``.

        The complement of the test above, and the reason the fix is
        ``preserve_updated_at=not content_changed`` rather than a constant. A
        rewritten chunk is a genuinely newer document and the recency decay
        should say so; freezing its stamp would make an edited note age from
        the day it was first ingested.
        """
        parent_id, chunk_count, before, _t0, t1 = (
            self._sync_then_tag_parent_and_edit_the_tail(registry, vault, monkeypatch)
        )
        store = registry.knowledge.document_store

        last = chunk_doc_id(parent_id, chunk_count - 1)
        after = store.get(last)
        assert after["content_hash"] != before[chunk_count - 1]["content_hash"]
        assert after["updated_at"] == t1.isoformat()

    def test_the_edited_parent_itself_bumps_updated_at(
        self, registry, vault, monkeypatch
    ):
        """Fails against ``preserve_updated_at=True`` at ``_apply_record``.

        The parent's write is the one site in this module whose flag is a
        constant, and the constant is ``False`` because ``_apply_record`` runs
        only for ``new`` / ``update`` / ``move`` — a ``skip`` returns before
        it, so every put it makes carries changed bytes. #630 makes the seam
        require that constant to be written down; this is the half the
        signature cannot check, that the value written is the right one.
        Before this test, flipping it to ``True`` survived the full suite: the
        two tests above read the *chunk* rows, and an edited parent frozen at
        its first-ingest stamp is exactly the ageing defect #406 fixed for
        chunks, one row up.
        """
        parent_id, _chunk_count, _before, t0, t1 = (
            self._sync_then_tag_parent_and_edit_the_tail(registry, vault, monkeypatch)
        )
        store = registry.knowledge.document_store

        after = store.get(parent_id)
        # The parent row holds the edited bytes, so this put was an update...
        assert after["content"].endswith(" tail.")
        # ...and an update of the content must move the row's own clock.
        assert after["updated_at"] == t1.isoformat()
        assert after["updated_at"] != t0.isoformat()


class TestRedactionTombstones:
    """A sync must not undo a redaction (#1034).

    A tombstone's blanked content never matches its file's hash, so an
    unchanged file planned as an update and wrote the redacted text back.
    """

    def test_an_unchanged_file_does_not_resurrect_a_redacted_note(
        self, registry, vault
    ):
        """Defective subject: drop the ``_plan_record`` skip and the note's
        text is written back by the next sync."""
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        docs = registry.knowledge.document_store
        make_tombstone(docs, registry.knowledge.vector_store, doc_id)

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert is_redaction_tombstone(docs.get(doc_id))
        assert docs.get(doc_id)["content"] == ""
        assert {
            "kind": "redaction_tombstone",
            "path": "note-a.md",
            "doc_id": doc_id,
        } in report.warnings
        assert report.counts()["ingested"] == 0
        assert report.counts()["updated"] == 0

    def test_an_edited_file_does_not_resurrect_a_redacted_note(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        doc_id = corpus_doc_id("obsidian", "note-a.md")
        docs = registry.knowledge.document_store
        make_tombstone(docs, registry.knowledge.vector_store, doc_id)
        (vault / "note-a.md").write_text("Alpha content, edited after the redaction.\n")

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert is_redaction_tombstone(docs.get(doc_id))
        assert [w["kind"] for w in report.warnings] == ["redaction_tombstone"]

    def test_the_other_notes_still_sync(self, registry, vault):
        sync_corpus(registry, vault, source_system="obsidian")
        make_tombstone(
            registry.knowledge.document_store,
            registry.knowledge.vector_store,
            corpus_doc_id("obsidian", "note-a.md"),
        )
        (vault / "sub" / "note-b.md").write_text("Beta content, revised.\n")

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert report.counts()["updated"] == 1
        assert (
            "revised"
            in registry.knowledge.document_store.get(
                corpus_doc_id("obsidian", "sub/note-b.md")
            )["content"]
        )

    def test_a_redacted_chunk_is_skipped_when_its_parent_is_rewritten(
        self, registry, vault
    ):
        """A redaction can name a chunk without its parent, so the parent's own
        skip does not cover it."""
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        chunk_id = chunk_doc_id(parent_id, 0)
        docs = registry.knowledge.document_store
        make_tombstone(docs, registry.knowledge.vector_store, chunk_id)
        (vault / "long.md").write_text(_long_markdown() + "\n\nA closing paragraph.\n")

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert is_redaction_tombstone(docs.get(chunk_id))
        assert not is_redaction_tombstone(docs.get(parent_id))
        assert {
            "kind": "redaction_tombstone",
            "path": "long.md",
            "doc_id": chunk_id,
        } in report.warnings

    def test_a_redacted_chunk_survives_a_shrink_and_a_regrow(self, registry, vault):
        """Shrinking the file used to delete the tombstone as an orphan, so the
        file growing back recreated the chunk with the redacted text.

        Defective subject: drop the tombstone ``continue`` in ``_apply_record``'s
        shrink loop, and the chunk row is gone after the shrink and comes back
        as live text after the regrow.
        """
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        docs = registry.knowledge.document_store
        count = docs.get(parent_id)["metadata"]["chunk_count"]
        assert count >= 3
        last_id = chunk_doc_id(parent_id, count - 1)
        make_tombstone(docs, registry.knowledge.vector_store, last_id)

        (vault / "long.md").write_text(_long_markdown(topics=("kubernetes", "grapes")))
        shrunk = sync_corpus(registry, vault, source_system="obsidian")

        assert docs.get(parent_id)["metadata"]["chunk_count"] < count
        assert is_redaction_tombstone(docs.get(last_id))
        assert {
            "kind": "redaction_tombstone",
            "path": "long.md",
            "doc_id": last_id,
        } in shrunk.warnings

        (vault / "long.md").write_text(_long_markdown())
        regrown = sync_corpus(registry, vault, source_system="obsidian")

        assert docs.get(parent_id)["metadata"]["chunk_count"] == count
        assert is_redaction_tombstone(docs.get(last_id))
        assert docs.get(last_id)["content"] == ""
        assert {
            "kind": "redaction_tombstone",
            "path": "long.md",
            "doc_id": last_id,
        } in regrown.warnings
        # The chunks that were not redacted shrink and regrow as before.
        assert docs.get(chunk_doc_id(parent_id, count - 2))["content"] != ""


class TestRedactedChunksSurviveMoveAndPrune:
    """A move and a prune delete a document's chunk rows, and a redacted chunk
    is not one to delete (#1034).

    Deleting it loses the tombstone, so the file coming back under the old path
    would write the redacted text under the same chunk id with nothing to refuse
    it. The orphan loop already leaves such a row alone; these two deleters
    did not. A redacted *parent* is a different case: a prune keeps it (#1067,
    ``TestPruneKeepsWhatItCannotVerify``), and a move deletes the old tree
    as before.
    """

    @pytest.fixture(params=["middle", "last"])
    def position(self, request) -> str:
        """Which chunk is redacted: an off-by-one over the chunk range spares
        the middle one and deletes the last."""
        return request.param

    @staticmethod
    def _chunked_note(registry, vault: Path, position: str) -> tuple[str, int, str]:
        """Sync a chunked note and redact one chunk; return the ids."""
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        docs = registry.knowledge.document_store
        count = docs.get(parent_id)["metadata"]["chunk_count"]
        assert count >= 3
        redacted_id = chunk_doc_id(parent_id, 1 if position == "middle" else count - 1)
        make_tombstone(docs, registry.knowledge.vector_store, redacted_id)
        return parent_id, count, redacted_id

    @staticmethod
    def _tombstone_warnings(report) -> list[dict[str, Any]]:
        return [w for w in report.warnings if w["kind"] == "redaction_tombstone"]

    def test_a_redacted_chunk_survives_a_move(self, registry, vault, position):
        """Defective subject: drop the tombstone skip in ``_delete_document_tree``
        and the old chunk row is gone after the rename, so the file coming back
        under its old path writes the redacted text under the same id."""
        parent_id, count, redacted_id = self._chunked_note(registry, vault, position)
        docs = registry.knowledge.document_store
        (vault / "long.md").rename(vault / "sub" / "moved.md")

        report = sync_corpus(registry, vault, source_system="obsidian")

        moved = next(o for o in report.files if o.relpath == "sub/moved.md")
        assert moved.action == "move"
        assert moved.moved_from == parent_id
        assert is_redaction_tombstone(docs.get(redacted_id))
        assert docs.get(redacted_id)["content"] == ""
        assert docs.get(parent_id) is None
        for index in range(count):
            if chunk_doc_id(parent_id, index) != redacted_id:
                assert docs.get(chunk_doc_id(parent_id, index)) is None
        assert self._tombstone_warnings(report) == [
            {"kind": "redaction_tombstone", "path": "long.md", "doc_id": redacted_id}
        ]
        new_parent_id = corpus_doc_id("obsidian", "sub/moved.md")
        assert docs.get(new_parent_id)["metadata"]["chunk_count"] == count
        for index in range(count):
            assert docs.get(chunk_doc_id(new_parent_id, index))["content"] != ""

    def test_the_old_path_coming_back_still_does_not_refill_the_chunk(
        self, registry, vault, position
    ):
        _parent_id, _count, redacted_id = self._chunked_note(registry, vault, position)
        docs = registry.knowledge.document_store
        (vault / "long.md").rename(vault / "sub" / "moved.md")
        sync_corpus(registry, vault, source_system="obsidian")

        (vault / "long.md").write_text(_long_markdown())
        back = sync_corpus(registry, vault, source_system="obsidian")

        assert is_redaction_tombstone(docs.get(redacted_id))
        assert docs.get(redacted_id)["content"] == ""
        assert {
            "kind": "redaction_tombstone",
            "path": "long.md",
            "doc_id": redacted_id,
        } in back.warnings

    def test_a_redacted_chunk_survives_a_prune(self, registry, vault, position):
        """Defective subject: drop the tombstone skip in ``_delete_document_tree``
        and the prune deletes the tombstone with the rest of the tree."""
        parent_id, count, redacted_id = self._chunked_note(registry, vault, position)
        docs = registry.knowledge.document_store
        (vault / "long.md").unlink()

        report = sync_corpus(registry, vault, source_system="obsidian", prune=True)

        assert [p["doc_id"] for p in report.pruned] == [parent_id]
        assert is_redaction_tombstone(docs.get(redacted_id))
        assert docs.get(redacted_id)["content"] == ""
        assert docs.get(parent_id) is None
        for index in range(count):
            if chunk_doc_id(parent_id, index) != redacted_id:
                assert docs.get(chunk_doc_id(parent_id, index)) is None
        assert self._tombstone_warnings(report) == [
            {"kind": "redaction_tombstone", "path": "long.md", "doc_id": redacted_id}
        ]

    def test_a_dry_run_prune_deletes_nothing_and_predicts_the_warning(
        self, registry, vault, position
    ):
        """Defective subject: let the dry-run branch call the deleter and rows
        vanish; drop the prediction and the warning is missing from the plan."""
        parent_id, count, redacted_id = self._chunked_note(registry, vault, position)
        docs = registry.knowledge.document_store
        rows_before = docs.count()
        (vault / "long.md").unlink()

        report = sync_corpus(
            registry, vault, source_system="obsidian", prune=True, dry_run=True
        )

        assert [p["doc_id"] for p in report.pruned] == [parent_id]
        assert docs.count() == rows_before
        assert docs.get(parent_id) is not None
        for index in range(count):
            assert docs.get(chunk_doc_id(parent_id, index)) is not None
        assert self._tombstone_warnings(report) == [
            {"kind": "redaction_tombstone", "path": "long.md", "doc_id": redacted_id}
        ]

    def test_a_move_and_a_prune_with_no_tombstone_warn_of_nothing(
        self, registry, vault
    ):
        (vault / "long.md").write_text(_long_markdown())
        (vault / "gone.md").write_text(_long_markdown(topics=("tulips", "anchors")))
        sync_corpus(registry, vault, source_system="obsidian")
        docs = registry.knowledge.document_store
        gone_id = corpus_doc_id("obsidian", "gone.md")
        gone_count = docs.get(gone_id)["metadata"]["chunk_count"]
        (vault / "long.md").rename(vault / "sub" / "moved.md")
        (vault / "gone.md").unlink()

        report = sync_corpus(registry, vault, source_system="obsidian", prune=True)

        assert [p["doc_id"] for p in report.pruned] == [gone_id]
        assert self._tombstone_warnings(report) == []
        assert docs.get(gone_id) is None
        for index in range(gone_count):
            assert docs.get(chunk_doc_id(gone_id, index)) is None


class TestAStoredParentIsNotALandedRecord:
    """The parent is written before its chunks, so a matching hash proves little.

    A run that dies between two chunk writes leaves a parent whose hash matches
    the source and chunks that are missing or still the previous version's.
    :func:`record_landed` reads those rows, so the next sync writes the record
    again instead of skipping it as stored.
    """

    @staticmethod
    def _fail_chunk(monkeypatch: pytest.MonkeyPatch, index: int) -> None:
        import trellis.ingest_corpus.sync as sync_module

        real = sync_module.put_document

        def flaky(doc_store, vector_store, doc_id, *args, **kwargs):  # type: ignore[no-untyped-def]
            if doc_id.endswith(f"#chunk-{index}"):
                msg = "transient store error"
                raise RuntimeError(msg)
            return real(doc_store, vector_store, doc_id, *args, **kwargs)

        monkeypatch.setattr(sync_module, "put_document", flaky)

    @staticmethod
    def _assert_consistent(store, parent_id: str, topics: tuple[str, ...]) -> None:
        parent = store.get(parent_id)
        assert parent["content"] == _long_markdown(topics)
        count = parent["metadata"]["chunk_count"]
        assert count >= 3
        rows = [store.get(chunk_doc_id(parent_id, i)) for i in range(count)]
        assert all(row is not None for row in rows)
        text = "".join(row["content"] for row in rows)
        assert all(topic in text for topic in topics)
        stale = {"kubernetes", "grapes", "violins"} - set(topics)
        assert not any(old in text for old in stale)
        assert store.get(chunk_doc_id(parent_id, count)) is None

    def test_a_new_document_whose_second_chunk_fails_is_written_in_full_by_the_rerun(
        self, registry, vault, monkeypatch
    ):
        (vault / "long.md").write_text(_long_markdown())
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store

        with monkeypatch.context() as patch:
            self._fail_chunk(patch, 1)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")
        assert store.get(parent_id) is not None
        assert store.get(chunk_doc_id(parent_id, 1)) is None

        report = sync_corpus(registry, vault, source_system="obsidian")

        long_file = next(f for f in report.files if f.relpath == "long.md")
        assert long_file.action == "update"
        self._assert_consistent(store, parent_id, ("kubernetes", "grapes", "violins"))

    def test_an_edit_that_dies_part_way_through_its_chunks_is_repaired_by_the_rerun(
        self, registry, vault, monkeypatch
    ):
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        edited = ("pears", "plums", "cellos")
        (vault / "long.md").write_text(_long_markdown(edited))
        with monkeypatch.context() as patch:
            self._fail_chunk(patch, 3)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")
        # The state the retry meets: the new parent, a new chunk 1, an old chunk 3.
        assert store.get(parent_id)["content"] == _long_markdown(edited)
        assert "pears" in store.get(chunk_doc_id(parent_id, 1))["content"]
        assert "grapes" in store.get(chunk_doc_id(parent_id, 3))["content"]

        report = sync_corpus(registry, vault, source_system="obsidian")

        long_file = next(f for f in report.files if f.relpath == "long.md")
        assert long_file.action == "update"
        self._assert_consistent(store, parent_id, edited)

    def test_an_edit_that_dies_and_is_reverted_ends_as_the_old_text(
        self, registry, vault, monkeypatch
    ):
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        (vault / "long.md").write_text(_long_markdown(("pears", "plums", "cellos")))
        with monkeypatch.context() as patch:
            self._fail_chunk(patch, 3)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")

        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")

        self._assert_consistent(store, parent_id, ("kubernetes", "grapes", "violins"))
        again = sync_corpus(registry, vault, source_system="obsidian")
        assert again.counts()["skipped_unchanged"] == 3

    def test_a_clean_resync_of_a_chunked_corpus_writes_nothing_and_emits_nothing(
        self, registry, vault, monkeypatch
    ):
        import trellis.ingest_corpus.sync as sync_module

        (vault / "long.md").write_text(_long_markdown())
        first = sync_corpus(registry, vault, source_system="obsidian")
        assert first.counts()["ingested"] == 3
        events = registry.operational.event_log
        before_events = len(events.get_events(limit=1000))
        before_rows = sorted(
            (d["doc_id"], d["updated_at"])
            for d in registry.knowledge.document_store.list_documents(limit=1000)
        )
        writes: list[str] = []
        real = sync_module.put_document

        def spy(doc_store, vector_store, doc_id, *args, **kwargs):  # type: ignore[no-untyped-def]
            writes.append(doc_id)
            return real(doc_store, vector_store, doc_id, *args, **kwargs)

        monkeypatch.setattr(sync_module, "put_document", spy)
        second = sync_corpus(registry, vault, source_system="obsidian")

        assert writes == []
        assert second.counts()["skipped_unchanged"] == 3
        assert second.counts()["ingested"] == second.counts()["updated"] == 0
        assert sum(f.chunks_written for f in second.files) == 0
        # Only the sync's own summary event is new.
        assert len(events.get_events(limit=1000)) == before_events + 1
        assert (
            sorted(
                (d["doc_id"], d["updated_at"])
                for d in registry.knowledge.document_store.list_documents(limit=1000)
            )
            == before_rows
        )

    def test_a_restricted_documents_chunks_are_never_served_to_an_internal_caller(
        self, registry, monkeypatch
    ):
        """At every write boundary, so a chunk never lands before its parent."""
        import trellis.ingest_corpus.sync as sync_module
        from trellis.ingest_corpus.models import SyncRecord
        from trellis.ingest_corpus.sync import sync_records
        from trellis.retrieve.pack_builder import PackBuilder
        from trellis.retrieve.strategies import KeywordSearch

        docs = registry.knowledge.document_store

        def internal_pack() -> list[str]:
            builder = PackBuilder(strategies=[KeywordSearch(docs)], document_store=docs)
            return [
                i.item_id
                for i in builder.build("kubernetes", clearance="internal").items
            ]

        seen: list[tuple[str, list[str]]] = []
        real = sync_module.put_document

        def spy(doc_store, vector_store, doc_id, *args, **kwargs):  # type: ignore[no-untyped-def]
            out = real(doc_store, vector_store, doc_id, *args, **kwargs)
            seen.append((doc_id, internal_pack()))
            return out

        monkeypatch.setattr(sync_module, "put_document", spy)
        record = SyncRecord(
            doc_id="corpus:obsidian:secret",
            source_key="secret.md",
            content=_long_markdown(),
            handler_metadata={"data_classification": {"sensitivity": "restricted"}},
        )
        sync_records(
            registry,
            [record],
            source_system="obsidian",
            id_prefix="corpus:obsidian:",
            root_label="vault",
            requested_by="test",
        )

        assert len(seen) >= 4  # the parent and at least three chunks
        assert [pack for _, pack in seen] == [[] for _ in seen]
        assert seen[0][0] == "corpus:obsidian:secret"
        assert (
            PackBuilder(strategies=[KeywordSearch(docs)], document_store=docs)
            .build("kubernetes", clearance="restricted")
            .items
        )


def _topics(prefix: str, count: int) -> tuple[str, ...]:
    """*count* topic words that no other prefix shares, one section each."""
    return tuple(f"{prefix}{chr(ord('a') + i)}" for i in range(count))


def _chunk_ids(store, parent_id: str) -> list[str]:
    """The stored chunk ids of *parent_id*, in chunk order."""
    prefix = f"{parent_id}#chunk-"
    return sorted(
        (
            d["doc_id"]
            for d in store.list_documents(limit=1000)
            if d["doc_id"].startswith(prefix)
        ),
        key=lambda doc_id: int(doc_id.removeprefix(prefix)),
    )


class TestAShrunkDocumentLeavesNoSurplusChunks:
    """A run that dies after writing the shrunk parent has lost the old count.

    The parent is written first and carries ``chunk_count``, so by the time the
    orphan delete is reached the number it ranged over is the *new* one and the
    rows past it are no longer declared by anything. A retry has to find them
    by looking, and has to know there is something to find.
    """

    @staticmethod
    def _seed_long_then_shrink(registry, vault, monkeypatch):
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        parent_id = corpus_doc_id("obsidian", "long.md")
        store = registry.knowledge.document_store
        note.write_text(_long_markdown(_topics("oldword", 18)))
        sync_corpus(registry, vault, source_system="obsidian")
        before = _chunk_ids(store, parent_id)
        assert len(before) >= 12
        note.write_text(_long_markdown(_topics("newword", 6)))
        return parent_id, before

    def test_a_crash_at_the_second_chunk_still_ends_with_only_the_new_chunks(
        self, registry, vault, monkeypatch
    ):
        from trellis.retrieve.strategies import KeywordSearch

        store = registry.knowledge.document_store
        parent_id, before = self._seed_long_then_shrink(registry, vault, monkeypatch)

        with monkeypatch.context() as patch:
            TestAStoredParentIsNotALandedRecord._fail_chunk(patch, 1)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")
        # The parent already declares the short document; the long one's rows
        # are all still there, which is the state the retry meets.
        declared = store.get(parent_id)["metadata"]["chunk_count"]
        assert declared < len(before)
        assert _chunk_ids(store, parent_id) == before

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert next(f for f in report.files if f.relpath == "long.md").action == (
            "update"
        )
        after = _chunk_ids(store, parent_id)
        assert after == [chunk_doc_id(parent_id, i) for i in range(declared)]
        assert "oldword" not in "".join(store.get(i)["content"] for i in after)
        assert KeywordSearch(store).search("oldwordq", limit=10) == []
        for gone in set(before) - set(after):
            assert registry.knowledge.vector_store.get(gone) is None
        again = sync_corpus(registry, vault, source_system="obsidian")
        assert again.counts()["skipped_unchanged"] == 3

    def test_a_crash_after_every_chunk_write_still_has_its_surplus_removed(
        self, registry, vault, monkeypatch
    ):
        import trellis.ingest_corpus.sync as sync_module

        store = registry.knowledge.document_store
        vectors = registry.knowledge.vector_store
        parent_id, before = self._seed_long_then_shrink(registry, vault, monkeypatch)

        def refuse(*_args: Any, **_kwargs: Any) -> None:
            msg = "store refused the delete"
            raise RuntimeError(msg)

        with monkeypatch.context() as patch:
            patch.setattr(sync_module, "_delete_doc_and_vector", refuse)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")
        declared = store.get(parent_id)["metadata"]["chunk_count"]
        surplus = before[declared:]
        assert surplus
        assert all(store.get(i) is not None for i in surplus)
        # Every chunk the new text needs is written, so a reader that compared
        # only those rows would call the record landed.
        text = store.get(parent_id)["content"]
        assert "oldword" not in "".join(
            store.get(chunk_doc_id(parent_id, i))["content"] for i in range(declared)
        )
        assert sync_module.record_landed(store, parent_id, text) is False

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert next(f for f in report.files if f.relpath == "long.md").action == (
            "update"
        )
        assert _chunk_ids(store, parent_id) == before[:declared]
        assert all(vectors.get(i) is None for i in surplus)
        assert sync_module.record_landed(store, parent_id, text) is True
        again = sync_corpus(registry, vault, source_system="obsidian")
        assert again.counts()["skipped_unchanged"] == 3

    def test_a_kill_part_way_through_the_surplus_delete_leaves_a_run_the_retry_finds(
        self, registry, vault, monkeypatch
    ):
        """Deleting from the top down keeps the leftovers contiguous from ``kept``."""
        import trellis.ingest_corpus.sync as sync_module

        store = registry.knowledge.document_store
        parent_id, before = self._seed_long_then_shrink(registry, vault, monkeypatch)
        real = sync_module._delete_doc_and_vector
        seen: list[str] = []

        def die_after_two(doc_store, vector_store, doc_id):  # type: ignore[no-untyped-def]
            if len(seen) == 2:
                msg = "killed"
                raise RuntimeError(msg)
            seen.append(doc_id)
            return real(doc_store, vector_store, doc_id)

        with monkeypatch.context() as patch:
            patch.setattr(sync_module, "_delete_doc_and_vector", die_after_two)
            with pytest.raises(RuntimeError):
                sync_corpus(registry, vault, source_system="obsidian")
        declared = store.get(parent_id)["metadata"]["chunk_count"]
        left = _chunk_ids(store, parent_id)
        assert left == before[: len(before) - 2]
        text = store.get(parent_id)["content"]
        assert sync_module.record_landed(store, parent_id, text) is False

        sync_corpus(registry, vault, source_system="obsidian")

        assert _chunk_ids(store, parent_id) == before[:declared]

    def test_a_redacted_chunk_past_the_end_is_kept_not_rewritten_every_sync(
        self, registry, vault, monkeypatch
    ):
        store = registry.knowledge.document_store
        vectors = registry.knowledge.vector_store
        monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")
        note = vault / "long.md"
        parent_id = corpus_doc_id("obsidian", "long.md")
        full = _topics("oldword", 12)
        note.write_text(_long_markdown(full))
        sync_corpus(registry, vault, source_system="obsidian")
        note.write_text(_long_markdown(full[:4]))
        kept = chunk_doc_id(
            parent_id,
            len(chunk_spans(_long_markdown(full[:4]))),
        )
        make_tombstone(store, vectors, kept)

        first = sync_corpus(registry, vault, source_system="obsidian")

        assert any(
            w["kind"] == "redaction_tombstone" and w["doc_id"] == kept
            for w in first.warnings
        )
        assert is_redaction_tombstone(store.get(kept))
        again = sync_corpus(registry, vault, source_system="obsidian")
        assert again.counts()["skipped_unchanged"] == 3
        assert again.counts()["updated"] == 0

    def test_a_gap_inside_the_declared_range_does_not_hide_the_rows_above_it(
        self, registry, vault, monkeypatch
    ):
        """A clean shrink deletes every declared row past the new end.

        The probe upward from the declared end only finds rows the parent no
        longer declares; the declared range itself is covered by the loop, gap
        or no gap. A row above a missing one is still the old document's text.
        """
        store = registry.knowledge.document_store
        parent_id, before = self._seed_long_then_shrink(registry, vault, monkeypatch)
        kept = len(chunk_spans(_long_markdown(_topics("newword", 6))))
        gap = chunk_doc_id(parent_id, kept + 1)
        assert len(before) > kept + 3
        store.delete(gap)
        assert store.get(chunk_doc_id(parent_id, kept + 2)) is not None

        sync_corpus(registry, vault, source_system="obsidian")

        assert _chunk_ids(store, parent_id) == [
            chunk_doc_id(parent_id, i) for i in range(kept)
        ]

    def test_redaction_warnings_for_two_kept_chunks_list_in_ascending_order(
        self, registry, vault, monkeypatch
    ):
        """The delete runs top down; the report lists what it kept bottom up."""
        store = registry.knowledge.document_store
        vectors = registry.knowledge.vector_store
        parent_id, before = self._seed_long_then_shrink(registry, vault, monkeypatch)
        kept = len(chunk_spans(_long_markdown(_topics("newword", 6))))
        low, high = chunk_doc_id(parent_id, kept + 1), chunk_doc_id(parent_id, kept + 3)
        assert len(before) > kept + 3
        make_tombstone(store, vectors, low)
        make_tombstone(store, vectors, high)

        report = sync_corpus(registry, vault, source_system="obsidian")

        assert [
            w["doc_id"] for w in report.warnings if w["kind"] == "redaction_tombstone"
        ] == [low, high]
        assert is_redaction_tombstone(store.get(low))
        assert is_redaction_tombstone(store.get(high))
        assert _chunk_ids(store, parent_id) == [
            *(chunk_doc_id(parent_id, i) for i in range(kept)),
            low,
            high,
        ]

    def test_a_clean_chunked_record_costs_one_read_past_its_last_chunk(
        self, registry, vault, monkeypatch
    ):
        """And a record that does not chunk reads nothing at all."""
        from trellis.ingest_corpus.sync import record_landed

        store = registry.knowledge.document_store
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")
        count = store.get(parent_id)["metadata"]["chunk_count"]
        text = store.get(parent_id)["content"]
        reads: list[str] = []
        real = store.get

        def spy(doc_id):  # type: ignore[no-untyped-def]
            reads.append(doc_id)
            return real(doc_id)

        monkeypatch.setattr(store, "get", spy)

        assert record_landed(store, parent_id, text)
        assert reads == [chunk_doc_id(parent_id, i) for i in range(count + 1)]
        reads.clear()
        assert record_landed(store, "corpus:obsidian:note-a.md", "short text")
        assert reads == []


class TestARepairKeepsTheParentsClock:
    """A retry that changes no parent text must not move the parent's recency.

    Before a stored parent with a matching hash could reach the write path, an
    equal hash never did, so the parent re-put stamped ``updated_at`` only for
    an edit. A repair is not an edit.
    """

    def test_a_repaired_parent_keeps_its_updated_at_and_the_chunk_gets_a_fresh_one(
        self, registry, vault, monkeypatch
    ):
        from datetime import timedelta

        clock = fake_document_clock(monkeypatch)
        t1 = clock["now"]
        t0 = t1 - timedelta(days=365)
        clock["now"] = t0
        (vault / "long.md").write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        store = registry.knowledge.document_store
        parent_id = corpus_doc_id("obsidian", "long.md")
        count = store.get(parent_id)["metadata"]["chunk_count"]
        assert store.get(parent_id)["updated_at"] == t0.isoformat()
        # A half-landed record: the parent is stored, a chunk row is not.
        store.delete(chunk_doc_id(parent_id, 1))

        clock["now"] = t1
        report = sync_corpus(registry, vault, source_system="obsidian")

        assert next(f for f in report.files if f.relpath == "long.md").action == (
            "update"
        )
        assert store.get(parent_id)["updated_at"] == t0.isoformat()
        restored = store.get(chunk_doc_id(parent_id, 1))
        # Content that was missing is new to the store, so it is stamped now;
        # this is also the canary that the clock patch is in effect.
        assert restored["updated_at"] == t1.isoformat()
        for index in range(count):
            if index != 1:
                assert (
                    store.get(chunk_doc_id(parent_id, index))["updated_at"]
                    == t0.isoformat()
                )

    def test_an_edited_parent_is_still_stamped_with_the_edit(
        self, registry, vault, monkeypatch
    ):
        from datetime import timedelta

        clock = fake_document_clock(monkeypatch)
        t1 = clock["now"]
        clock["now"] = t1 - timedelta(days=365)
        note = vault / "long.md"
        note.write_text(_long_markdown())
        sync_corpus(registry, vault, source_system="obsidian")
        parent_id = corpus_doc_id("obsidian", "long.md")

        clock["now"] = t1
        note.write_text(_long_markdown() + " tail.")
        sync_corpus(registry, vault, source_system="obsidian")

        store = registry.knowledge.document_store
        assert store.get(parent_id)["updated_at"] == t1.isoformat()

    def test_a_repair_does_not_change_the_keyword_ranking_of_the_parent(
        self, registry, vault, monkeypatch
    ):
        from datetime import timedelta

        from trellis.retrieve.strategies import KeywordSearch

        clock = fake_document_clock(monkeypatch)
        t1 = clock["now"]
        clock["now"] = t1 - timedelta(days=400)
        shared = "zebra quartz harbor "
        for name in ("half", "other"):
            (vault / f"{name}.md").write_text(
                _long_markdown((f"{name}one", f"{name}two", f"{name}three")).replace(
                    "All about", shared + "All about"
                )
            )
        sync_corpus(registry, vault, source_system="obsidian")
        store = registry.knowledge.document_store
        half = corpus_doc_id("obsidian", "half.md")
        other = corpus_doc_id("obsidian", "other.md")
        search = KeywordSearch(store, recency_half_life_days=30.0)

        def scores() -> dict[str, float]:
            return {
                i.item_id: i.relevance_score
                for i in search.search("zebra quartz harbor", limit=20)
            }

        before = scores()
        store.delete(chunk_doc_id(half, 1))
        clock["now"] = t1
        sync_corpus(registry, vault, source_system="obsidian")
        after = scores()

        assert half in before
        assert other in before
        assert after[half] == pytest.approx(before[half], rel=1e-3)
        assert after[other] == pytest.approx(before[other], rel=1e-3)
