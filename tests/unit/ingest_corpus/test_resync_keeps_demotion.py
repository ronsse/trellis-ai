"""A corpus re-sync keeps a noise demotion the feedback loop applied (#1456).

``apply_noise_tags`` writes ``content_tags.signal_quality = "noise"`` onto a
stored row. Before this fix a re-sync of the note rebuilt the parent row's
``content_tags`` from this run's input whenever that input carried one, so the
demotion was undone and the note served again. The writers that could do it:

* frontmatter ``content_tags`` (any edit of a note that declares them);
* a move (the new row's tags were rebuilt from this run alone, classifier
  included, and a run without the classifier left none at all);
* ``--tag content_tags=...`` (a string over the whole tag set; now refused at
  the CLI, see ``tests/unit/cli/test_ingest_corpus_reserved_tags.py``).

The classifier on an update was never one: it only fills an absent tag set,
and the merged row always has the stored one. Each test runs the real sync
against real SQLite stores and asks the pack builder, not only the row.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trellis.classify.feedback import apply_noise_tags
from trellis.classify.ingest import CLASSIFY_ON_INGEST_FLAG
from trellis.classify.refresh import reclassify_stale
from trellis.core.document_write import put_document
from trellis.ingest_corpus.models import chunk_doc_id, corpus_doc_id
from trellis.ingest_corpus.sync import sync_corpus
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.builder_factory import build_pack_builder
from trellis.retrieve.embed_ingest_hook import EMBED_ON_INGEST_FLAG
from trellis.stores.registry import StoreRegistry

EMBED_FN_PATH = "tests.unit.ingest_corpus.test_resync_keeps_demotion.embed"

SOURCE = "vault"
NOTE = "orders.md"
NOTE_ID = corpus_doc_id(SOURCE, NOTE)
MOVED = "archive/orders-renamed.md"
MOVED_ID = corpus_doc_id(SOURCE, MOVED)

#: A word no other test document carries, so a pack for it finds this one only.
INTENT = "quokka"

TAGGED = (
    "---\ntitle: Orders\ncontent_tags:\n  domain: [orders-api]\n---\n"
    "Notes about quokka handling in the orders service.\n"
)
TAGGED_EDITED = TAGGED.replace("handling", "handling, now with retries")
PLAIN = "Notes about quokka handling in the orders service.\n"


def embed(text: str) -> list[float]:
    return [1.0, float(len(text) % 7), 0.5]


@pytest.fixture
def semantic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRELLIS_EMBEDDING_FN", EMBED_FN_PATH)
    monkeypatch.setenv(EMBED_ON_INGEST_FLAG, "1")


def _registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir(exist_ok=True)
    return StoreRegistry(stores_dir=stores, embedding_config={"local": True})


def _vault(tmp_path: Path, text: str) -> Path:
    root = tmp_path / "vault"
    root.mkdir()
    (root / NOTE).write_text(text, encoding="utf-8")
    return root


def _demote(registry: StoreRegistry, doc_id: str) -> None:
    """The feedback loop's own writer, with the vector store, as in production."""
    result = apply_noise_tags(
        [doc_id],
        registry.knowledge.document_store,
        registry.knowledge.vector_store,
    )
    assert result.updated == 1


def _quality(registry: StoreRegistry, doc_id: str) -> Any:
    row = registry.knowledge.document_store.get(doc_id)
    assert row is not None, doc_id
    tags = row["metadata"].get("content_tags")
    return tags.get("signal_quality") if isinstance(tags, dict) else None


def _vector_quality(registry: StoreRegistry, doc_id: str) -> Any:
    row = registry.knowledge.vector_store.get(doc_id)
    assert row is not None, doc_id
    tags = (row.get("metadata") or {}).get("content_tags")
    return tags.get("signal_quality") if isinstance(tags, dict) else None


def _pack(registry: StoreRegistry) -> tuple[set[str], dict[str, str]]:
    pack = build_pack_builder(registry, surface="test").build(
        INTENT, clearance="internal"
    )
    return (
        {item.item_id for item in pack.items},
        {i.item_id: i.reason for i in pack.retrieval_report.rejected_items},
    )


def _sync(registry: StoreRegistry, root: Path, **kwargs: Any) -> dict[str, int]:
    return sync_corpus(registry, root, source_system=SOURCE, **kwargs).counts()


class TestFrontmatterTagsKeepTheDemotion:
    """The issue's repro: a note that declares ``content_tags`` is edited."""

    def test_an_edited_note_stays_demoted_and_withheld(
        self, tmp_path: Path, semantic: None
    ) -> None:
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        served, _ = _pack(registry)
        assert NOTE_ID in served  # the probe finds the note while it is standard

        _demote(registry, NOTE_ID)
        served, _ = _pack(registry)
        assert NOTE_ID not in served

        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        counts = _sync(registry, root)

        assert counts["updated"] == 1
        assert counts["demotions_kept"] == 1
        row = registry.knowledge.document_store.get(NOTE_ID)
        tags = row["metadata"]["content_tags"]
        assert tags["signal_quality"] == "noise"
        # The author's own facets still arrive: only the demotion is kept.
        assert tags["domain"] == ["orders-api"]
        assert _vector_quality(registry, NOTE_ID) == "noise"
        served, _ = _pack(registry)
        assert NOTE_ID not in served

    def test_the_dry_run_counts_what_the_sync_keeps(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")

        planned = _sync(registry, root, dry_run=True)
        assert planned["demotions_kept"] == 1
        assert _quality(registry, NOTE_ID) == "noise"  # a dry run writes nothing
        assert _sync(registry, root)["demotions_kept"] == 1
        # Every edit of a tagged note meets the same overwrite, so it counts again.
        (root / NOTE).write_text(TAGGED, encoding="utf-8")
        assert _sync(registry, root, dry_run=True)["demotions_kept"] == 1

    def test_nothing_is_counted_without_a_demotion(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        assert _sync(registry, root, dry_run=True)["demotions_kept"] == 0
        assert _sync(registry, root)["demotions_kept"] == 0
        assert _quality(registry, NOTE_ID) is None


class TestOtherWriters:
    def test_a_note_without_frontmatter_tags_was_already_safe(
        self, tmp_path: Path
    ) -> None:
        """The update merge keeps the stored set; nothing had to be kept."""
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        (root / NOTE).write_text(PLAIN + "More.\n", encoding="utf-8")
        counts = _sync(registry, root)
        assert counts["demotions_kept"] == 0
        assert _quality(registry, NOTE_ID) == "noise"

    def test_classify_on_ingest_does_not_lift_it_on_an_update(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        (root / NOTE).write_text(PLAIN + "More.\n", encoding="utf-8")
        _sync(registry, root)
        assert _quality(registry, NOTE_ID) == "noise"

    @pytest.mark.parametrize("classify", [False, True])
    def test_a_moved_note_stays_demoted(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classify: bool
    ) -> None:
        if classify:
            monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)

        (root / "archive").mkdir()
        (root / NOTE).rename(root / MOVED)
        planned = _sync(registry, root, dry_run=True)
        assert planned["moved"] == 1
        assert planned["demotions_kept"] == 1
        counts = _sync(registry, root)

        assert counts["moved"] == 1
        assert counts["demotions_kept"] == 1
        assert registry.knowledge.document_store.get(NOTE_ID) is None
        assert _quality(registry, MOVED_ID) == "noise"
        served, _ = _pack(registry)
        assert MOVED_ID not in served

    def test_chunks_of_a_kept_parent_inherit_the_demotion(self, tmp_path: Path) -> None:
        """A rewritten chunk takes the parent's tags, now the kept ones."""
        registry = _registry(tmp_path)
        sections = [
            f"## Section {i}\n\n"
            + (f"All about {topic}. The {topic} facts continue here. " * 80).strip()
            for i, topic in enumerate((INTENT, "wombats", "numbats"))
        ]
        head = "---\ncontent_tags:\n  domain: [orders-api]\n---\n"
        root = _vault(tmp_path, head + "\n\n".join(sections))
        _sync(registry, root)
        _demote(registry, NOTE_ID)

        (root / NOTE).write_text(
            head + "Edited opening.\n\n" + "\n\n".join(sections), encoding="utf-8"
        )
        _sync(registry, root)

        assert _quality(registry, NOTE_ID) == "noise"
        assert _quality(registry, chunk_doc_id(NOTE_ID, 0)) == "noise"


class TestDeliberateLifts:
    def test_a_lifted_demotion_survives_the_next_sync(self, tmp_path: Path) -> None:
        """Only a stored ``noise`` is kept, so any write that lifts it stays lifted.

        No governed command lifts a noise tag today, so the lift here is the
        shape any such write leaves: the row's ``signal_quality`` rewritten.
        """
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        docs = registry.knowledge.document_store
        row = docs.get(NOTE_ID)
        put_document(
            docs,
            registry.knowledge.vector_store,
            NOTE_ID,
            row["content"],
            {
                **row["metadata"],
                "content_tags": {
                    **row["metadata"]["content_tags"],
                    "signal_quality": "standard",
                },
            },
            preserve_updated_at=True,
        )

        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        counts = _sync(registry, root)
        assert counts["demotions_kept"] == 0
        assert _quality(registry, NOTE_ID) != "noise"

    def test_an_authors_own_noise_is_kept_too(self, tmp_path: Path) -> None:
        """Pinned consequence: no stored record tells the loop from the author.

        A note that declared ``signal_quality: noise`` itself and then drops
        the line stays noise, because the stored row cannot say who wrote it.
        Changing this needs a provenance record on the loop's write.
        """
        registry = _registry(tmp_path)
        root = _vault(
            tmp_path,
            "---\ncontent_tags:\n  signal_quality: noise\n---\n" + PLAIN,
        )
        _sync(registry, root)
        assert _quality(registry, NOTE_ID) == "noise"
        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        counts = _sync(registry, root)
        assert counts["demotions_kept"] == 1
        assert _quality(registry, NOTE_ID) == "noise"

    def test_a_source_that_declares_noise_is_not_counted(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        noisy = "---\ncontent_tags:\n  signal_quality: noise\n---\n"
        root = _vault(tmp_path, noisy + PLAIN)
        _sync(registry, root)
        (root / NOTE).write_text(noisy + PLAIN + "More.\n", encoding="utf-8")
        assert _sync(registry, root)["demotions_kept"] == 0


#: The freshness stamps ``apply_noise_tags`` writes beside the demotion.
STAMPS = ("classified_at", "importance_scored_at")


def _tags(registry: StoreRegistry, doc_id: str) -> Any:
    row = registry.knowledge.document_store.get(doc_id)
    assert row is not None, doc_id
    return row["metadata"].get("content_tags")


def _backfill(registry: StoreRegistry) -> Any:
    return reclassify_stale(
        pipeline=registry.build_ingestion_pipeline(),
        document_store=registry.knowledge.document_store,
        max_age_days=30,
        vector_store=registry.knowledge.vector_store,
    )


class TestKeptDemotionKeepsItsStamps:
    """A kept demotion carries the stored freshness stamps exactly (round 2).

    Without them ``classify backfill`` read the kept row as never classified
    (or as classified at the move) and re-tagged it, lifting the demotion the
    sync had just kept. Each path is checked against the stamps
    ``apply_noise_tags`` stored, then against the backfill itself.
    """

    def _assert_kept_with_stamps(
        self, registry: StoreRegistry, doc_id: str, demoted: dict[str, Any]
    ) -> None:
        tags = _tags(registry, doc_id)
        assert tags["signal_quality"] == "noise"
        for key in STAMPS:
            assert tags[key] == demoted[key], key
        result = _backfill(registry)
        assert doc_id not in result.item_ids_refreshed
        assert result.refreshed == 0
        assert _quality(registry, doc_id) == "noise"

    def test_a_frontmatter_edit_keeps_the_stamps(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        demoted = dict(_tags(registry, NOTE_ID))
        assert all(demoted.get(key) for key in STAMPS)

        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        assert _sync(registry, root)["demotions_kept"] == 1
        self._assert_kept_with_stamps(registry, NOTE_ID, demoted)

    @pytest.mark.parametrize("classify", [False, True])
    def test_a_move_keeps_the_stamps(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, classify: bool
    ) -> None:
        if classify:
            monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        demoted = dict(_tags(registry, NOTE_ID))

        (root / "archive").mkdir()
        (root / NOTE).rename(root / MOVED)
        assert _sync(registry, root)["demotions_kept"] == 1
        self._assert_kept_with_stamps(registry, MOVED_ID, demoted)

    def test_a_stored_demotion_without_stamps_stays_without(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Exactly as stored: the classifier's fresh stamp does not stand in.

        A ``noise`` stored without stamps (a legacy or hand-written row) is as
        stale to the backfill after a classify-on move as it was before.
        """
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        docs = registry.knowledge.document_store
        row = docs.get(NOTE_ID)
        put_document(
            docs,
            registry.knowledge.vector_store,
            NOTE_ID,
            row["content"],
            {**row["metadata"], "content_tags": {"signal_quality": "noise"}},
            preserve_updated_at=True,
        )

        (root / "archive").mkdir()
        (root / NOTE).rename(root / MOVED)
        counts = _sync(registry, root)
        assert counts["moved"] == 1
        assert counts["demotions_kept"] == 1
        tags = _tags(registry, MOVED_ID)
        assert tags["signal_quality"] == "noise"
        assert not any(key in tags for key in STAMPS)

    def test_a_classify_on_move_keeps_the_classifiers_other_facets(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The keep runs after the classifier, so only the demotion is put back.

        The other facets on the moved row are the ones the classifier gives a
        fresh ingest of the same note at the same path.
        """
        monkeypatch.setenv(CLASSIFY_ON_INGEST_FLAG, "1")
        (tmp_path / "fresh").mkdir()
        fresh_registry = _registry(tmp_path / "fresh")
        fresh_root = tmp_path / "fresh" / "vault"
        (fresh_root / "archive").mkdir(parents=True)
        (fresh_root / MOVED).write_text(PLAIN, encoding="utf-8")
        _sync(fresh_registry, fresh_root)
        expected = {
            k: v
            for k, v in _tags(fresh_registry, MOVED_ID).items()
            if k not in (*STAMPS, "signal_quality")
        }
        assert expected  # the classifier gives this note facets of its own

        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        (root / "archive").mkdir()
        (root / NOTE).rename(root / MOVED)
        _sync(registry, root)
        tags = _tags(registry, MOVED_ID)
        assert tags["signal_quality"] == "noise"
        assert {
            k: v for k, v in tags.items() if k not in (*STAMPS, "signal_quality")
        } == expected


class TestOnlyNoiseIsKept:
    @pytest.mark.parametrize("stored", ["low", "high", "standard"])
    def test_a_stored_non_noise_value_is_this_runs_to_set(
        self, tmp_path: Path, stored: str
    ) -> None:
        """A stored ``low`` / ``high`` is no demotion: the frontmatter set wins."""
        registry = _registry(tmp_path)
        root = _vault(tmp_path, TAGGED)
        _sync(registry, root)
        docs = registry.knowledge.document_store
        row = docs.get(NOTE_ID)
        put_document(
            docs,
            registry.knowledge.vector_store,
            NOTE_ID,
            row["content"],
            {
                **row["metadata"],
                "content_tags": {
                    **row["metadata"]["content_tags"],
                    "signal_quality": stored,
                },
            },
            preserve_updated_at=True,
        )

        (root / NOTE).write_text(TAGGED_EDITED, encoding="utf-8")
        counts = _sync(registry, root)
        assert counts["demotions_kept"] == 0
        assert _tags(registry, NOTE_ID) == {"domain": ["orders-api"]}

    def test_a_tag_set_that_is_not_a_mapping_becomes_the_demotion_alone(
        self, tmp_path: Path
    ) -> None:
        """Frontmatter ``content_tags`` as a scalar: only the kept demotion stays."""
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        demoted = dict(_tags(registry, NOTE_ID))

        (root / NOTE).write_text(
            "---\ncontent_tags: orders-api\n---\n" + PLAIN, encoding="utf-8"
        )
        counts = _sync(registry, root)
        assert counts["demotions_kept"] == 1
        assert _tags(registry, NOTE_ID) == {
            "signal_quality": "noise",
            **{key: demoted[key] for key in STAMPS},
        }


def _lift(registry: StoreRegistry, doc_id: str) -> None:
    result = build_curate_executor(registry, clearance="restricted").execute(
        Command(
            operation=Operation.CONTENT_TAGS_LIFT_NOISE,
            args={"doc_id": doc_id, "reason": "the author reviewed it"},
            requested_by="test",
        )
    )
    assert result.status is CommandStatus.SUCCESS, result.message


class TestGovernedLift:
    """``content_tags.lift_noise`` is the way out, and a re-sync respects it."""

    def test_frontmatter_standard_does_not_lift_but_the_command_does(
        self, tmp_path: Path, semantic: None
    ) -> None:
        registry = _registry(tmp_path)
        noisy = "---\ncontent_tags:\n  signal_quality: noise\n---\n" + PLAIN
        standard = "---\ncontent_tags:\n  signal_quality: standard\n---\n" + PLAIN
        root = _vault(tmp_path, noisy)
        _sync(registry, root)
        (root / NOTE).write_text(standard, encoding="utf-8")
        assert _sync(registry, root)["demotions_kept"] == 1
        assert _quality(registry, NOTE_ID) == "noise"  # pinned: frontmatter loses

        _lift(registry, NOTE_ID)
        assert _quality(registry, NOTE_ID) == "standard"
        assert _vector_quality(registry, NOTE_ID) == "standard"
        served, _ = _pack(registry)
        assert NOTE_ID in served

        (root / NOTE).write_text(standard + "More.\n", encoding="utf-8")
        counts = _sync(registry, root)
        assert counts["updated"] == 1
        assert counts["demotions_kept"] == 0
        assert _quality(registry, NOTE_ID) == "standard"

        # The note's own frontmatter can still demote it.
        (root / NOTE).write_text(noisy + "Again.\n", encoding="utf-8")
        _sync(registry, root)
        assert _quality(registry, NOTE_ID) == "noise"

    def test_a_lifted_loop_demotion_stays_lifted_across_a_move(
        self, tmp_path: Path
    ) -> None:
        registry = _registry(tmp_path)
        root = _vault(tmp_path, PLAIN)
        _sync(registry, root)
        _demote(registry, NOTE_ID)
        _lift(registry, NOTE_ID)
        (root / "archive").mkdir()
        (root / NOTE).rename(root / MOVED)
        counts = _sync(registry, root)
        assert counts["moved"] == 1
        assert counts["demotions_kept"] == 0
        assert _quality(registry, MOVED_ID) != "noise"
