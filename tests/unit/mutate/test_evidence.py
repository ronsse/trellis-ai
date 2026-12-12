"""Tests for the evidence-document creation seam (pointer-not-prose, doc-first).

Covers issue #260: ``ensure_evidence_document`` is the reusable doc-creation
function that must run *before* a graph write carries its returned id as a
pointer, and it must be idempotent (content-hash dedup) so a retried save
resolves to the same document rather than double-creating.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.unit.retrieve.test_sensitivity import label
from trellis.core.hashing import content_hash
from trellis.errors import MutationError
from trellis.mutate import build_curate_executor, ensure_evidence_document
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.lifecycle import is_archived
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


class TestEnsureEvidenceDocument:
    def test_creates_document(self, registry: StoreRegistry) -> None:
        doc_id = ensure_evidence_document(
            registry, "the evidence prose", clearance="restricted"
        )
        stored = registry.knowledge.document_store.get(doc_id)
        assert stored is not None
        assert stored["content"] == "the evidence prose"
        events = registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED
        )
        assert len(events) == 1
        assert events[0].payload["operation"] == "evidence.ingest"
        assert events[0].payload["requested_by"] == "mcp:save_knowledge"

    def test_is_idempotent_on_same_content(self, registry: StoreRegistry) -> None:
        first = ensure_evidence_document(
            registry, "identical body", clearance="restricted"
        )
        second = ensure_evidence_document(
            registry, "identical body", clearance="restricted"
        )
        assert first == second
        # Exactly one document persisted despite two calls.
        assert registry.knowledge.document_store.count() == 1

    def test_resolves_to_preexisting_doc_by_hash(self, registry: StoreRegistry) -> None:
        content = "pre-existing memory"
        existing_id = registry.knowledge.document_store.put(None, content)
        resolved = ensure_evidence_document(registry, content, clearance="restricted")
        assert resolved == existing_id
        assert registry.knowledge.document_store.count() == 1

    def test_stores_metadata(self, registry: StoreRegistry) -> None:
        doc_id = ensure_evidence_document(
            registry, "body", metadata={"domain": "platform"}, clearance="restricted"
        )
        stored = registry.knowledge.document_store.get(doc_id)
        assert stored is not None
        assert stored["metadata"]["domain"] == "platform"
        assert stored["content_hash"] == content_hash("body")

    def test_empty_content_raises(self, registry: StoreRegistry) -> None:
        with pytest.raises(ValueError, match="content must not be empty"):
            ensure_evidence_document(registry, "   ", clearance="restricted")

    def test_a_label_above_the_callers_clearance_is_refused(
        self, registry: StoreRegistry
    ) -> None:
        """The clearance reaches the executor: a caller may not mint a document
        labelled above its own reach, and nothing is stored."""
        with pytest.raises(MutationError, match="not stored"):
            ensure_evidence_document(
                registry,
                "restricted prose",
                metadata=label("restricted"),
                clearance="internal",
            )
        assert registry.knowledge.document_store.count() == 0

    def test_a_label_within_the_callers_clearance_is_stored(
        self, registry: StoreRegistry
    ) -> None:
        doc_id = ensure_evidence_document(
            registry,
            "restricted prose",
            metadata=label("restricted"),
            clearance="restricted",
        )
        assert registry.knowledge.document_store.get(doc_id) is not None


def _archive(registry: StoreRegistry, doc_id: str) -> None:
    """Archive one document the way ``trellis curate archive`` does."""
    result = build_curate_executor(registry, clearance="restricted").execute(
        Command(
            operation=Operation.RETENTION_ARCHIVE,
            args={"doc_id": doc_id, "reason": "withdrawn"},
            target_id=doc_id,
            target_type="document",
            requested_by="test:archive",
        )
    )
    assert result.status is CommandStatus.SUCCESS, result.message


def _doc(registry: StoreRegistry, doc_id: str) -> dict[str, Any]:
    doc = registry.knowledge.document_store.get(doc_id)
    assert doc is not None
    return doc


class TestArchivedHolders:
    """#1389: only a live holder of the text dedups an evidence document."""

    BODY = "invented evidence: the nightly export writes to the cold tier"

    def test_an_archived_only_holder_gets_a_new_live_document(
        self, registry: StoreRegistry
    ) -> None:
        first = ensure_evidence_document(registry, self.BODY, clearance="restricted")
        _archive(registry, first)

        second = ensure_evidence_document(registry, self.BODY, clearance="restricted")

        assert second != first
        assert not is_archived(_doc(registry, second)["metadata"])
        assert is_archived(_doc(registry, first)["metadata"])
        assert registry.knowledge.document_store.count() == 2

    def test_archived_older_live_newer_lands_on_the_live_one(
        self, registry: StoreRegistry
    ) -> None:
        store = registry.knowledge.document_store
        store.put("doc-arch", self.BODY)
        _archive(registry, "doc-arch")
        store.put("doc-live", self.BODY)

        resolved = ensure_evidence_document(registry, self.BODY, clearance="restricted")

        assert resolved == "doc-live"
        assert store.count() == 2

    def test_live_older_archived_newer_lands_on_the_live_one(
        self, registry: StoreRegistry
    ) -> None:
        store = registry.knowledge.document_store
        store.put("doc-live", self.BODY)
        store.put("doc-arch", self.BODY)
        _archive(registry, "doc-arch")

        resolved = ensure_evidence_document(registry, self.BODY, clearance="restricted")

        assert resolved == "doc-live"
        assert store.count() == 2

    def test_many_archived_holders_the_second_call_dedups_onto_the_first(
        self, registry: StoreRegistry
    ) -> None:
        """Round 1 of #1390: no bound, or every call past it adds a duplicate."""
        store = registry.knowledge.document_store
        for i in range(20):
            store.put(f"doc-arch-{i:02d}", self.BODY)
            _archive(registry, f"doc-arch-{i:02d}")

        first = ensure_evidence_document(registry, self.BODY, clearance="restricted")
        second = ensure_evidence_document(registry, self.BODY, clearance="restricted")

        assert not first.startswith("doc-arch-")
        assert second == first
        assert store.count() == 21

    def test_a_live_only_holder_dedups_as_before(self, registry: StoreRegistry) -> None:
        first = ensure_evidence_document(registry, self.BODY, clearance="restricted")
        second = ensure_evidence_document(registry, self.BODY, clearance="restricted")
        assert second == first
        assert registry.knowledge.document_store.count() == 1
