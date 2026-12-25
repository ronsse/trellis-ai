"""Unit tests for the helpers behind ``trellis admin reextract-memories``.

The command's behaviour is tested end to end in
``tests/unit/cli/test_admin_reextract_memories.py``; these pin the guards that
the CLI path cannot reach on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trellis.extract.memory_reextract import (
    ReextractOutcome,
    _participant_names,
    _reextract_one,
)
from trellis.ingest_corpus.conversations import CONVERSATION_PARTICIPANT_NAMES
from trellis.stores.registry import StoreRegistry


class _RecordingExtractor:
    def __init__(self) -> None:
        self.seen: list[Any] = []

    async def extract(self, raw: Any, **_kwargs: Any) -> Any:
        self.seen.append(raw)
        msg = "must not be reached"
        raise AssertionError(msg)


def test_a_labelled_row_never_reaches_the_extractor(tmp_path: Path) -> None:
    """The egress predicate sits right above the send, not only in eligibility."""
    stores = tmp_path / "stores"
    stores.mkdir()
    registry = StoreRegistry(stores_dir=stores)
    extractor = _RecordingExtractor()
    outcome = ReextractOutcome("mem-a", "would_reextract")

    _reextract_one(
        registry,
        extractor,
        {
            "doc_id": "mem-a",
            "content": "labelled text",
            "metadata": {"data_classification": {"sensitivity": "restricted"}},
        },
        outcome,
    )

    assert outcome.status == "refused_labelled"
    assert extractor.seen == []


def test_participant_names_follow_the_documents_save_path() -> None:
    assert _participant_names("conversation:demo:c1", {}) == (
        CONVERSATION_PARTICIPANT_NAMES
    )
    assert _participant_names("x", {"document_form": "conversation"}) == (
        CONVERSATION_PARTICIPANT_NAMES
    )
    assert _participant_names("mem-a", {}) == ()
