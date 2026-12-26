"""The ``capture:`` namespace at the funnel every document door ends in (#1448).

``EvidenceIngestHandler`` refuses a write under ``capture:`` unless it changes
the row's ``lifecycle`` alone: the row exists at the caller's clearance, the
write carries a ``lifecycle``, the content is the stored content, and every
other metadata key is the stored one, compared type-strictly. The refusal reads
the same whether or not a row exists.

Defective subjects (each makes a test below fail): drop the call in
``handle``; let a write without a ``lifecycle`` through; compare the content
loosely; compare the rest of the bag with ``==``; read the stored row without
the clearance.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from tests.capture_namespace import OWN_SESSION, sweep_capture
from trellis.core.reserved_doc_ids import (
    CAPTURE_DOC_ID_PREFIX,
    RESERVED_CAPTURE_ID_CODE,
    is_capture_doc_id,
    is_sweep_shaped_capture,
    reserved_capture_id_message,
)
from trellis.core.strict_json import strict_json_equal
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import CommandResult, CommandStatus
from trellis.mutate.evidence_ingest import build_evidence_ingest_command
from trellis.mutate.evidence_pointer_keys import pointer_key_refusal
from trellis.mutate.handlers.evidence_handler import capture_write_refusal
from trellis.schemas.classification import LIFECYCLE_KEY
from trellis.stores.registry import StoreRegistry

CURRENT = {"state": "current"}
STAMP = {"state": "superseded", "superseded_by": "doc-next"}


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


def _ingest(
    registry: StoreRegistry,
    doc_id: str,
    content: str,
    metadata: dict[str, Any],
    *,
    clearance: str = "restricted",
) -> CommandResult:
    command = build_evidence_ingest_command(
        doc_id=doc_id,
        content=content,
        metadata=metadata,
        requested_by="test",
        embed_mode="none",
        preserve_updated_at=True,
        derive_idempotency=False,
    )
    return build_curate_executor(
        registry,
        evidence_embed="none",
        clearance=clearance,  # type: ignore[arg-type]
    ).execute(command)


def _assert_refused(result: CommandResult, doc_id: str) -> None:
    assert result.status is CommandStatus.REJECTED, result.message
    assert result.metadata.get("rejection_reason") == RESERVED_CAPTURE_ID_CODE
    assert reserved_capture_id_message("evidence.doc_id", doc_id) in result.message


class TestCreate:
    @pytest.mark.parametrize(
        "doc_id",
        ["capture:claude-code:planted", "capture:", "capture:other:x", "capture:x"],
    )
    def test_a_new_row_under_the_prefix_is_refused(
        self, registry: StoreRegistry, doc_id: str
    ) -> None:
        for metadata in ({"session_id": "s"}, {LIFECYCLE_KEY: CURRENT}):
            result = _ingest(registry, doc_id, "planted text", metadata)
            _assert_refused(result, doc_id)
        assert registry.knowledge.document_store.get(doc_id) is None

    @pytest.mark.parametrize(
        "doc_id", ["capture", "Capture:x", "my-capture:x", " capture:x", "captures:x"]
    )
    def test_an_id_that_only_resembles_the_prefix_is_a_document(
        self, registry: StoreRegistry, doc_id: str
    ) -> None:
        result = _ingest(registry, doc_id, "an ordinary memory", {"session_id": "s"})

        assert result.status is CommandStatus.SUCCESS, result.message
        assert registry.knowledge.document_store.get(doc_id) is not None


class TestRewrite:
    def _stamped(self, registry: StoreRegistry) -> tuple[str, dict[str, Any]]:
        doc_id = sweep_capture(registry)
        store = registry.knowledge.document_store
        row = store.get(doc_id)
        store.put(
            doc_id,
            row["content"],
            {**row["metadata"], LIFECYCLE_KEY: STAMP},
            preserve_updated_at=True,
        )
        return doc_id, store.get(doc_id)

    def test_a_lifecycle_only_change_is_accepted(self, registry: StoreRegistry) -> None:
        doc_id, row = self._stamped(registry)

        result = _ingest(
            registry,
            doc_id,
            row["content"],
            {**row["metadata"], LIFECYCLE_KEY: CURRENT},
        )

        assert result.status is CommandStatus.SUCCESS, result.message
        after = registry.knowledge.document_store.get(doc_id)["metadata"]
        assert after[LIFECYCLE_KEY]["state"] == "current"
        assert after["session_id"] == OWN_SESSION

    @pytest.mark.parametrize(
        "change",
        [
            "session_id",
            "drop_lifecycle",
            "content",
            "extra_key",
            "dropped_key",
            "number_spelling",
            "bool_for_int",
        ],
    )
    def test_any_other_rewrite_is_refused(
        self, registry: StoreRegistry, change: str
    ) -> None:
        doc_id, row = self._stamped(registry)
        bag: dict[str, Any] = {**row["metadata"], LIFECYCLE_KEY: CURRENT}
        content = row["content"]
        if change == "session_id":
            bag["session_id"] = "sess-someone-else"
        elif change == "drop_lifecycle":
            bag.pop(LIFECYCLE_KEY)
        elif change == "content":
            content = content + " edited"
        elif change == "extra_key":
            bag["note"] = "x"
        elif change == "dropped_key":
            bag.pop("signal")
        elif change == "number_spelling":
            # The sweep wrote an int; ``2 == 2.0`` must not let a float through.
            bag["subagent_count"] = 2.0
            registry.knowledge.document_store.put(
                doc_id,
                row["content"],
                {**row["metadata"], "subagent_count": 2},
                preserve_updated_at=True,
            )
        else:
            bag["distilled"] = 1  # stored ``True``; ``True == 1`` in Python

        result = _ingest(registry, doc_id, content, bag)

        _assert_refused(result, doc_id)
        if change != "number_spelling":
            assert registry.knowledge.document_store.get(doc_id) == row

    def test_a_row_above_the_clearance_reads_as_absent(
        self, registry: StoreRegistry
    ) -> None:
        doc_id, row = self._stamped(registry)
        labelled = {
            **row["metadata"],
            "data_classification": {"sensitivity": "restricted"},
        }
        registry.knowledge.document_store.put(
            doc_id, row["content"], labelled, preserve_updated_at=True
        )

        bag = {**labelled, LIFECYCLE_KEY: CURRENT}
        store = registry.knowledge.document_store

        # Through the executor Stage 2 refuses the label first, so the
        # handler's own read is asked directly.
        hidden = capture_write_refusal(
            store, doc_id, row["content"], bag, clearance="internal"
        )
        seen = capture_write_refusal(
            store, doc_id, row["content"], bag, clearance="restricted"
        )

        assert hidden is not None
        assert hidden.code == RESERVED_CAPTURE_ID_CODE
        assert str(hidden) == reserved_capture_id_message("evidence.doc_id", doc_id)
        assert seen is None


class TestSweepShape:
    BASE: dict[str, Any] = {  # noqa: RUF012 - read-only test table
        "session_id": "sess-1",
        "source_system": "claude-code",
        "source_path": "session/sess-1#0",
    }

    def test_the_sweeps_own_row_is_sweep_shaped(self, registry: StoreRegistry) -> None:
        doc_id = sweep_capture(registry)
        row = registry.knowledge.document_store.get(doc_id)
        assert is_sweep_shaped_capture(doc_id, row["metadata"])

    def test_a_source_holding_a_colon_is_read_whole(self) -> None:
        marks = {**self.BASE, "source_system": "team:cc"}
        assert is_sweep_shaped_capture("capture:team:cc:abc", marks)
        assert not is_sweep_shaped_capture("capture:team:cc:abc", self.BASE)

    def test_trailing_text_after_the_index_is_not_the_sweeps_path(self) -> None:
        marks = {**self.BASE, "source_path": "session/sess-1#0/extra"}
        assert not is_sweep_shaped_capture("capture:claude-code:abc", marks)

    def test_the_marks(self) -> None:
        doc_id = "capture:claude-code:abc"
        assert is_sweep_shaped_capture(doc_id, self.BASE)
        assert is_sweep_shaped_capture(
            doc_id, {**self.BASE, "source_path": "session/sess-1#12"}
        )
        for broken in (
            {**self.BASE, "session_id": "sess-2"},
            {**self.BASE, "source_system": "other"},
            {**self.BASE, "source_path": "session/sess-2#0"},
            {**self.BASE, "source_path": "session/sess-1"},
            {**self.BASE, "source_path": "session/sess-1#x"},
            {**self.BASE, "source_path": "notes/sess-1#0"},
            {k: v for k, v in self.BASE.items() if k != "session_id"},
            {k: v for k, v in self.BASE.items() if k != "source_path"},
            {**self.BASE, "session_id": ""},
        ):
            assert not is_sweep_shaped_capture(doc_id, broken), broken
        assert not is_sweep_shaped_capture("corpus:claude-code:abc", self.BASE)
        assert not is_sweep_shaped_capture("capture::abc", self.BASE)

    def test_the_prefix_predicate(self) -> None:
        assert CAPTURE_DOC_ID_PREFIX == "capture:"
        assert is_capture_doc_id("capture:x")
        assert not is_capture_doc_id("Capture:x")
        assert not is_capture_doc_id(None)


class TestStrictEquality:
    @pytest.mark.parametrize(
        ("left", "right"),
        [
            (2, 2.0),
            (1, True),
            (0, False),
            ({"v": 2}, {"v": 2.0}),
            ([1], [True]),
            ({"a": 1}, {"a": 1, "b": None}),
            ([1, 2], [2, 1]),
            ("1", 1),
            (None, {}),
            ([], {}),
        ],
    )
    def test_loose_equals_are_not_equal(self, left: Any, right: Any) -> None:
        assert left == right or left != right  # whatever Python says
        assert not strict_json_equal(left, right)
        assert not strict_json_equal(right, left)

    def test_same_values_are_equal_whatever_the_key_order(self) -> None:
        left = {"a": [1, {"b": 2.5}], "c": None, "d": True}
        right = {"d": True, "c": None, "a": [1, {"b": 2.5}]}
        assert strict_json_equal(left, right)


class TestRestoreFormIsTypeStrict:
    RECORD: dict[str, Any] = {  # noqa: RUF012 - read-only test table
        "raw": "demo-project",
        "resolved": "demo-project",
        "how": "exact",
        "v": 2,
    }

    @pytest.mark.parametrize("v", [2.0, True])
    def test_a_respelled_version_is_refused(self, v: Any) -> None:
        stored = {"domain_resolution": dict(self.RECORD)}
        sent = {"domain_resolution": {**self.RECORD, "v": v}}

        refusal = pointer_key_refusal(sent, stored_metadata=stored)

        assert refusal is not None
        assert refusal.key == "domain_resolution"

    def test_the_stored_record_in_any_key_order_is_accepted(self) -> None:
        stored = {"domain_resolution": dict(self.RECORD)}
        sent = {"domain_resolution": dict(reversed(list(self.RECORD.items())))}

        assert pointer_key_refusal(sent, stored_metadata=stored) is None

    def test_a_document_id_pointer_keeps_its_comparison(self) -> None:
        stored = {"evidence_ref": "doc-a"}
        assert pointer_key_refusal(stored, stored_metadata=stored) is None
        assert pointer_key_refusal({"evidence_ref": "doc-b"}, stored_metadata=stored)
