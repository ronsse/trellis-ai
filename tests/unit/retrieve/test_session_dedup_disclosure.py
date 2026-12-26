"""Session dedup across graduated disclosure (#1426).

An item an earlier pack of the session served as a disclosure pointer must be
recognised as served: ``PACK_ASSEMBLED.injected_item_hashes`` records the hash
of its underlying content, whatever form it was served in. The second-request
rule for an unchanged item the session has seen:

* seen with a body at least once: suppressed (``session_dedup``);
* seen only as a pointer: served once more only if it gets a body this time,
  otherwise withheld (``session_dedup_pointer_repeat``);
* changed content: re-served, as #258 decided;
* ``refresh=True``: no subtraction at all.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trellis.core.hashing import content_hash
from trellis.retrieve.disclosure import (
    POINTER_SELECTION_REASON,
    DisclosureConfig,
    pointer_excerpt,
)
from trellis.retrieve.pack_builder import (
    SESSION_DEDUP_POINTER_REPEAT_REASON,
    PackBuilder,
)
from trellis.schemas.pack import PackItem, SectionRequest
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.sqlite.event_log import SQLiteEventLog

_BODIES = {
    item_id: (sentence * 6).strip()
    for item_id, sentence in {
        "alpha": "Alpha notes on the widget cache: entries expire after the lease. ",
        "bravo": "Bravo notes on the gadget queue: consumers ack before commit. ",
        "charlie": "Charlie notes on the sprocket index: rebuilds run nightly. ",
        "delta": "Delta notes on the flange router: retries back off linearly. ",
    }.items()
}


def _doc(item_id: str, score: float, body: str | None = None) -> PackItem:
    return PackItem(
        item_id=item_id,
        item_type="document",
        excerpt=body if body is not None else _BODIES[item_id],
        relevance_score=score,
    )


class _Switchable:
    """A strategy whose candidate list a test replaces between builds."""

    name = "kw"

    def __init__(self, items: list[PackItem]) -> None:
        self.items = items

    def search(self, *_args: Any, **_kwargs: Any) -> list[PackItem]:
        return [item.model_copy() for item in self.items]


@pytest.fixture
def log(tmp_path: Path):
    event_log = SQLiteEventLog(tmp_path / "events.db")
    yield event_log
    event_log.close()


def _builder(log: SQLiteEventLog, strategy: _Switchable) -> PackBuilder:
    # One body, then pointers: the second-ranked item is the tail.
    return PackBuilder(
        strategies=[strategy],  # type: ignore[list-item]
        event_log=log,
        disclosure=DisclosureConfig(body_items=1),
    )


def _forms(pack: Any) -> dict[str, str]:
    return {
        item.item_id: (
            "pointer" if item.selection_reason == POINTER_SELECTION_REASON else "body"
        )
        for item in pack.items
    }


def _events(log: SQLiteEventLog) -> list[Event]:
    return log.get_events(event_type=EventType.PACK_ASSEMBLED, limit=50, order="asc")


def _reasons(pack: Any) -> dict[str, str]:
    return {r.item_id: r.reason for r in pack.retrieval_report.rejected_items}


def _build(builder: PackBuilder, **kwargs: Any) -> Any:
    return builder.build("widget notes", clearance="restricted", **kwargs)


class TestPointerIsRecognisedAsServed:
    def test_unchanged_pointer_is_not_served_as_a_pointer_again(
        self, log: SQLiteEventLog
    ) -> None:
        """The #1426 defect: fails on a builder that hashes the pointer text."""
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        first = _build(builder, session_id="s1")
        assert _forms(first) == {"alpha": "body", "bravo": "pointer"}

        # A fresh, higher-ranked candidate keeps bravo in the tail.
        strategy.items = [_doc("charlie", 0.95), _doc("alpha", 0.9), _doc("bravo", 0.8)]
        second = _build(builder, session_id="s1")
        assert "bravo" not in _forms(second)

    def test_pointer_row_records_the_underlying_content_hash(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        _build(_builder(log, strategy), session_id="s1")
        (event,) = _events(log)
        assert event.payload["injected_item_hashes"] == {
            "alpha": content_hash(_BODIES["alpha"]),
            "bravo": content_hash(_BODIES["bravo"]),
        }
        assert event.payload["disclosure"]["pointer_item_ids"] == ["bravo"]

    def test_without_a_session_the_pointer_row_records_content_hash_too(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        first = _build(builder)
        second = _build(builder)
        assert _forms(first) == _forms(second) == {"alpha": "body", "bravo": "pointer"}
        for event in _events(log):
            assert event.payload["injected_item_hashes"]["bravo"] == content_hash(
                _BODIES["bravo"]
            )
            assert event.payload["rejected_items"] == []


class TestSecondRequestRule:
    def test_pointer_then_pointer_is_withheld_and_recorded(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        strategy.items = [_doc("charlie", 0.95), _doc("alpha", 0.9), _doc("bravo", 0.8)]
        second = _build(builder, session_id="s1")
        assert _forms(second) == {"charlie": "body"}
        assert _reasons(second) == {
            "alpha": "session_dedup",
            "bravo": SESSION_DEDUP_POINTER_REPEAT_REASON,
        }
        withholding = second.metadata["withholding"]
        assert withholding["total"] == 2
        assert withholding["by_reason"] == {
            "session_dedup": 1,
            SESSION_DEDUP_POINTER_REPEAT_REASON: 1,
        }
        assert withholding["withheld_item_ids"] == ["alpha", "bravo"]

        event = _events(log)[-1]
        rejected = {r["item_id"]: r["reason"] for r in event.payload["rejected_items"]}
        assert rejected["bravo"] == SESSION_DEDUP_POINTER_REPEAT_REASON
        # Nothing served bravo, so the event neither hashes nor demotes it.
        assert "bravo" not in event.payload["injected_item_hashes"]
        assert event.payload["injected_item_ids"] == ["charlie"]
        assert event.payload["disclosure"]["pointer_item_ids"] == []
        assert event.payload["disclosure"]["pointer_count"] == 0
        # The freed slot is not backfilled. The walk charged bravo, so the
        # trace keeps its step, marked withheld and not included.
        trace = event.payload["budget_trace"]
        assert [s["item_id"] for s in trace] == ["charlie", "bravo"]
        assert [s["included"] for s in trace] == [True, False]
        assert trace[1]["withheld"] == SESSION_DEDUP_POINTER_REPEAT_REASON

    def test_withheld_pointer_does_not_shift_later_items_into_bodies(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        strategy.items = [
            _doc("charlie", 0.95),
            _doc("bravo", 0.8),
            _doc("delta", 0.7),
        ]
        second = _build(builder, session_id="s1")
        assert _forms(second) == {"charlie": "body", "delta": "pointer"}
        assert [i.rank for i in second.items] == [1, 2]

    def test_trace_after_a_withheld_pointer_restates_the_running_total(
        self, log: SQLiteEventLog
    ) -> None:
        """A short tail item stays a body; its running total drops the gap."""
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        strategy.items = [
            _doc("charlie", 0.95),
            _doc("bravo", 0.8),
            _doc("echo", 0.7, body="Echo: short."),
        ]
        second = _build(builder, session_id="s1")
        assert _forms(second) == {"charlie": "body", "echo": "body"}
        trace = _events(log)[-1].payload["budget_trace"]
        assert [s["item_id"] for s in trace] == ["charlie", "bravo", "echo"]
        assert trace[1]["withheld"] == SESSION_DEDUP_POINTER_REPEAT_REASON
        assert trace[2]["running_total"] == sum(
            s["item_tokens"] for s in trace if s["included"]
        )

    def test_pointer_then_body_is_served_once_then_suppressed(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        # alpha is suppressed (body), so bravo reaches rank 1 and a body.
        second = _build(builder, session_id="s1")
        assert _forms(second) == {"bravo": "body"}
        assert second.items[0].excerpt == _BODIES["bravo"]

        third = _build(builder, session_id="s1")
        assert third.items == []
        assert _reasons(third) == {"alpha": "session_dedup", "bravo": "session_dedup"}

    def test_body_then_anything_is_suppressed(self, log: SQLiteEventLog) -> None:
        strategy = _Switchable([_doc("bravo", 0.9), _doc("alpha", 0.8)])
        builder = _builder(log, strategy)
        first = _build(builder, session_id="s1")
        assert _forms(first) == {"bravo": "body", "alpha": "pointer"}

        # bravo would now be a pointer, then a body: suppressed either way.
        strategy.items = [_doc("charlie", 0.95), _doc("bravo", 0.9)]
        second = _build(builder, session_id="s1")
        assert _reasons(second)["bravo"] == "session_dedup"
        strategy.items = [_doc("bravo", 0.9)]
        third = _build(builder, session_id="s1")
        assert third.items == []
        assert _reasons(third) == {"bravo": "session_dedup"}

    def test_changed_content_is_reserved_even_as_a_pointer(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        edited = _BODIES["bravo"].replace("ack before commit", "ack after commit")
        strategy.items = [
            _doc("charlie", 0.95),
            _doc("alpha", 0.9),
            _doc("bravo", 0.8, body=edited),
        ]
        second = _build(builder, session_id="s1")
        assert _forms(second) == {"charlie": "body", "bravo": "pointer"}
        assert _reasons(second) == {"alpha": "session_dedup"}

    def test_refresh_serves_everything_in_its_usual_form(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        strategy.items = [_doc("charlie", 0.95), _doc("alpha", 0.9), _doc("bravo", 0.8)]
        refreshed = _build(builder, session_id="s1", refresh=True)
        assert _forms(refreshed) == {
            "charlie": "body",
            "alpha": "pointer",
            "bravo": "pointer",
        }
        assert _reasons(refreshed) == {}

    def test_seen_as_body_once_and_pointer_once_is_suppressed(
        self, log: SQLiteEventLog
    ) -> None:
        """Body anywhere in the window wins over a pointer serving."""
        strategy = _Switchable([_doc("bravo", 0.9)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")  # bravo as a body
        strategy.items = [_doc("alpha", 0.95), _doc("bravo", 0.9)]
        _build(builder, session_id="s1", refresh=True)  # bravo as a pointer
        strategy.items = [_doc("bravo", 0.9)]
        third = _build(builder, session_id="s1")
        assert third.items == []
        assert _reasons(third) == {"bravo": "session_dedup"}


class TestSectionedPath:
    def test_flat_pointer_then_sectioned_body_then_suppressed(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        builder = _builder(log, strategy)
        _build(builder, session_id="s1")

        sections = [SectionRequest(name="all")]
        second = builder.build_sectioned(
            "widget notes", sections=sections, session_id="s1", clearance="restricted"
        )
        # The sectioned path never demotes, so bravo gets its one body.
        assert [i.item_id for i in second.all_items] == ["bravo"]
        assert second.all_items[0].excerpt == _BODIES["bravo"]
        sectioned_event = _events(log)[-1]
        assert sectioned_event.payload["injected_item_hashes"] == {
            "bravo": content_hash(_BODIES["bravo"])
        }

        third = builder.build_sectioned(
            "widget notes", sections=sections, session_id="s1", clearance="restricted"
        )
        assert third.all_items == []
        # And a flat build reads the sectioned row as a body serving.
        strategy.items = [_doc("charlie", 0.95), _doc("bravo", 0.8)]
        flat = _build(builder, session_id="s1")
        assert _reasons(flat) == {"bravo": "session_dedup"}


class TestOldShapeRows:
    def _old_pointer_row(self, log: SQLiteEventLog, served: PackItem) -> None:
        """A row as a pre-#1426 builder wrote it: the pointer text's hash."""
        pointer = pointer_excerpt(served)
        log.append(
            Event(
                event_type=EventType.PACK_ASSEMBLED,
                source="pack_builder",
                entity_id="pack-old",
                entity_type="pack",
                payload={
                    "session_id": "s1",
                    "injected_item_ids": ["alpha", served.item_id],
                    "injected_item_hashes": {
                        "alpha": content_hash(_BODIES["alpha"]),
                        served.item_id: content_hash(pointer),
                    },
                    "disclosure": {
                        "mode": "graduated",
                        "body_items": 1,
                        "pointer_count": 1,
                        "pointer_item_ids": [served.item_id],
                    },
                },
            )
        )

    def test_old_pointer_hash_row_is_a_miss_and_reserves_once(
        self, log: SQLiteEventLog
    ) -> None:
        self._old_pointer_row(log, _doc("bravo", 0.8))
        strategy = _Switchable(
            [_doc("charlie", 0.95), _doc("alpha", 0.9), _doc("bravo", 0.8)]
        )
        builder = _builder(log, strategy)
        second = _build(builder, session_id="s1")
        # Exactly as before the fix: the pointer-text hash never matches, so
        # bravo is re-served (here as a pointer again).
        assert _forms(second) == {"charlie": "body", "bravo": "pointer"}
        assert _reasons(second) == {"alpha": "session_dedup"}

        # The new row covers it from here on: in the tail again, it is withheld.
        strategy.items = [_doc("delta", 0.97), _doc("bravo", 0.8)]
        third = _build(builder, session_id="s1")
        assert "bravo" not in _forms(third)
        assert _reasons(third)["bravo"] == SESSION_DEDUP_POINTER_REPEAT_REASON

    def test_row_without_a_disclosure_block_reads_as_bodies(
        self, log: SQLiteEventLog
    ) -> None:
        log.append(
            Event(
                event_type=EventType.PACK_ASSEMBLED,
                source="pack_builder",
                entity_id="pack-older",
                entity_type="pack",
                payload={
                    "session_id": "s1",
                    "injected_item_ids": ["bravo"],
                    "injected_item_hashes": {"bravo": content_hash(_BODIES["bravo"])},
                },
            )
        )
        strategy = _Switchable([_doc("bravo", 0.9)])
        pack = _build(_builder(log, strategy), session_id="s1")
        assert pack.items == []
        assert _reasons(pack) == {"bravo": "session_dedup"}


class TestHoldout:
    def test_held_out_pack_contributes_nothing_to_the_served_set(
        self, log: SQLiteEventLog
    ) -> None:
        strategy = _Switchable([_doc("alpha", 0.9), _doc("bravo", 0.8)])
        held = PackBuilder(
            strategies=[strategy],  # type: ignore[list-item]
            event_log=log,
            disclosure=DisclosureConfig(body_items=1),
            holdout_rate=1.0,
        )
        assert _build(held, session_id="s1").items == []
        (event,) = _events(log)
        assert event.payload["injected_item_hashes"] == {}

        after = _build(_builder(log, strategy), session_id="s1")
        assert _forms(after) == {"alpha": "body", "bravo": "pointer"}
