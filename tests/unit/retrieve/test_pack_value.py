"""Tests for served-context value density (``trellis.retrieve.pack_value``).

The measurement these guard is one this repo has repeatedly gotten wrong
in the same way: a ratio wired so it can only ever read one value. So the
first thing asserted is that ``useful_token_fraction`` *moves* — 0.0, a
middle value, and 1.0 are all reachable from real payload shapes — and
the rest guard the honesty rules (refusal below the minimum, sectioned
packs excluded with a count, uncited feedback kept out of the denominator).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pytest

from trellis.retrieve.pack_value import (
    GRAPH_SELECTION_NOT_GRAPH,
    GRAPH_SELECTION_UNSTAMPED,
    MIN_ATTRIBUTED_PACKS,
    NO_NAMESPACE,
    SUPPRESSED_NO_JUDGED_TOKENS,
    SUPPRESSED_THIN_SAMPLE,
    graph_selection_bucket,
    item_namespace,
    summarize_pack_value,
)
from trellis.retrieve.strategies import (
    GRAPH_SELECTION_CALLER_SEEDED,
    GRAPH_SELECTION_RECENCY_WINDOW,
    GRAPH_SELECTION_SEEDED,
)
from trellis.stores.base.event_log import Event, EventLog, EventType


class _FakeEventLog(EventLog):
    """In-memory event log — same shape as the one in test_token_tracker."""

    def __init__(self) -> None:
        self.events: list[Event] = []

    def _append(self, event: Event) -> None:
        self.events.append(event)

    def get_events(
        self,
        *,
        event_type: EventType | None = None,
        entity_id: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
        order: str = "asc",
        payload_filters: dict[str, str] | None = None,
    ) -> list[Event]:
        result = self.events
        if event_type is not None:
            result = [e for e in result if e.event_type == event_type]
        if entity_id is not None:
            result = [e for e in result if e.entity_id == entity_id]
        if since is not None:
            result = [e for e in result if e.occurred_at >= since]
        if until is not None:
            result = [e for e in result if e.occurred_at <= until]
        # Honouring ``order`` is what makes the truncation direction
        # testable at all: a fake that ignores it cannot fail when the
        # analyzers go back to silently dropping the newest rows (#374).
        result = sorted(result, key=lambda e: e.occurred_at, reverse=order == "desc")
        return result[:limit]

    def count(
        self,
        *,
        event_type: EventType | None = None,
        since: datetime | None = None,
    ) -> int:
        return len(self.get_events(event_type=event_type, since=since))

    def close(self) -> None:
        pass


def _emit_pack(
    log: _FakeEventLog,
    pack_id: str,
    items: list[tuple[str, int, str, str]],
    *,
    intent_family: str = "general_context",
) -> None:
    """Emit a flat PACK_ASSEMBLED. Items are ``(id, tokens, strategy, type)``."""
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "intent_family": intent_family,
            "injected_item_ids": [i[0] for i in items],
            "injected_items": [
                {
                    "item_id": item_id,
                    "estimated_tokens": tokens,
                    "strategy_source": strategy,
                    "item_type": item_type,
                    "rank": rank,
                }
                for rank, (item_id, tokens, strategy, item_type) in enumerate(items)
            ],
        },
    )


def _emit_sectioned_pack(log: _FakeEventLog, pack_id: str) -> None:
    """A ``build_sectioned`` pack: sections, and no ``injected_items[]``."""
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={"intent": "x", "section_count": 2, "sections": [], "total_items": 4},
    )


def _emit_feedback(
    log: _FakeEventLog,
    pack_id: str | None,
    *,
    helpful: list[str] | None = None,
    unhelpful: list[str] | None = None,
    intent_family: str = "general_context",
) -> None:
    payload: dict[str, Any] = {
        "helpful_item_ids": helpful or [],
        "unhelpful_item_ids": unhelpful or [],
        "intent_family": intent_family,
        "rating": 0.5,
        "success": True,
    }
    if pack_id is not None:
        payload["pack_id"] = pack_id
    log.emit(
        EventType.FEEDBACK_RECORDED, source="mcp", entity_id=pack_id, payload=payload
    )


def _populate(log: _FakeEventLog, count: int, *, helpful_per_pack: int = 1) -> None:
    """``count`` attributed packs, each 2 items of 100 tokens."""
    for index in range(count):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"{pack_id}_a", 100, "semantic", "vector"),
                (f"{pack_id}_b", 100, "keyword", "document"),
            ],
        )
        helpful = [f"{pack_id}_a", f"{pack_id}_b"][:helpful_per_pack]
        unhelpful = [i for i in (f"{pack_id}_a", f"{pack_id}_b") if i not in helpful]
        _emit_feedback(log, pack_id, helpful=helpful, unhelpful=unhelpful)


# ---------------------------------------------------------------------------
# The number must be able to move
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("helpful_per_pack", "expected"),
    [(0, 0.0), (1, 0.5), (2, 1.0)],
)
def test_useful_token_fraction_moves(helpful_per_pack: int, expected: float) -> None:
    """0.0, 0.5 and 1.0 are all reachable — the metric is not a constant."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS, helpful_per_pack=helpful_per_pack)
    report = summarize_pack_value(log, days=30)

    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS
    assert report.useful_token_fraction == expected


def test_fraction_tracks_token_weight_not_item_count() -> None:
    """A cited item's *size* moves the fraction, not just its existence."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"{pack_id}_big", 900, "semantic", "vector"),
                (f"{pack_id}_small", 100, "semantic", "vector"),
            ],
        )
        _emit_feedback(
            log,
            pack_id,
            helpful=[f"{pack_id}_small"],
            unhelpful=[f"{pack_id}_big"],
        )
    report = summarize_pack_value(log, days=30)
    # One of two items cited, but only a tenth of the tokens.
    assert report.useful_token_fraction == 0.1


# ---------------------------------------------------------------------------
# Refusal below the minimum
# ---------------------------------------------------------------------------


def test_refuses_ratio_below_minimum_attributed_packs() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS - 1)
    report = summarize_pack_value(log, days=30)

    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS - 1
    assert report.suppressed is True
    assert report.suppressed_reason == SUPPRESSED_THIN_SAMPLE
    # Refused, not zeroed — a reader must not mistake the two.
    assert report.useful_token_fraction is None
    assert report.unhelpful_token_fraction is None
    assert report.dollars_per_cited_item is None
    # The minimum is stated, and the raw evidence survives.
    assert report.min_attributed_packs == MIN_ATTRIBUTED_PACKS
    assert report.injected_tokens > 0
    assert any("below the" in note for note in report.notes)


def test_states_ratio_at_exactly_the_minimum() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    report = summarize_pack_value(log, days=30)

    assert report.suppressed is False
    assert report.useful_token_fraction is not None
    assert report.dollars_per_cited_item is not None


def test_axis_cells_are_suppressed_independently() -> None:
    """A stated headline does not license a thin per-axis cell."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    _emit_pack(
        log,
        "rare",
        [("rare_a", 100, "graph", "entity")],
        intent_family="asset_generation",
    )
    _emit_feedback(log, "rare", helpful=["rare_a"], intent_family="asset_generation")
    report = summarize_pack_value(log, days=30)

    assert report.suppressed is False
    families = {cell.key: cell for cell in report.by_intent_family}
    assert families["general_context"].suppressed is False
    rare = families["asset_generation"]
    assert rare.attributed_packs == 1
    assert rare.suppressed is True
    assert rare.suppressed_reason == SUPPRESSED_THIN_SAMPLE
    assert rare.useful_token_fraction is None
    # Counts still reported so the operator sees the evidence.
    assert rare.injected_tokens == 100
    assert rare.helpful_tokens == 100


# ---------------------------------------------------------------------------
# Structural exclusions, stated rather than silent
# ---------------------------------------------------------------------------


def test_sectioned_packs_excluded_and_counted() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    _emit_sectioned_pack(log, "sectioned_1")
    _emit_sectioned_pack(log, "sectioned_2")
    _emit_feedback(log, "sectioned_1", helpful=["whatever"])
    report = summarize_pack_value(log, days=30)

    assert report.sectioned_packs_excluded == 2
    assert report.flat_packs == MIN_ATTRIBUTED_PACKS
    # Citing a sectioned pack cannot contribute per-item rows.
    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS
    assert report.pack_targeted_unjoined == 1
    assert any("sectioned" in note for note in report.notes)


def test_uncited_pack_targeted_feedback_excluded_from_denominator() -> None:
    """Zero citations is absent signal, not evidence of a useless pack."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS, helpful_per_pack=2)
    _emit_pack(log, "ungraded", [("ungraded_a", 5000, "semantic", "vector")])
    _emit_feedback(log, "ungraded")  # names the pack, cites nothing

    report = summarize_pack_value(log, days=30)
    assert report.pack_targeted_feedback == MIN_ATTRIBUTED_PACKS + 1
    assert report.pack_targeted_uncited == 1
    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS
    # The 5000 uncited tokens never entered the denominator.
    assert report.injected_tokens == MIN_ATTRIBUTED_PACKS * 200
    assert report.useful_token_fraction == 1.0


def test_untargeted_feedback_ignored() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    for _ in range(20):
        _emit_feedback(log, None, helpful=["something"])
    report = summarize_pack_value(log, days=30)

    assert report.feedback_events == MIN_ATTRIBUTED_PACKS + 20
    assert report.pack_targeted_feedback == MIN_ATTRIBUTED_PACKS
    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS


# ---------------------------------------------------------------------------
# Buckets and hygiene
# ---------------------------------------------------------------------------


def test_unjudged_tokens_are_their_own_bucket() -> None:
    """Uncited is not unhelpful — the headline is a lower bound."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"{pack_id}_a", 100, "semantic", "vector"),
                (f"{pack_id}_b", 100, "semantic", "vector"),
                (f"{pack_id}_c", 100, "semantic", "vector"),
            ],
        )
        _emit_feedback(
            log, pack_id, helpful=[f"{pack_id}_a"], unhelpful=[f"{pack_id}_b"]
        )
    report = summarize_pack_value(log, days=30)

    assert report.helpful_tokens == 500
    assert report.unhelpful_tokens == 500
    assert report.unjudged_tokens == 500
    assert report.useful_token_fraction == pytest.approx(1 / 3, abs=1e-4)
    assert report.unjudged_token_fraction == pytest.approx(1 / 3, abs=1e-4)
    assert any("lower bound" in note for note in report.notes)


def test_cited_ids_not_served_are_counted() -> None:
    """A malformed citation deflates the numerator; surface it."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    _emit_feedback(log, "pack_0", helpful=["entity:pack_0_a"])  # wrong prefix
    report = summarize_pack_value(log, days=30)

    assert report.cited_ids_not_served == 1
    assert any("not served" in note for note in report.notes)


def test_the_note_separates_a_mis_spelled_id_from_an_invented_one() -> None:
    """The note has to say which kind of defect it found.

    "Not served" reads as the grader naming something out of thin air, and
    on the reference deployment it almost never is: 13 of 14 strays are the
    same pack's own ids with a namespace prefix added or dropped. Those two
    populations have different owners — a caller's id spelling versus
    retrieval — so a single count sends the reader to the wrong one.
    """
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    _emit_feedback(
        log,
        "pack_0",
        helpful=["entity:pack_0_a"],  # prefix added to an id it WAS served
        unhelpful=["nothing-like-this"],  # genuinely foreign
    )
    report = summarize_pack_value(log, days=30)

    assert report.cited_ids_not_served == 2
    note = next(note for note in report.notes if "not served" in note)
    assert "2 cited id(s) were not served" in note
    assert "1 of those" in note
    assert "different namespace prefix" in note


def test_a_prefix_dropped_stray_counts_as_a_near_miss_too() -> None:
    """The mirror shape, which is 4 of the 14 measured on production.

    A grader citing ``af366b3f`` for a served ``capture:claude-code:af366b3f``
    has the same defect as one citing ``entity:trace:X`` for ``trace:X``, and
    reporting only the first would leave a third of the near misses in the
    "invented" bucket.
    """
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    _emit_feedback(log, "pack_0", helpful=["pack_0_a"])
    _emit_pack(log, "pack_pfx", [("capture:cc:abc123", 100, "semantic", "document")])
    _emit_feedback(log, "pack_pfx", helpful=["abc123"])
    report = summarize_pack_value(log, days=30)

    assert report.cited_ids_not_served == 1
    note = next(note for note in report.notes if "not served" in note)
    assert "1 of those" in note


def test_served_membership_is_read_from_the_canonical_list() -> None:
    """The served set is ``injected_item_ids``, not the token loop's rows.

    The two agree on every pack this deployment has assembled (219 of 219,
    measured 2026-09-16), so this is a guard against drift rather than a
    live fix — but the direction matters: scoring a pack against the
    smaller of the two would invent strays out of a telemetry gap and
    attribute them to the grader.
    """
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id="pack_partial",
        entity_type="pack",
        payload={
            "intent_family": "general_context",
            # Served three; only one carries a per-item row.
            "injected_item_ids": ["a", "b", "c"],
            "injected_items": [
                {
                    "item_id": "a",
                    "estimated_tokens": 100,
                    "strategy_source": "semantic",
                    "item_type": "document",
                    "rank": 0,
                }
            ],
        },
    )
    _emit_feedback(log, "pack_partial", helpful=["b"], unhelpful=["c"])
    report = summarize_pack_value(log, days=30)

    assert report.cited_ids_not_served == 0


def test_helpful_wins_over_contradictory_unhelpful() -> None:
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(log, pack_id, [(f"{pack_id}_a", 100, "semantic", "vector")])
        _emit_feedback(
            log, pack_id, helpful=[f"{pack_id}_a"], unhelpful=[f"{pack_id}_a"]
        )
    report = summarize_pack_value(log, days=30)

    assert report.helpful_tokens == 500
    assert report.unhelpful_tokens == 0
    assert report.unjudged_tokens == 0


def test_multiple_graders_on_one_pack_union_not_double_count() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS - 1)
    _emit_pack(
        log,
        "shared",
        [("shared_a", 100, "semantic", "vector"), ("shared_b", 100, "graph", "entity")],
    )
    _emit_feedback(log, "shared", helpful=["shared_a"])
    _emit_feedback(log, "shared", helpful=["shared_b"])
    report = summarize_pack_value(log, days=30)

    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS
    # 200 tokens counted once, both items credited.
    assert report.injected_tokens == (MIN_ATTRIBUTED_PACKS - 1) * 200 + 200


# ---------------------------------------------------------------------------
# The call-level join on the new TOKEN_TRACKED.pack_id
# ---------------------------------------------------------------------------


def test_response_token_join_reports_zero_coverage_without_pack_id() -> None:
    """Legacy TOKEN_TRACKED rows carry no pack_id; say so, don't guess."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    for _ in range(4):
        log.emit(
            EventType.TOKEN_TRACKED,
            source="mcp:get_context",
            payload={
                "layer": "mcp",
                "operation": "get_context",
                "response_tokens": 900,
            },
        )
    report = summarize_pack_value(log, days=30)

    assert report.response_events == 4
    assert report.response_events_with_pack_id == 0
    assert report.response_pack_id_coverage == 0.0
    assert report.response_tokens_attributed == 0
    assert report.response_dollars_per_cited_item is None
    assert any(
        "no token_tracked event carries a pack_id" in n.lower() for n in report.notes
    )


def test_response_token_join_prices_attributed_packs() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    for index in range(MIN_ATTRIBUTED_PACKS):
        log.emit(
            EventType.TOKEN_TRACKED,
            source="mcp:get_context",
            payload={
                "layer": "mcp",
                "operation": "get_context",
                "response_tokens": 300,
                "pack_id": f"pack_{index}",
            },
        )
    # A pack-free operation must not dilute the join.
    log.emit(
        EventType.TOKEN_TRACKED,
        source="mcp:get_graph",
        payload={"layer": "mcp", "operation": "get_graph", "response_tokens": 50},
    )
    report = summarize_pack_value(log, days=30, price_per_mtok=3.0)

    assert report.response_events == MIN_ATTRIBUTED_PACKS + 1
    assert report.response_events_with_pack_id == MIN_ATTRIBUTED_PACKS
    assert report.attributed_packs_with_response_tokens == MIN_ATTRIBUTED_PACKS
    assert report.response_tokens_attributed == 300 * MIN_ATTRIBUTED_PACKS
    assert report.response_dollars_per_cited_item is not None


def test_repeated_response_events_for_one_pack_count_once() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    for _ in range(3):
        log.emit(
            EventType.TOKEN_TRACKED,
            source="mcp:get_context",
            payload={
                "layer": "mcp",
                "operation": "get_context",
                "response_tokens": 400,
                "pack_id": "pack_0",
            },
        )
    report = summarize_pack_value(log, days=30)

    assert report.attributed_packs_with_response_tokens == 1
    assert report.response_tokens_attributed == 400


# ---------------------------------------------------------------------------
# Empty / degenerate
# ---------------------------------------------------------------------------


def test_empty_event_log_refuses_rather_than_reporting_zero() -> None:
    report = summarize_pack_value(_FakeEventLog(), days=30)

    assert report.attributed_packs == 0
    assert report.suppressed is True
    assert report.useful_token_fraction is None
    assert report.dollars_per_cited_item is None
    assert report.injected_tokens == 0


def test_dollars_per_cited_item_scales_with_price() -> None:
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    cheap = summarize_pack_value(log, days=30, price_per_mtok=3.0)
    dear = summarize_pack_value(log, days=30, price_per_mtok=30.0)

    assert cheap.dollars_per_cited_item is not None
    assert dear.dollars_per_cited_item is not None
    assert dear.dollars_per_cited_item == pytest.approx(
        cheap.dollars_per_cited_item * 10, rel=1e-6
    )


def test_never_describes_itself_as_benefit() -> None:
    """Naming discipline is load-bearing: precision served != benefit."""
    log = _FakeEventLog()
    _populate(log, MIN_ATTRIBUTED_PACKS)
    report = summarize_pack_value(log, days=30)
    blob = " ".join(report.notes).lower()

    assert "not benefit" in blob
    for field in report.model_dump():
        assert "benefit" not in field


def test_cost_is_what_the_walk_charged_not_the_excerpt_read_cost() -> None:
    """An index-mode or graduated pack serves something other than its excerpt.

    ``injected_items[].estimated_tokens`` deliberately keeps carrying the
    excerpt *read* cost in index mode (#305), so pricing an index pack from
    it charges a body the prompt never carried. ``budget_trace[]`` records
    what was actually spent, and that is what the fraction is computed over.
    """
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"idx-{index}"
        log.append(
            Event(
                event_type=EventType.PACK_ASSEMBLED,
                source="pack_builder",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "index_mode": True,
                    "injected_items": [
                        {
                            "item_id": f"{pack_id}-a",
                            "item_type": "vector",
                            "strategy_source": "semantic",
                            # Read cost of the body the index line stands for.
                            "estimated_tokens": 120,
                        },
                        {
                            "item_id": f"{pack_id}-b",
                            "item_type": "vector",
                            "strategy_source": "semantic",
                            "estimated_tokens": 120,
                        },
                    ],
                    "budget_trace": [
                        # What the index lines actually cost.
                        {
                            "item_id": f"{pack_id}-a",
                            "item_tokens": 30,
                            "running_total": 30,
                            "included": True,
                        },
                        {
                            "item_id": f"{pack_id}-b",
                            "item_tokens": 30,
                            "running_total": 60,
                            "included": True,
                        },
                    ],
                },
            )
        )
        log.append(
            Event(
                event_type=EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [f"{pack_id}-a"],
                    "unhelpful_item_ids": [f"{pack_id}-b"],
                    "rating": 0.5,
                    "success": True,
                },
            )
        )

    report = summarize_pack_value(log)

    # 2 lines x 30 tokens x n packs — not 2 x 120.
    assert report.injected_tokens == 60 * MIN_ATTRIBUTED_PACKS
    assert report.helpful_tokens == 30 * MIN_ATTRIBUTED_PACKS
    assert report.useful_token_fraction == pytest.approx(0.5, abs=1e-4)


def test_a_pack_without_a_budget_trace_falls_back_to_estimated_tokens() -> None:
    """Every event written before budget_trace existed must still price."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"old-{index}"
        log.append(
            Event(
                event_type=EventType.PACK_ASSEMBLED,
                source="pack_builder",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "injected_items": [
                        {
                            "item_id": f"{pack_id}-a",
                            "item_type": "vector",
                            "strategy_source": "semantic",
                            "estimated_tokens": 100,
                        }
                    ],
                },
            )
        )
        log.append(
            Event(
                event_type=EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [f"{pack_id}-a"],
                    "rating": 1.0,
                    "success": True,
                },
            )
        )

    report = summarize_pack_value(log)

    assert report.injected_tokens == 100 * MIN_ATTRIBUTED_PACKS
    assert report.useful_token_fraction == pytest.approx(1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# by_item_namespace — the axis that separates what by_item_type collapses
# (#298)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("item_id", "expected"),
    [
        ("trace:01M0ZC5EQW0N77HHCKMX8F7MGZ", "trace"),
        ("artifact:src/trellis/retrieve/noise.py", "artifact"),
        # Only the FIRST segment is the namespace: a URL or a nested id
        # must not mint a bucket of one.
        ("artifact:https://github.com/ronsse/trellis-ai/pull/301", "artifact"),
        ("conversation:claude-ai:d0c5ee50#chunk-0", "conversation"),
        ("capture:claude-code:70da37f8664eb590", "capture"),
        ("corpus:notes/2026/x.md", "corpus"),
        # A bare ULID carries no namespace and must not be guessed at.
        ("01KZDAAGQK33PJSZE7HWFJ1B72", NO_NAMESPACE),
        ("", NO_NAMESPACE),
        ("plain-id-with-no-colon", NO_NAMESPACE),
        # Anchored lowercase, so an uppercase Crockford ULID cannot match
        # even if something later puts a colon in one.
        ("01KZD:SOMETHING", NO_NAMESPACE),
        ("UPPER:x", NO_NAMESPACE),
        # Bounded, so a pathological id cannot mint a giant axis key.
        (("a" * 40) + ":x", NO_NAMESPACE),
    ],
)
def test_item_namespace_reads_the_id_prefix(item_id: str, expected: str) -> None:
    assert item_namespace(item_id) == expected


def test_namespace_axis_separates_populations_item_type_collapses() -> None:
    """The #298 regression: one ``item_type``, three citation populations.

    Every row the graph strategy emits carries ``item_type="entity"``, so
    ``by_item_type`` reports one cell — the *average* of a name-only
    ``artifact:`` stub, a ``trace:`` stub and a curated entity. On the
    reference deployment those differ by more than an order of magnitude,
    which is why #298 could sit open against an instrument that could not
    show it.
    """
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                # All three are item_type="entity", strategy_source="graph".
                (f"artifact:src/mod_{index}.py", 100, "graph", "entity"),
                (f"trace:01TRACE{index}", 100, "graph", "entity"),
                (f"01ENTITY{index}", 100, "graph", "entity"),
            ],
        )
        _emit_feedback(
            log,
            pack_id,
            helpful=[f"01ENTITY{index}"],
            unhelpful=[f"artifact:src/mod_{index}.py"],
        )

    report = summarize_pack_value(log, days=30)

    # The old axis sees exactly one cell and reports the blended figure.
    assert [c.key for c in report.by_item_type] == ["entity"]
    # One helpful item in three: the average, which describes none of them.
    assert report.by_item_type[0].useful_token_fraction == pytest.approx(
        1 / 3, abs=1e-4
    )

    cells = {c.key: c for c in report.by_item_namespace}
    assert set(cells) == {"artifact", "trace", NO_NAMESPACE}
    # ...and the new one separates them: never cited, uncited, always cited.
    assert cells["artifact"].useful_token_fraction == 0.0
    assert cells["trace"].useful_token_fraction == 0.0
    assert cells[NO_NAMESPACE].useful_token_fraction == 1.0
    # trace: was never *judged* — that is not the same as unhelpful, and
    # the buckets must keep saying so.
    assert cells["trace"].unhelpful_tokens == 0
    assert cells["trace"].unjudged_tokens == 100 * MIN_ATTRIBUTED_PACKS
    assert cells["artifact"].unhelpful_tokens == 100 * MIN_ATTRIBUTED_PACKS


def test_namespace_axis_partitions_injected_tokens_exactly() -> None:
    """Every injected token lands in exactly one namespace cell."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"conversation:c{index}#chunk-0", 250, "semantic", "vector"),
                (f"artifact:a{index}.py", 7, "graph", "entity"),
                (f"01BARE{index}", 90, "keyword", "document"),
            ],
        )
        _emit_feedback(log, pack_id, helpful=[f"01BARE{index}"])

    report = summarize_pack_value(log, days=30)
    assert (
        sum(c.injected_tokens for c in report.by_item_namespace)
        == report.injected_tokens
    )
    for field in ("helpful_tokens", "unhelpful_tokens", "unjudged_tokens"):
        assert sum(getattr(c, field) for c in report.by_item_namespace) == getattr(
            report, field
        )


def test_namespace_cells_are_suppressed_independently() -> None:
    """A thin namespace refuses its ratio while the headline states one."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        items = [(f"conversation:c{index}", 100, "semantic", "vector")]
        # One pack alone carries an ``artifact:`` item.
        if index == 0:
            items.append(("artifact:only_once.py", 100, "graph", "entity"))
        _emit_pack(log, pack_id, items)
        _emit_feedback(log, pack_id, helpful=[f"conversation:c{index}"])

    report = summarize_pack_value(log, days=30)
    cells = {c.key: c for c in report.by_item_namespace}
    assert report.useful_token_fraction is not None
    assert cells["artifact"].attributed_packs == 1
    assert cells["artifact"].suppressed is True
    assert cells["artifact"].suppressed_reason == SUPPRESSED_THIN_SAMPLE
    assert cells["artifact"].useful_token_fraction is None
    # The raw evidence survives suppression — the operator sees the
    # counts, just not a ratio dressed as a finding.
    assert cells["artifact"].injected_tokens == 100
    assert cells["conversation"].suppressed is False


def test_namespace_axis_is_sorted_by_denominator() -> None:
    """Largest spender first — the same convention the other axes use."""
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"artifact:a{index}.py", 10, "graph", "entity"),
                (f"conversation:c{index}", 500, "semantic", "vector"),
                (f"trace:01T{index}", 60, "graph", "entity"),
            ],
        )
        _emit_feedback(log, pack_id, helpful=[f"conversation:c{index}"])

    report = summarize_pack_value(log, days=30)
    assert [c.key for c in report.by_item_namespace] == [
        "conversation",
        "trace",
        "artifact",
    ]


# ---------------------------------------------------------------------------
# The unjudged bucket — bound the headline, do not widen it (#364)
# ---------------------------------------------------------------------------


def _populate_with_unjudged(
    log: _FakeEventLog,
    count: int,
    *,
    helpful_tokens: int,
    unhelpful_tokens: int,
    unjudged_tokens: int,
) -> None:
    """``count`` packs, each with one item per verdict at the given weight."""
    for index in range(count):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                (f"{pack_id}_h", helpful_tokens, "semantic", "vector"),
                (f"{pack_id}_u", unhelpful_tokens, "semantic", "vector"),
                (f"{pack_id}_n", unjudged_tokens, "graph", "entity"),
            ],
        )
        _emit_feedback(
            log, pack_id, helpful=[f"{pack_id}_h"], unhelpful=[f"{pack_id}_u"]
        )


def test_headline_denominator_is_still_every_injected_token() -> None:
    """The one thing #364 must NOT do.

    Narrowing ``useful_token_fraction`` to the judged tokens would nearly
    triple it (0.0884 -> 0.1524 on the reference deployment) by discarding
    the population that makes it uncertain. That is the ``attribution_rate``
    failure mode run backwards, and it is pinned here rather than trusted
    to a docstring.
    """
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS,
        helpful_tokens=100,
        unhelpful_tokens=300,
        unjudged_tokens=600,
    )
    report = summarize_pack_value(log, days=30)

    assert report.injected_tokens == 1000 * MIN_ATTRIBUTED_PACKS
    assert report.useful_token_fraction == 0.1  # 100 / 1000, NOT 100 / 400
    assert report.judged_tokens == 400 * MIN_ATTRIBUTED_PACKS
    assert report.useful_token_fraction_judged == 0.25


def test_bound_interval_width_is_exactly_the_unjudged_share() -> None:
    """The identity that makes "how much of this is guesswork" readable.

    Held to full float precision rather than a tolerance: both ends are
    computed from the same integer counts over the same denominator, so
    any drift means one of them stopped being what it says it is.
    """
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS,
        helpful_tokens=100,
        unhelpful_tokens=300,
        unjudged_tokens=600,
    )
    report = summarize_pack_value(log, days=30)

    assert report.useful_token_fraction == 0.1
    assert report.useful_token_fraction_upper_bound == 0.7
    assert report.unjudged_token_fraction == 0.6
    lower = report.useful_token_fraction or 0.0
    upper = report.useful_token_fraction_upper_bound or 0.0
    assert round(upper - lower, 4) == report.unjudged_token_fraction


@pytest.mark.parametrize(
    ("helpful", "unhelpful", "unjudged", "expected_lower", "expected_judged"),
    [
        (100, 300, 600, 0.1, 0.25),
        (400, 100, 500, 0.4, 0.8),
        (0, 500, 500, 0.0, 0.0),
        (500, 500, 0, 0.5, 0.5),
    ],
)
def test_conditional_fraction_is_not_a_constant(
    helpful: int,
    unhelpful: int,
    unjudged: int,
    expected_lower: float,
    expected_judged: float,
) -> None:
    """Four reachable readings, including the one where the two coincide.

    With nothing unjudged the conditional collapses onto the headline —
    the boundary case that proves the second number is a function of the
    unjudged bucket and not a differently-scaled copy of the first.
    """
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS,
        helpful_tokens=helpful,
        unhelpful_tokens=unhelpful,
        unjudged_tokens=unjudged,
    )
    report = summarize_pack_value(log, days=30)

    assert report.useful_token_fraction == expected_lower
    assert report.useful_token_fraction_judged == expected_judged
    if unjudged == 0:
        assert report.useful_token_fraction_judged == report.useful_token_fraction
        assert report.useful_token_fraction_upper_bound == report.useful_token_fraction


def test_judged_coverage_travels_with_the_conditional() -> None:
    """A conditional published without its coverage reads like a full one."""
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS,
        helpful_tokens=100,
        unhelpful_tokens=300,
        unjudged_tokens=600,
    )
    report = summarize_pack_value(log, days=30)
    assert report.judged_token_coverage == 0.4
    assert report.judged_suppressed_reason == ""


def test_conditional_is_refused_when_nothing_was_graded() -> None:
    """``helpful / judged`` with an empty denominator is undefined, not 0.0.

    Reachable without a thin sample: every pack is cited, but with an id it
    never served (the malformed-id case ``cited_ids_not_served`` counts), so
    the packs are attributed while no served token carries a verdict.
    """
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(log, pack_id, [(f"{pack_id}_a", 100, "semantic", "vector")])
        _emit_feedback(log, pack_id, helpful=[f"entity:{pack_id}_a"])
    report = summarize_pack_value(log, days=30)

    assert report.attributed_packs == MIN_ATTRIBUTED_PACKS
    assert report.suppressed is False
    assert report.judged_tokens == 0
    assert report.useful_token_fraction == 0.0
    assert report.useful_token_fraction_judged is None
    assert report.judged_suppressed_reason == SUPPRESSED_NO_JUDGED_TOKENS
    assert report.cited_ids_not_served == MIN_ATTRIBUTED_PACKS


def test_thin_sample_refuses_the_conditional_too() -> None:
    """Suppression is applied to every reading, not just the headline —
    otherwise the refusal is trivially routed around."""
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS - 1,
        helpful_tokens=100,
        unhelpful_tokens=300,
        unjudged_tokens=600,
    )
    report = summarize_pack_value(log, days=30)

    assert report.suppressed is True
    assert report.useful_token_fraction is None
    assert report.useful_token_fraction_upper_bound is None
    assert report.useful_token_fraction_judged is None
    assert report.judged_token_coverage is None
    assert report.judged_suppressed_reason == SUPPRESSED_THIN_SAMPLE
    # The evidence still ships; only the ratios are refused.
    assert report.judged_tokens == 400 * (MIN_ATTRIBUTED_PACKS - 1)


def test_unjudged_share_varies_by_axis() -> None:
    """The per-axis story a single global unjudged fraction hides.

    Measured on the reference deployment, ``unjudged_token_fraction`` by
    strategy runs graph 0.548 / semantic 0.431 / keyword 0.362 — the axis
    with the best citation rate is also the least graded. If the per-cell
    field could only report the global figure it would be worthless, so
    this asserts the cells actually disagree.
    """
    log = _FakeEventLog()
    for index in range(MIN_ATTRIBUTED_PACKS):
        pack_id = f"pack_{index}"
        _emit_pack(
            log,
            pack_id,
            [
                # semantic: fully graded.
                (f"{pack_id}_s1", 100, "semantic", "vector"),
                (f"{pack_id}_s2", 100, "semantic", "vector"),
                # graph: half graded.
                (f"{pack_id}_g1", 100, "graph", "entity"),
                (f"{pack_id}_g2", 100, "graph", "entity"),
                # keyword: never graded at all.
                (f"{pack_id}_k1", 100, "keyword", "document"),
            ],
        )
        _emit_feedback(
            log,
            pack_id,
            helpful=[f"{pack_id}_s1", f"{pack_id}_g1"],
            unhelpful=[f"{pack_id}_s2"],
        )
    report = summarize_pack_value(log, days=30)
    by_strategy = {cell.key: cell for cell in report.by_strategy}

    assert by_strategy["semantic"].unjudged_token_fraction == 0.0
    assert by_strategy["graph"].unjudged_token_fraction == 0.5
    assert by_strategy["keyword"].unjudged_token_fraction == 1.0
    # And the conditional reading differs from the pessimistic one exactly
    # where grading is incomplete.
    assert by_strategy["semantic"].useful_token_fraction == 0.5
    assert by_strategy["semantic"].useful_token_fraction_judged == 0.5
    assert by_strategy["graph"].useful_token_fraction == 0.5
    assert by_strategy["graph"].useful_token_fraction_judged == 1.0
    # Nothing graded on the keyword axis: undefined, never zero.
    assert by_strategy["keyword"].useful_token_fraction == 0.0
    assert by_strategy["keyword"].useful_token_fraction_judged is None


def test_notes_state_the_interval_and_disclaim_the_conditional() -> None:
    """A reader who sees only the JSON must not be able to misread either."""
    log = _FakeEventLog()
    _populate_with_unjudged(
        log,
        MIN_ATTRIBUTED_PACKS,
        helpful_tokens=100,
        unhelpful_tokens=300,
        unjudged_tokens=600,
    )
    notes = " ".join(summarize_pack_value(log, days=30).notes)

    assert "lower bound" in notes
    assert "[10.0%, 70.0%]" in notes
    assert "missing at random" in notes
    assert "NOT a corrected" in notes


# ---------------------------------------------------------------------------
# by_graph_selection (#961): citations per serving, split by how the graph
# axis chose the candidate
# ---------------------------------------------------------------------------


def _row(
    item_id: str,
    *,
    strategy: str,
    selection: str | None = None,
    tokens: int = 100,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "item_id": item_id,
        "estimated_tokens": tokens,
        "strategy_source": strategy,
        "item_type": "entity" if strategy == "graph" else "document",
    }
    if selection is not None:
        row["graph_selection"] = selection
    return row


def _emit_rows(
    log: _FakeEventLog,
    pack_id: str,
    rows: list[dict[str, Any]],
    **extra: Any,
) -> None:
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "injected_item_ids": [r["item_id"] for r in rows],
            "injected_items": rows,
            **extra,
        },
    )


def _selection_window() -> _FakeEventLog:
    """Six attributed packs; every bucket reachable, one thin on purpose.

    Per pack ``pN``: a recency-window entity (helpful in p0, unhelpful in
    p1-p3, ungraded in p4-p5), a seeded entity (helpful in all six), a
    semantic document (never graded). ``caller_seeded`` appears in p0 and
    p1 only (two packs, below the minimum), and one unstamped graph entity
    in p5.
    """
    log = _FakeEventLog()
    for n in range(6):
        p = f"p{n}"
        rows = [
            _row(f"{p}_rw", strategy="graph", selection=GRAPH_SELECTION_RECENCY_WINDOW),
            _row(f"{p}_sd", strategy="graph", selection=GRAPH_SELECTION_SEEDED),
            _row(f"{p}_doc", strategy="semantic"),
        ]
        helpful = [f"{p}_sd"]
        unhelpful: list[str] = []
        if n == 0:
            helpful.append(f"{p}_rw")
        elif n <= 3:
            unhelpful.append(f"{p}_rw")
        if n <= 1:
            rows.append(
                _row(
                    f"{p}_cs", strategy="graph", selection=GRAPH_SELECTION_CALLER_SEEDED
                )
            )
            (helpful if n == 0 else unhelpful).append(f"{p}_cs")
        if n == 5:
            rows.append(_row(f"{p}_old", strategy="graph"))
        _emit_rows(log, p, rows)
        _emit_feedback(log, p, helpful=helpful, unhelpful=unhelpful)
    return log


def test_graph_selection_splits_servings_into_helpful_unhelpful_unjudged() -> None:
    report = summarize_pack_value(_selection_window(), days=30)
    cells = {c.key: c for c in report.by_graph_selection}

    recency = cells[GRAPH_SELECTION_RECENCY_WINDOW]
    assert (recency.servings, recency.attributed_packs) == (6, 6)
    assert (
        recency.helpful_servings,
        recency.unhelpful_servings,
        recency.unjudged_servings,
    ) == (1, 3, 2)
    assert recency.helpful_per_serving == 0.1667
    assert recency.unhelpful_per_serving == 0.5
    assert recency.unjudged_per_serving == 0.3333

    seeded = cells[GRAPH_SELECTION_SEEDED]
    assert (seeded.servings, seeded.helpful_servings) == (6, 6)
    assert seeded.helpful_per_serving == 1.0
    assert seeded.unhelpful_per_serving == 0.0

    # The non-graph bucket takes the semantic documents and nothing else.
    other = cells[GRAPH_SELECTION_NOT_GRAPH]
    assert (other.servings, other.unjudged_servings) == (6, 6)


def test_graph_selection_buckets_reconcile_to_the_total() -> None:
    report = summarize_pack_value(_selection_window(), days=30)
    cells = report.by_graph_selection

    # 6 recency + 6 seeded + 2 caller_seeded + 1 unstamped + 6 non-graph.
    assert report.attributed_servings == 21
    assert sum(c.servings for c in cells) == report.attributed_servings
    for cell in cells:
        assert (
            cell.helpful_servings + cell.unhelpful_servings + cell.unjudged_servings
            == cell.servings
        )
    # The same population the headline reads: 21 servings of 100 tokens.
    assert report.injected_tokens == 100 * report.attributed_servings


def test_graph_selection_buckets_have_a_fixed_order_and_an_empty_one_is_zero() -> None:
    report = summarize_pack_value(_FakeEventLog(), days=30)

    assert [c.key for c in report.by_graph_selection] == [
        GRAPH_SELECTION_RECENCY_WINDOW,
        GRAPH_SELECTION_SEEDED,
        GRAPH_SELECTION_CALLER_SEEDED,
        GRAPH_SELECTION_UNSTAMPED,
        GRAPH_SELECTION_NOT_GRAPH,
    ]
    assert report.attributed_servings == 0
    assert all(
        c.servings == 0 and c.helpful_per_serving is None
        for c in report.by_graph_selection
    )


def test_thin_graph_selection_bucket_keeps_counts_and_refuses_rates() -> None:
    report = summarize_pack_value(_selection_window(), days=30)
    cells = {c.key: c for c in report.by_graph_selection}

    caller = cells[GRAPH_SELECTION_CALLER_SEEDED]
    assert (caller.servings, caller.attributed_packs) == (2, 2)
    assert (caller.helpful_servings, caller.unhelpful_servings) == (1, 1)
    assert caller.suppressed is True
    assert caller.suppressed_reason == SUPPRESSED_THIN_SAMPLE
    assert caller.helpful_per_serving is None
    assert caller.unhelpful_per_serving is None

    # The headline and a well-populated bucket are stated regardless.
    assert report.suppressed is False
    assert cells[GRAPH_SELECTION_RECENCY_WINDOW].suppressed is False


def test_graph_item_without_a_stamp_is_its_own_bucket_not_the_window() -> None:
    report = summarize_pack_value(_selection_window(), days=30)
    cells = {c.key: c for c in report.by_graph_selection}

    assert cells[GRAPH_SELECTION_UNSTAMPED].servings == 1
    # Absence of the stamp must not inflate the recency window's n.
    assert cells[GRAPH_SELECTION_RECENCY_WINDOW].servings == 6
    assert any(GRAPH_SELECTION_UNSTAMPED in note for note in report.notes)


def test_holdout_pack_is_dropped_from_graph_selection() -> None:
    """A withheld pack's would-be servings and their feedback count for nothing."""
    log = _selection_window()
    _emit_rows(
        log,
        "held",
        [_row("held_rw", strategy="graph", selection=GRAPH_SELECTION_RECENCY_WINDOW)],
        holdout=True,
        holdout_rate=0.5,
    )
    _emit_feedback(log, "held", unhelpful=["held_rw"])

    report = summarize_pack_value(log, days=30)
    recency = {c.key: c for c in report.by_graph_selection}[
        GRAPH_SELECTION_RECENCY_WINDOW
    ]

    assert recency.servings == 6
    assert recency.unhelpful_servings == 3
    assert report.attributed_servings == 21
    assert report.attributed_packs == 6


def test_uncited_pack_contributes_no_graph_selection_servings() -> None:
    """An ungraded pack is no evidence either way, as for every other axis."""
    log = _selection_window()
    _emit_rows(
        log,
        "silent",
        [_row("silent_rw", strategy="graph", selection=GRAPH_SELECTION_RECENCY_WINDOW)],
    )
    report = summarize_pack_value(log, days=30)

    assert report.attributed_servings == 21


def test_unrecognised_stamp_gets_its_own_bucket_after_the_known_ones() -> None:
    log = _selection_window()
    _emit_rows(
        log,
        "future",
        [
            _row("future_x", strategy="graph", selection="a_later_mode"),
            _row("future_h", strategy="semantic"),
        ],
    )
    _emit_feedback(log, "future", helpful=["future_h"])
    report = summarize_pack_value(log, days=30)

    assert report.by_graph_selection[-1].key == "a_later_mode"
    assert report.by_graph_selection[-1].servings == 1
    assert sum(c.servings for c in report.by_graph_selection) == (
        report.attributed_servings
    )


@pytest.mark.parametrize(
    ("row", "bucket"),
    [
        (
            {"graph_selection": "seeded", "strategy_source": "graph"},
            "seeded",
        ),
        # The stamp is the sharper signal: an id a document axis won on
        # still reads as the graph selection that stamped it.
        (
            {"graph_selection": "recency_window", "strategy_source": "semantic"},
            "recency_window",
        ),
        (
            {"graph_selection": "  ", "strategy_source": "graph"},
            GRAPH_SELECTION_UNSTAMPED,
        ),
        ({"strategy_source": "graph"}, GRAPH_SELECTION_UNSTAMPED),
        ({"strategy_source": "keyword"}, GRAPH_SELECTION_NOT_GRAPH),
        ({}, GRAPH_SELECTION_NOT_GRAPH),
    ],
)
def test_graph_selection_bucket(row: dict[str, Any], bucket: str) -> None:
    assert graph_selection_bucket(row) == bucket


# ---------------------------------------------------------------------------
# by_graph_seed_namespace: citations per serving, split by the seed path the
# graph axis recorded on the item (``graph_seed_namespace``)
# ---------------------------------------------------------------------------


def _ns_row(item_id: str, *, selection: str, namespace: str | None) -> dict[str, Any]:
    from trellis.retrieve.strategies import GRAPH_SEED_NAMESPACE_KEY

    row = _row(item_id, strategy="graph", selection=selection)
    if namespace is not None:
        row[GRAPH_SEED_NAMESPACE_KEY] = namespace
    return row


def _namespace_window() -> _FakeEventLog:
    """Six attributed packs, each with one row per seed-path shape.

    Per pack ``pN``: a ``domain``-seeded entity (helpful), a ``tool``-seeded
    entity (unhelpful), an ``alias``-seeded entity (ungraded), a seeded entity
    from a build before the record existed (no key, helpful), a recency-window
    entity, and a semantic document.
    """
    log = _FakeEventLog()
    for n in range(6):
        p = f"p{n}"
        rows = [
            _ns_row(f"{p}_d", selection=GRAPH_SELECTION_SEEDED, namespace="domain"),
            _ns_row(f"{p}_t", selection=GRAPH_SELECTION_SEEDED, namespace="tool"),
            _ns_row(f"{p}_a", selection=GRAPH_SELECTION_SEEDED, namespace="alias"),
            _ns_row(f"{p}_old", selection=GRAPH_SELECTION_SEEDED, namespace=None),
            _ns_row(
                f"{p}_rw", selection=GRAPH_SELECTION_RECENCY_WINDOW, namespace=None
            ),
            _row(f"{p}_doc", strategy="semantic"),
        ]
        _emit_rows(log, p, rows)
        _emit_feedback(log, p, helpful=[f"{p}_d", f"{p}_old"], unhelpful=[f"{p}_t"])
    return log


def test_seed_namespace_splits_servings_by_the_recorded_path() -> None:
    from trellis.retrieve.pack_value import (
        GRAPH_SEED_NAMESPACE_UNRECORDED,
        GRAPH_SEED_NAMESPACE_UNSEEDED,
    )

    report = summarize_pack_value(_namespace_window(), days=30)
    cells = {c.key: c for c in report.by_graph_seed_namespace}

    assert (cells["domain"].servings, cells["domain"].helpful_servings) == (6, 6)
    assert (cells["tool"].servings, cells["tool"].unhelpful_servings) == (6, 6)
    assert (cells["alias"].servings, cells["alias"].unjudged_servings) == (6, 6)
    # A row from before the record existed is counted, as unrecorded.
    old = cells[GRAPH_SEED_NAMESPACE_UNRECORDED]
    assert (old.servings, old.helpful_servings) == (6, 6)
    assert cells[GRAPH_SEED_NAMESPACE_UNSEEDED].servings == 6
    assert cells[GRAPH_SELECTION_NOT_GRAPH].servings == 6
    assert cells["team"].servings == 0


def test_seed_namespace_buckets_reconcile_to_the_total_and_drop_no_row() -> None:
    report = summarize_pack_value(_namespace_window(), days=30)
    assert report.attributed_servings == 36
    assert (
        sum(c.servings for c in report.by_graph_seed_namespace)
        == report.attributed_servings
        == sum(c.servings for c in report.by_graph_selection)
    )


def test_seed_namespace_buckets_have_a_fixed_order() -> None:
    report = summarize_pack_value(_FakeEventLog(), days=30)
    assert [c.key for c in report.by_graph_seed_namespace] == [
        "domain",
        "team",
        "artifact",
        "agent",
        "tool",
        "alias",
        "caller",
        "seed_ids",
        "bare_id",
        "unattributed",
        "unrecorded",
        "(recency window)",
        GRAPH_SELECTION_NOT_GRAPH,
    ]


def test_holdout_pack_is_dropped_from_seed_namespace() -> None:
    log = _namespace_window()
    _emit_rows(
        log,
        "held",
        [_ns_row("held_d", selection=GRAPH_SELECTION_SEEDED, namespace="domain")],
        holdout=True,
        holdout_rate=0.5,
    )
    _emit_feedback(log, "held", unhelpful=["held_d"])

    report = summarize_pack_value(log, days=30)
    domain = {c.key: c for c in report.by_graph_seed_namespace}["domain"]
    assert (domain.servings, domain.unhelpful_servings) == (6, 0)
