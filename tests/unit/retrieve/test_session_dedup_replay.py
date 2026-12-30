"""A withheld pointer repeat keeps the walk reproducible (#1426).

Session dedup withholds an unchanged item the session had only as a pointer
when disclosure would make it a pointer again. That happens after the token
walk, which has already charged the item. ``PACK_ASSEMBLED`` must still let a
reader re-run that walk: the step stays in ``budget_trace`` as
``included=False`` with ``withheld`` naming the reason and ``item_tokens`` at
the walk's charge, the rejected row carries the same price, and
:mod:`trellis.retrieve.pack_replay` charges such a step without serving it.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest

from trellis.feedback.models import PackFeedback
from trellis.feedback.recording import record_feedback
from trellis.retrieve import pack_replay
from trellis.retrieve.disclosure import (
    SESSION_DEDUP_POINTER_REPEAT_REASON,
    DisclosureConfig,
)
from trellis.retrieve.pack_builder import PackBuilder
from trellis.retrieve.relevance_cutoff_replay import POOL_REJECTION_REASONS
from trellis.retrieve.telemetry import KNOWN_REJECTION_REASONS
from trellis.schemas.pack import PackBudget, PackItem
from trellis.stores.base.event_log import EventType
from trellis.stores.sqlite.event_log import SQLiteEventLog
from trellis_wire import withholding as wire_withholding

_FILLER = "lorem ipsum dolor sit amet "


def _doc(item_id: str, score: float, version: int = 0) -> PackItem:
    return PackItem(
        item_id=item_id,
        item_type="document",
        excerpt=f"{item_id} body v{version}: " + _FILLER * 8,
        relevance_score=score,
    )


class _Switchable:
    name = "kw"

    def __init__(self) -> None:
        self.items: list[PackItem] = []

    def search(self, *_args: Any, **_kwargs: Any) -> list[PackItem]:
        return [item.model_copy() for item in self.items]


@pytest.fixture
def log(tmp_path: Path):
    event_log = SQLiteEventLog(tmp_path / "events.db")
    yield event_log
    event_log.close()


def _ranked(ids: list[str]) -> list[PackItem]:
    return [_doc(item_id, 1 - n / 100) for n, item_id in enumerate(ids)]


def _token_bound_withholding_pack(
    log: SQLiteEventLog, tmp_path: Path
) -> tuple[Any, dict[str, Any]]:
    """The gate's reproduction: two pointers withheld on a token-bound pack."""
    strategy = _Switchable()
    builder = PackBuilder(
        strategies=[strategy],  # type: ignore[list-item]
        event_log=log,
        disclosure=DisclosureConfig(body_items=2),
    )
    strategy.items = _ranked(["A", "B", "C", "D", "E", "F"])
    first = builder.build(
        "walk",
        clearance="restricted",
        session_id="s1",
        budget=PackBudget(max_tokens=8000),
    )
    strategy.items = _ranked(["N1", "N2", "C", "D", "N3", "N4", "N5", "N6"])
    second = builder.build(
        "walk",
        clearance="restricted",
        session_id="s1",
        budget=PackBudget(max_items=10, max_tokens=420),
    )
    for pack in (first, second):
        record_feedback(
            PackFeedback.from_agent_signal(
                run_id="r",
                pack_id=pack.pack_id,
                helpful_item_ids=[pack.items[0].item_id],
            ),
            log_dir=tmp_path / "fb",
            event_log=log,
            pack_id=pack.pack_id,
        )
    event = log.get_events(event_type=EventType.PACK_ASSEMBLED, limit=5, order="desc")[
        0
    ]
    return second, event.payload


def _walk_problem(payload: dict[str, Any]) -> str | None:
    """Why the recorded walk does not re-run from ``payload``, or ``None``."""
    candidates = pack_replay._candidates(payload, (set(), set()))
    if isinstance(candidates, str):
        return candidates
    budget = pack_replay._walk_budget(payload)
    assert budget is not None
    admitted = pack_replay._walk(candidates, budget, payload.get("budget_max_items"))
    if admitted != {c.item_id for c in candidates if c.included}:
        return "walk_not_reproduced"
    plan = pack_replay._plan_refill(
        payload, payload["rejected_items"], set(), (set(), set())
    )
    return plan if isinstance(plan, str) else None


def _served_invariants(payload: dict[str, Any]) -> None:
    trace = payload["budget_trace"]
    included = [s["item_id"] for s in trace if s["included"]]
    assert included == payload["injected_item_ids"]
    assert payload["token_total_estimated"] == sum(
        s["item_tokens"] for s in trace if s["included"]
    )


class TestWithheldStepRecord:
    def test_withheld_step_stays_in_the_trace_at_its_walk_charge(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        pack, payload = _token_bound_withholding_pack(log, tmp_path)
        trace = {s["item_id"]: s for s in payload["budget_trace"]}
        assert [s["item_id"] for s in payload["budget_trace"]] == [
            "N1",
            "N2",
            "C",
            "D",
            "N3",
            "N4",
            "N5",
            "N6",
        ]
        rows = {r["item_id"]: r for r in payload["rejected_items"]}
        for item_id in ("C", "D"):
            step = trace[item_id]
            assert step["included"] is False
            assert step["withheld"] == SESSION_DEDUP_POINTER_REPEAT_REASON
            assert "walk_tokens" not in step
            # Priced at the walk's charge, like a token_budget row.
            assert rows[item_id]["reason"] == SESSION_DEDUP_POINTER_REPEAT_REASON
            assert rows[item_id]["estimated_tokens"] == step["item_tokens"]
            assert step["item_tokens"] > 0
        # The pack paid nothing for a withheld step: the served total
        # carries through it unchanged.
        assert trace["C"]["running_total"] == trace["N2"]["running_total"]
        assert trace["N3"]["running_total"] == (
            trace["N2"]["running_total"] + trace["N3"]["item_tokens"]
        )
        assert "withheld" not in trace["N6"]
        _served_invariants(payload)
        assert [i.item_id for i in pack.items] == payload["injected_item_ids"]

    def test_the_model_carries_the_same_step(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        pack, _ = _token_bound_withholding_pack(log, tmp_path)
        steps = {s.item_id: s for s in pack.retrieval_report.budget_trace}
        assert steps["C"].withheld == SESSION_DEDUP_POINTER_REPEAT_REASON
        assert steps["N1"].withheld is None
        assert [
            r.estimated_tokens
            for r in pack.retrieval_report.rejected_items
            if r.reason == SESSION_DEDUP_POINTER_REPEAT_REASON
        ] == [steps["C"].item_tokens, steps["D"].item_tokens]

    def test_a_pack_that_withholds_nothing_has_no_withheld_key(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _token_bound_withholding_pack(log, tmp_path)
        first = log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=5, order="asc"
        )[0]
        assert first.payload["budget_trace"]
        assert all("withheld" not in s for s in first.payload["budget_trace"])


class TestReplayReproducesTheWalk:
    def test_rewalk_equals_the_recorded_included_set(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _, payload = _token_bound_withholding_pack(log, tmp_path)
        candidates = pack_replay._candidates(payload, (set(), set()))
        assert not isinstance(candidates, str)
        assert [c.item_id for c in candidates if c.withheld_after_walk] == ["C", "D"]
        budget = pack_replay._walk_budget(payload)
        assert budget is not None
        assert pack_replay._walk(candidates, budget, 10) == {
            "N1",
            "N2",
            "N3",
            "N4",
            "N5",
        }
        assert _walk_problem(payload) is None

    def test_identity_replay_has_no_token_delta(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _token_bound_withholding_pack(log, tmp_path)
        report = pack_replay.replay_pack_value(
            log, policy=pack_replay.ReplayPolicy(body_items=2)
        )
        assert report.attributed_packs == 2
        assert report.token_delta == 0.0
        assert report.admitted_ungraded_items == 0
        assert report.baseline.items == report.counterfactual.items

    def test_disclosure_off_serves_the_withheld_items_as_bodies(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        """With no graduation the builder would have given them bodies."""
        _, payload = _token_bound_withholding_pack(log, tmp_path)
        candidates = pack_replay._candidates(payload, (set(), set()))
        assert not isinstance(candidates, str)
        served, ungraded = pack_replay._price(
            candidates,
            max_tokens=pack_replay._walk_budget(payload) or 0,
            policy=pack_replay.ReplayPolicy(),
        )
        bodies = [c.item_id for c, _, is_pointer in served if not is_pointer]
        assert {"C", "D"} <= set(bodies)
        assert ungraded == 2

    def test_unreadable_withheld_value_is_refused(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _, payload = _token_bound_withholding_pack(log, tmp_path)
        bad = dict(payload)
        bad["budget_trace"] = [dict(s) for s in payload["budget_trace"]]
        bad["budget_trace"][2]["withheld"] = 1
        assert pack_replay._candidates(bad, (set(), set())) == "trace_unreadable"

    def test_reorder_replays_refuse_a_withholding_pack(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _token_bound_withholding_pack(log, tmp_path)
        report = pack_replay.replay_authority_rank(log)
        assert report.unmodelled_reasons.get("pointer_repeat_withheld") == 1

    def test_feedback_prior_replay_refuses_a_withholding_pack(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _token_bound_withholding_pack(log, tmp_path)
        report = pack_replay.replay_feedback_prior(log)
        assert report.unmodelled_reasons.get("pointer_repeat_withheld") == 1

    def test_affinity_replay_refuses_a_withholding_pack(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        _token_bound_withholding_pack(log, tmp_path)
        report = pack_replay.replay_affinity(log, document_store=None)
        assert report.unmodelled_reasons.get("pointer_repeat_withheld") == 1
        assert report.replayed_packs == 0


class _Fixed:
    """A strategy that returns the items it was last given."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.items: list[PackItem] = []

    def search(self, *_args: Any, **_kwargs: Any) -> list[PackItem]:
        return [item.model_copy() for item in self.items]


def _sized(
    item_id: str, score: float, repeats: int, stamp: str | None = None
) -> PackItem:
    return PackItem(
        item_id=item_id,
        item_type="entity" if stamp else "document",
        excerpt=f"{item_id} body: " + "lorem ipsum dolor sit amet " * repeats,
        relevance_score=score,
        metadata={"graph_selection": stamp} if stamp else {},
        strategy_source="graph" if stamp else "kw",
    )


class TestGraphSelectionRefillFreesAWithheldGraphRow:
    """A withheld graph-axis pointer repeat was charged by the walk.

    Withholding its stamp removes it before the walk, so its charge is free
    for the candidates behind it: the replay must predict what a real
    rebuild without the stamped items serves.
    """

    STAMP = "recency_window"

    def _second_pack(
        self, tmp_path: Path, tag: str, *, drop_stamped: bool
    ) -> tuple[SQLiteEventLog, list[str]]:
        log = SQLiteEventLog(tmp_path / f"{tag}.db")
        keyword, graph = _Fixed("kw"), _Fixed("graph")
        builder = PackBuilder(
            strategies=[keyword, graph],  # type: ignore[list-item]
            event_log=log,
            disclosure=DisclosureConfig(body_items=1),
        )
        # Round 1: the graph item is served as a pointer.
        keyword.items = [_sized("K1", 0.99, 10)]
        graph.items = [_sized("G", 0.50, 30, self.STAMP)]
        packs = [
            builder.build(
                "g",
                clearance="restricted",
                session_id="gs",
                budget=PackBudget(max_items=10, max_tokens=4000),
            )
        ]
        # Round 2: G would be a pointer again and is withheld after the walk
        # charged it; the small keyword items behind it are cut on tokens.
        keyword.items = [_sized("K2", 0.99, 10)] + [
            _sized(f"T{n}", 0.30 - n / 100, 1) for n in range(12)
        ]
        graph.items = (
            []
            if drop_stamped
            else [_sized("G2", 0.60, 3, self.STAMP), _sized("G", 0.50, 30, self.STAMP)]
        )
        packs.append(
            builder.build(
                "g",
                clearance="restricted",
                session_id="gs",
                budget=PackBudget(max_items=40, max_tokens=340),
            )
        )
        for pack in packs:
            record_feedback(
                PackFeedback.from_agent_signal(
                    run_id="r",
                    pack_id=pack.pack_id,
                    helpful_item_ids=[pack.items[0].item_id],
                ),
                log_dir=tmp_path / f"fb-{tag}",
                event_log=log,
                pack_id=pack.pack_id,
            )
        return log, [item.item_id for item in packs[-1].items]

    def test_replay_predicts_the_real_rebuild(self, tmp_path: Path) -> None:
        log, served = self._second_pack(tmp_path, "orig", drop_stamped=False)
        rebuilt_log, rebuilt = self._second_pack(tmp_path, "cf", drop_stamped=True)
        try:
            payload = log.get_events(
                event_type=EventType.PACK_ASSEMBLED, limit=10, order="asc"
            )[-1].payload
            assert any(step.get("withheld") for step in payload["budget_trace"])
            real = [item_id for item_id in rebuilt if item_id not in served]
            assert real, "the construction must free budget for a replacement"

            report = pack_replay.replay_graph_selection(log, graph_selection=self.STAMP)

            assert report.unmodelled_packs == 0
            assert report.replacement_servings == len(real)
        finally:
            log.close()
            rebuilt_log.close()


class TestReasonIsKnown:
    def test_reason_is_in_the_cutoff_replay_pool(self) -> None:
        assert SESSION_DEDUP_POINTER_REPEAT_REASON in POOL_REJECTION_REASONS

    def test_reason_is_a_known_rejection_reason(self) -> None:
        assert SESSION_DEDUP_POINTER_REPEAT_REASON in KNOWN_REJECTION_REASONS

    def test_wire_spells_the_reason_the_core_records(self) -> None:
        assert wire_withholding.POINTER_REPEAT_REASON == (
            SESSION_DEDUP_POINTER_REPEAT_REASON
        )


class TestWithheldNoteHint:
    def test_the_note_says_how_to_reach_a_withheld_pointer(
        self, log: SQLiteEventLog, tmp_path: Path
    ) -> None:
        pack, _ = _token_bound_withholding_pack(log, tmp_path)
        summary = wire_withholding.withholding_from_payload(
            pack.metadata["withholding"]
        )
        note = wire_withholding.format_withholding_note(summary)
        assert note.splitlines()[-1] == wire_withholding.POINTER_REPEAT_HINT
        assert "`get_items`" in wire_withholding.POINTER_REPEAT_HINT
        assert "`refresh=True`" in wire_withholding.POINTER_REPEAT_HINT

    def test_no_hint_without_the_reason(self) -> None:
        summary = wire_withholding.WithholdingSummary(
            groups=(wire_withholding.WithheldGroup(reason="noise", count=2),),
        )
        note = wire_withholding.format_withholding_note(summary)
        assert wire_withholding.POINTER_REPEAT_HINT not in note


def _random_session_log(
    log: SQLiteEventLog, tmp_path: Path, seed: int, body_items: int
) -> int:
    """Random sessions over a small id pool; returns the withholding packs."""
    rng = random.Random(seed)  # noqa: S311 - a fixed test population
    strategy = _Switchable()
    builder = PackBuilder(
        strategies=[strategy],  # type: ignore[list-item]
        event_log=log,
        disclosure=DisclosureConfig(body_items=body_items),
    )
    pool = [f"i{n}" for n in range(14)]
    withholding = 0
    for session in range(10):
        versions = dict.fromkeys(pool, 0)
        for _ in range(rng.randint(3, 6)):
            if rng.random() < 0.3:
                versions[rng.choice(pool)] += 1
            ids = rng.sample(pool, rng.randint(4, 12))
            strategy.items = [
                _doc(item_id, rng.random(), versions[item_id]) for item_id in ids
            ]
            pack = builder.build(
                "walk",
                clearance="restricted",
                session_id=f"s{seed}-{session}",
                budget=PackBudget(
                    max_items=rng.randint(3, 12), max_tokens=rng.randint(120, 700)
                ),
            )
            withholding += any(
                r.reason == SESSION_DEDUP_POINTER_REPEAT_REASON
                for r in pack.retrieval_report.rejected_items
            )
            if pack.items:
                record_feedback(
                    PackFeedback.from_agent_signal(
                        run_id="r",
                        pack_id=pack.pack_id,
                        helpful_item_ids=[pack.items[0].item_id],
                    ),
                    log_dir=tmp_path / "fb",
                    event_log=log,
                    pack_id=pack.pack_id,
                )
    return withholding


class TestRandomSessions:
    @pytest.mark.parametrize(
        ("seed", "body_items"), [(1, 1), (2, 2), (3, 3), (4, 2), (5, 1), (9, 4)]
    )
    def test_every_pack_rewalks_and_identity_replay_is_exact(
        self, tmp_path: Path, seed: int, body_items: int
    ) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        try:
            withholding = _random_session_log(log, tmp_path, seed, body_items)
            events = log.get_events(event_type=EventType.PACK_ASSEMBLED, limit=500)
            problems = []
            for event in events:
                payload = event.payload
                if not payload.get("injected_item_ids"):
                    continue
                _served_invariants(payload)
                problem = _walk_problem(payload)
                if problem is not None:
                    problems.append((payload["pack_id"], problem))
            assert problems == []
            # The property has to exercise the case it guards.
            assert withholding > 0
            report = pack_replay.replay_pack_value(
                log, policy=pack_replay.ReplayPolicy(body_items=body_items)
            )
            assert report.attributed_packs > 0
            assert report.token_delta == 0.0
        finally:
            log.close()
