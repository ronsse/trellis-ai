"""An explicit ``success`` beside a contradicting ``rating`` (#1436).

``PackFeedback.from_agent_signal`` keeps a sent ``success`` as sent, so the
agent family can store ``rating=0.2, success=True``. The governed family
always derives ``success`` from the rating, so the same rating records a
failure there. These tests pin that documented rule and, on one seeded
event log, which readers act on which key:

* every reader that actuates (noise demotion via ``analyze_effectiveness``,
  promotion via the learning join, advisories) and every pack-level
  outcome report reads ``success``, so they all agree with each other on a
  contradictory row;
* the mean-rating report (``intent_families``) and the unanswered-intents
  contradiction counter read ``rating``.

So a contradictory row cannot be demoted by one actuator and promoted by
another: they all see the success.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trellis.analyze.unanswered_intents import _contradicts, row_verdict
from trellis.feedback.models import SUCCESS_RATING_THRESHOLD, PackFeedback
from trellis.feedback.pack_rows import feedback_row
from trellis.feedback.recording import record_feedback
from trellis.learning.intent_families import _pack_ratings
from trellis.learning.pack_observations import (
    build_learning_observations_from_event_log,
)
from trellis.mutate.commands import Command, Operation
from trellis.mutate.handlers import FeedbackRecordHandler
from trellis.retrieve.advisory_generator import AdvisoryGenerator
from trellis.retrieve.effectiveness import analyze_effectiveness
from trellis.retrieve.metrics_timeseries import _feedback_success
from trellis.stores.base.event_log import Event, EventLog, EventType
from trellis.stores.registry import StoreRegistry

_RATING = 0.2
_PACKS = ("pack-c1", "pack-c2")
_ITEM = "doc-synthetic-a"


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


def _serve(event_log: EventLog, pack_id: str) -> None:
    event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "injected_item_ids": [_ITEM],
            "injected_items": [{"item_id": _ITEM, "rank": 1}],
        },
    )


def _feedback_events(event_log: EventLog) -> list[Event]:
    return event_log.get_events(event_type=EventType.FEEDBACK_RECORDED, limit=50)


def _seed_agent_family(event_log: EventLog, log_dir: Path) -> None:
    """Two packs serving one item, each graded 0.2 with ``success=True``."""
    for pack_id in _PACKS:
        _serve(event_log, pack_id)
        feedback = PackFeedback.from_agent_signal(
            run_id=pack_id,
            success=True,
            rating=_RATING,
            unhelpful_item_ids=[_ITEM],
            pack_id=pack_id,
        )
        record_feedback(feedback, log_dir=log_dir, event_log=event_log, pack_id=pack_id)


class TestTheTwoFamiliesOnOneRating:
    def test_agent_family_keeps_a_sent_success_beside_a_low_rating(self) -> None:
        feedback = PackFeedback.from_agent_signal(
            run_id="r", success=True, rating=_RATING
        )
        payload = feedback.to_event_payload()
        assert payload["success"] is True
        assert payload["outcome"] == "success"
        assert payload["rating"] == _RATING
        assert "rating_derived" not in payload

    def test_agent_family_keeps_a_sent_failure_beside_a_high_rating(self) -> None:
        payload = PackFeedback.from_agent_signal(
            run_id="r", success=False, rating=0.9
        ).to_event_payload()
        assert (payload["success"], payload["rating"]) == (False, 0.9)

    def test_agent_family_derives_success_when_none_is_sent(self) -> None:
        assert _RATING < SUCCESS_RATING_THRESHOLD
        low = PackFeedback.from_agent_signal(run_id="r", rating=_RATING)
        edge = PackFeedback.from_agent_signal(
            run_id="r", rating=SUCCESS_RATING_THRESHOLD
        )
        assert (low.succeeded, edge.succeeded) == (False, True)

    def test_governed_family_always_derives_success(
        self, registry: StoreRegistry
    ) -> None:
        handler = FeedbackRecordHandler(registry)
        for rating in (_RATING, SUCCESS_RATING_THRESHOLD):
            handler.handle(
                Command(
                    operation=Operation.FEEDBACK_RECORD,
                    args={"target_id": "t1", "rating": rating, "success": True},
                    target_id="t1",
                )
            )
        events = _feedback_events(registry.operational.event_log)
        by_rating = {e.payload["rating"]: e.payload["success"] for e in events}
        assert by_rating == {_RATING: False, SUCCESS_RATING_THRESHOLD: True}


class TestReadersOfAContradictoryRow:
    """One seeded log; which key each reader acts on."""

    @pytest.fixture
    def event_log(self, registry: StoreRegistry, tmp_path: Path) -> EventLog:
        log = registry.operational.event_log
        _seed_agent_family(log, tmp_path / "feedback")
        return log

    def test_the_stored_rows_contradict(self, event_log: EventLog) -> None:
        rows = [feedback_row(e) for e in _feedback_events(event_log)]
        assert len(rows) == len(_PACKS)
        assert {(r.success, r.rating) for r in rows} == {(True, _RATING)}
        assert sum(_contradicts(r) for r in rows) == len(_PACKS)

    def test_demotion_reader_reads_success(self, event_log: EventLog) -> None:
        report = analyze_effectiveness(event_log, days=30, min_appearances=2)
        assert report.total_feedback == len(_PACKS)
        assert report.success_rate == 1.0
        (score,) = report.item_scores
        assert (score["successes"], score["failures"]) == (len(_PACKS), 0)
        assert score["unhelpful_count"] == len(_PACKS)

    def test_promotion_join_reads_success(self, event_log: EventLog) -> None:
        observations = build_learning_observations_from_event_log(event_log, days=30)
        assert len(observations) == len(_PACKS)
        assert {o["outcome"] for o in observations} == {"success"}

    def test_advisory_join_reads_success(self, event_log: EventLog) -> None:
        packs = event_log.get_events(event_type=EventType.PACK_ASSEMBLED, limit=50)
        rows = AdvisoryGenerator._join_packs_feedback(
            packs, _feedback_events(event_log)
        )
        assert len(rows) == len(_PACKS)
        assert {r["success"] for r in rows} == {True}

    def test_outcome_reports_read_success(self, event_log: EventLog) -> None:
        events = _feedback_events(event_log)
        assert {_feedback_success(dict(e.payload)) for e in events} == {True}
        assert {row_verdict(feedback_row(e)) for e in events} == {True}

    def test_mean_rating_report_reads_rating(self, event_log: EventLog) -> None:
        ratings = _pack_ratings(_feedback_events(event_log), set(_PACKS))
        assert ratings == dict.fromkeys(_PACKS, _RATING)
