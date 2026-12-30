"""Capture-coverage tests.

The load-bearing ones are the *variance* tests. This repo's recurring defect
is a measurement wired to a constant — a reference rate that could only read
1.00, a noise filter that excluded nothing, ``confidence`` that was a literal
in a prompt exemplar — so the suite's first job is to prove that every number
and every state this module reports can actually take more than one value.
``TestTheMetricIsNotAConstant`` is that proof and should be the last thing
anyone deletes.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from trellis.ops.capture_coverage import (
    MIN_ELIGIBLE_SESSIONS,
    SUPPRESSED_DEGRADED,
    SUPPRESSED_STALE,
    SUPPRESSED_THIN_SAMPLE,
    SUPPRESSED_UNOBSERVED,
    CaptureCoverageReport,
    summarize_capture_coverage,
)
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.sqlite.event_log import SQLiteEventLog
from trellis_workers.session_capture.distill import JUDGE_FAILURE_REASONS


def _sweep_payload(**overrides: Any) -> dict[str, Any]:
    """A sweep funnel payload with every field the emitter writes."""
    payload: dict[str, Any] = {
        "transcripts_root": "/home/u/.claude/projects",
        "dry_run": False,
        "reconcile_enabled": False,
        "source_system": "claude-code",
        "sessions_seen": 100,
        "sessions_skipped_watermark": 80,
        "sessions_parsed": 20,
        "sessions_triggered": 20,
        "sessions_sampled_out": 0,
        "sessions_skipped_ephemeral": 0,
        "sessions_skipped_empty": 0,
        "sessions_judge_unavailable": 0,
        "sessions_judge_malformed": 0,
        "sessions_skipped_egress_withheld": 0,
        "sessions_skipped_egress_unreadable": 0,
        "sessions_with_memory": 10,
        "malformed_lines": 0,
        "candidates_distilled": 30,
        "candidates_rejected_worthiness": 2,
        "candidates_rejected_injection": 0,
        "candidates_blocked_scan": 1,
        "candidates_reconciled_noop": 0,
        "memories_written": 25,
        "memories_label_inherited": 0,
        "memories_label_inherited_by_level": {},
        "memories_skipped_unchanged": 0,
        "scan_hits_by_class": {},
        "warning_kinds": {},
    }
    payload.update(overrides)
    return payload


def _emit_sweep(event_log: SQLiteEventLog, **overrides: Any) -> None:
    event_log.emit(
        EventType.CAPTURE_SWEEP_COMPLETED,
        "worker:session-capture",
        entity_id="capture:claude-code",
        entity_type="capture_sweep",
        payload=_sweep_payload(**overrides),
    )


def _emit_memory_stored(
    event_log: SQLiteEventLog,
    session_id: str,
    *,
    source: str = "worker:session-capture",
) -> None:
    event_log.emit(
        EventType.MEMORY_STORED,
        source,
        entity_id=f"capture:claude-code:{session_id}",
        entity_type="document",
        payload={"doc_id": "d", "metadata": {"session_id": session_id}},
    )


class TestStatesAreDistinguished:
    """not-implemented / not-deployed / deployed-but-disabled are not one number.

    The acceptance criterion this module exists for: a coverage metric that
    reads 0.0 in all three cases sends the operator to debug a pipeline that
    was never deployed.
    """

    def test_no_sweep_ever_is_unobserved_not_zero(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "unobserved"
        assert report.capture_rate is None  # NOT 0.0
        assert report.suppressed_reason == SUPPRESSED_UNOBSERVED
        assert any("absence of measurement" in note for note in report.notes)

    def test_sweeps_outside_the_window_are_stale_not_zero(self, tmp_path: Path) -> None:
        """The pipeline ran and stopped — a different fix from 'it never ran'."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        old = datetime.now(tz=UTC) - timedelta(days=40)
        event_log.append(
            Event(
                event_type=EventType.CAPTURE_SWEEP_COMPLETED,
                source="worker:session-capture",
                occurred_at=old,
                recorded_at=old,
                payload=_sweep_payload(),
            )
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "stale"
        assert report.capture_rate is None
        assert report.suppressed_reason == SUPPRESSED_STALE
        assert report.last_sweep_at is not None

    def test_sweeps_running_but_adjudicating_nothing_is_degraded(
        self, tmp_path: Path
    ) -> None:
        """The #255 shape: exits zero, captures nothing, reports success."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=12,
            sessions_triggered=0,
            sessions_judge_unavailable=12,
            sessions_with_memory=0,
            memories_written=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "degraded"
        assert report.capture_rate is None
        assert report.suppressed_reason == SUPPRESSED_DEGRADED
        # A judge outage now names itself; this payload predates the
        # per-reason counts, so the cause is said to be unrecorded.
        assert report.degraded_reason.startswith("judge outage:")
        assert "cause not recorded" in report.degraded_reason
        assert report.judge_outage is True

    def test_healthy_sweeps_are_measured_with_a_rate(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(event_log, sessions_triggered=20, sessions_with_memory=10)
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "measured"
        assert report.capture_rate == pytest.approx(0.5)
        assert report.eligible_sessions == 20


class TestDegradedReasonNamesTheStage:
    """'Adjudicated nothing' has several causes that call for opposite fixes."""

    def test_empty_parses_are_flagged_as_a_reader_regression(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=30,
            sessions_skipped_empty=30,
            sessions_triggered=0,
            sessions_with_memory=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert "#332" in report.degraded_reason
        assert "not a sampling decision" in report.degraded_reason

    def test_sampled_out_is_named_as_a_knob_not_a_defect(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=30,
            sessions_sampled_out=30,
            sessions_triggered=0,
            sessions_with_memory=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert "SAMPLE_DENOMINATOR" in report.degraded_reason

    def test_all_watermark_skipped_names_the_skip_counts(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_seen=100,
            sessions_skipped_watermark=90,
            sessions_skipped_ephemeral=10,
            sessions_parsed=0,
            sessions_triggered=0,
            sessions_with_memory=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert "watermark-skipped" in report.degraded_reason
        assert "ephemeral" in report.degraded_reason


class TestDenominator:
    def test_denominator_is_triggered_not_seen(self, tmp_path: Path) -> None:
        """``sessions_seen`` is dominated by watermark skips of old work.

        100 seen / 10 with a memory would read 10%; the sessions that got a
        chance were the 20 triggered ones, so the rate is 50%.
        """
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_seen=100,
            sessions_skipped_watermark=80,
            sessions_parsed=20,
            sessions_triggered=20,
            sessions_with_memory=10,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.eligible_sessions == 20
        assert report.capture_rate == pytest.approx(0.5)

    def test_sampling_a_knob_does_not_move_the_rate(self, tmp_path: Path) -> None:
        """Sampled-out sessions are outside the denominator on purpose.

        Were they inside it, coverage would be capped at
        ``1/sample_denominator`` and would move whenever the operator turned
        a cost knob — a metric measuring a config value, not health.
        """
        log_a = SQLiteEventLog(tmp_path / "a.db")
        _emit_sweep(
            log_a,
            sessions_parsed=20,
            sessions_sampled_out=0,
            sessions_triggered=20,
            sessions_with_memory=10,
        )
        log_b = SQLiteEventLog(tmp_path / "b.db")
        _emit_sweep(
            log_b,
            sessions_parsed=100,
            sessions_sampled_out=80,
            sessions_triggered=20,
            sessions_with_memory=10,
        )
        assert (
            summarize_capture_coverage(log_a, days=7).capture_rate
            == summarize_capture_coverage(log_b, days=7).capture_rate
        )

    def test_thin_sample_suppresses_the_rate(self, tmp_path: Path) -> None:
        """One session producing nothing is not a 0%-coverage system."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=1,
            sessions_triggered=1,
            sessions_with_memory=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "measured"
        assert report.capture_rate is None
        assert report.suppressed_reason == SUPPRESSED_THIN_SAMPLE
        assert report.eligible_sessions == 1  # the count is still reported

    def test_rate_appears_at_the_minimum(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=MIN_ELIGIBLE_SESSIONS,
            sessions_triggered=MIN_ELIGIBLE_SESSIONS,
            sessions_with_memory=MIN_ELIGIBLE_SESSIONS,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.capture_rate == pytest.approx(1.0)
        assert report.suppressed_reason == ""


class TestDryRunsExcluded:
    def test_dry_run_sweeps_do_not_drag_coverage_down(self, tmp_path: Path) -> None:
        """A dry run writes nothing, so its numerator is structurally zero."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(event_log, sessions_triggered=20, sessions_with_memory=10)
        for _ in range(3):
            _emit_sweep(
                event_log,
                dry_run=True,
                sessions_triggered=20,
                sessions_with_memory=0,
            )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.dry_run_sweeps_excluded == 3
        assert report.funnel.sweeps == 1
        assert report.capture_rate == pytest.approx(0.5)


class TestFunnelAggregation:
    def test_sums_across_sweeps(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        for _ in range(3):
            _emit_sweep(event_log, sessions_triggered=7, sessions_with_memory=3)
        report = summarize_capture_coverage(event_log, days=7)
        assert report.funnel.sweeps == 3
        assert report.eligible_sessions == 21
        assert report.sessions_with_memory == 9
        assert report.capture_rate == pytest.approx(9 / 21, rel=1e-3)

    def test_refused_supersessions_are_summed(self, tmp_path: Path) -> None:
        """#1457: the refusals a sweep records reach ``analyze health``."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(event_log, supersessions_refused=2)
        _emit_sweep(event_log, supersessions_refused=1)
        _emit_sweep(event_log)  # an older build: no counter
        _emit_sweep(event_log, supersessions_refused=5, dry_run=True)
        report = summarize_capture_coverage(event_log, days=7)
        assert report.funnel.supersessions_refused == 3
        assert report.model_dump(mode="json")["funnel"]["supersessions_refused"] == 3

    def test_missing_payload_fields_do_not_crash(self, tmp_path: Path) -> None:
        """A sweep emitted by an older build carries fewer keys."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        event_log.emit(
            EventType.CAPTURE_SWEEP_COMPLETED,
            "worker:session-capture",
            payload={"sessions_triggered": 8, "sessions_with_memory": 4},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.capture_rate == pytest.approx(0.5)
        assert report.funnel.sessions_seen == 0

    def test_booleans_are_not_summed_as_integers(self, tmp_path: Path) -> None:
        """``bool`` is an ``int`` subclass — a real footgun for this loop."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(event_log, sessions_triggered=8, sessions_with_memory=4)
        report = summarize_capture_coverage(event_log, days=7)
        # ``reconcile_enabled`` / ``dry_run`` are bools in the payload and
        # share no name with a funnel field, but the guard is what stops a
        # future bool-named-like-a-counter from silently incrementing one.
        assert report.funnel.sessions_with_memory == 4


class TestMalformedDistillObservability:
    def test_note_only_appears_when_malformed_responses_occur(
        self, tmp_path: Path
    ) -> None:
        malformed_log = SQLiteEventLog(tmp_path / "malformed.db")
        _emit_sweep(malformed_log, sessions_judge_malformed=2)
        malformed = summarize_capture_coverage(malformed_log, days=7)

        clean_log = SQLiteEventLog(tmp_path / "clean.db")
        _emit_sweep(clean_log, sessions_judge_malformed=0)
        clean = summarize_capture_coverage(clean_log, days=7)

        assert malformed.funnel.sessions_judge_malformed == 2
        assert any("2 malformed distillation" in note for note in malformed.notes)
        assert not any("malformed distillation" in note for note in clean.notes)

    @staticmethod
    def _malformed_note(report: Any) -> str:
        notes = [n for n in report.notes if "malformed distillation" in n]
        assert len(notes) == 1
        return notes[0]

    _FULL = (
        "on a full judgement (no recorded progress) were judged empty and "
        "watermarked, unless the sweep errored the session"
    )
    _REJUDGE = (
        "on a re-judgement (recorded progress) were not watermarked, so the "
        "next sweep asks again"
    )
    _UNSPLIT = "came from sweeps that predate the full/re-judgement split"
    _GAVE_UP = (
        "of the re-judged (or pre-split) replies hit the retry limit; their "
        "cursor was recorded and they are not asked again until their file "
        "changes"
    )

    def test_full_judgements_only_are_watermarked(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log, sessions_judge_malformed=2, sessions_judge_malformed_on_rejudge=0
        )
        report = summarize_capture_coverage(log, days=7)
        assert self._malformed_note(report) == (
            f"2 malformed distillation response(s): 2 {self._FULL}; "
            "inspect distill_response_malformed warnings"
        )
        assert report.funnel.sessions_judge_malformed_on_rejudge == 0
        assert report.funnel.sessions_judge_malformed_unsplit == 0

    def test_rejudgements_only_are_retried_not_watermarked(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log, sessions_judge_malformed=3, sessions_judge_malformed_on_rejudge=3
        )
        report = summarize_capture_coverage(log, days=7)
        assert self._malformed_note(report) == (
            f"3 malformed distillation response(s): 3 {self._REJUDGE}; "
            "inspect distill_response_malformed warnings"
        )
        assert report.funnel.sessions_judge_malformed_on_rejudge == 3

    def test_mixed_sweeps_split_the_count_in_order(self, tmp_path: Path) -> None:
        """Full, then re-judge, then unsplit, then the retry-limit subset."""
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log,
            sessions_judge_malformed=3,
            sessions_judge_malformed_on_rejudge=1,
            sessions_judge_malformed_gave_up=1,
        )
        _emit_sweep(
            log, sessions_judge_malformed=2, sessions_judge_malformed_on_rejudge=2
        )
        _emit_sweep(log, sessions_judge_malformed=4)
        report = summarize_capture_coverage(log, days=7)
        assert self._malformed_note(report) == (
            f"9 malformed distillation response(s): 2 {self._FULL}; "
            f"3 {self._REJUDGE}; 4 {self._UNSPLIT}; 1 {self._GAVE_UP}; "
            "inspect distill_response_malformed warnings"
        )

    @pytest.mark.parametrize("legacy", ["absent", "none", "bool"])
    def test_a_legacy_sweep_says_nothing_about_the_watermark(
        self, tmp_path: Path, legacy: str
    ) -> None:
        """A sweep without an integer rejudge count did not record the path."""
        log = SQLiteEventLog(tmp_path / "events.db")
        overrides: dict[str, Any] = {"sessions_judge_malformed": 2}
        if legacy == "none":
            overrides["sessions_judge_malformed_on_rejudge"] = None
        elif legacy == "bool":
            overrides["sessions_judge_malformed_on_rejudge"] = True
        _emit_sweep(log, **overrides)
        report = summarize_capture_coverage(log, days=7)
        assert self._malformed_note(report) == (
            f"2 malformed distillation response(s): 2 {self._UNSPLIT}; "
            "inspect distill_response_malformed warnings"
        )
        assert report.funnel.sessions_judge_malformed_unsplit == 2
        assert report.funnel.sessions_judge_malformed_on_rejudge == 0

    def test_a_legacy_sweep_beside_a_split_one_keeps_the_order(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(log, sessions_judge_malformed=4)
        _emit_sweep(
            log, sessions_judge_malformed=1, sessions_judge_malformed_on_rejudge=0
        )
        note = self._malformed_note(summarize_capture_coverage(log, days=7))
        assert note == (
            f"5 malformed distillation response(s): 1 {self._FULL}; "
            f"4 {self._UNSPLIT}; inspect distill_response_malformed warnings"
        )

    def test_gave_up_is_summed_and_named(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log,
            sessions_judge_malformed=3,
            sessions_judge_malformed_on_rejudge=3,
            sessions_judge_malformed_gave_up=2,
        )
        # A sweep from before the rejudge count can still carry gave-up.
        _emit_sweep(log, sessions_judge_malformed=1, sessions_judge_malformed_gave_up=1)
        report = summarize_capture_coverage(log, days=7)
        assert report.funnel.sessions_judge_malformed_gave_up == 3
        assert f"; 3 {self._GAVE_UP}; inspect" in self._malformed_note(report)

    def test_a_summary_without_gave_up_names_no_retry_limit(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log, sessions_judge_malformed=2, sessions_judge_malformed_on_rejudge=2
        )
        report = summarize_capture_coverage(log, days=7)
        assert report.funnel.sessions_judge_malformed_gave_up == 0
        assert "retry limit" not in self._malformed_note(report)

    def test_gave_up_is_bounded_by_the_rejudge_count(self, tmp_path: Path) -> None:
        """Only a re-judgement can hit the retry limit, so its count bounds it."""
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log,
            sessions_judge_malformed=3,
            sessions_judge_malformed_on_rejudge=1,
            sessions_judge_malformed_gave_up=2,
        )
        report = summarize_capture_coverage(log, days=7)
        assert report.funnel.sessions_judge_malformed_on_rejudge == 1
        assert report.funnel.sessions_judge_malformed_gave_up == 1
        assert self._malformed_note(report) == (
            f"3 malformed distillation response(s): 2 {self._FULL}; "
            f"1 {self._REJUDGE}; 1 {self._GAVE_UP}; "
            "inspect distill_response_malformed warnings"
        )

    def test_negative_counts_add_nothing(self, tmp_path: Path) -> None:
        """A negative split or gave-up count cannot subtract from the parts."""
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log,
            sessions_judge_malformed=2,
            sessions_judge_malformed_on_rejudge=-3,
            sessions_judge_malformed_gave_up=-1,
        )
        _emit_sweep(
            log,
            sessions_judge_malformed=2,
            sessions_judge_malformed_on_rejudge=2,
            sessions_judge_malformed_gave_up=1,
        )
        report = summarize_capture_coverage(log, days=7)
        assert report.funnel.sessions_judge_malformed_on_rejudge == 2
        assert report.funnel.sessions_judge_malformed_gave_up == 1
        assert self._malformed_note(report) == (
            f"4 malformed distillation response(s): 2 {self._FULL}; "
            f"2 {self._REJUDGE}; 1 {self._GAVE_UP}; "
            "inspect distill_response_malformed warnings"
        )

    def test_a_corrupt_split_is_clamped_to_the_sweep_total(
        self, tmp_path: Path
    ) -> None:
        """No part may exceed what its sweep counted as malformed."""
        log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            log,
            sessions_judge_malformed=2,
            sessions_judge_malformed_on_rejudge=5,
            sessions_judge_malformed_gave_up=9,
        )
        _emit_sweep(
            log, sessions_judge_malformed=1, sessions_judge_malformed_on_rejudge=0
        )
        report = summarize_capture_coverage(log, days=7)
        assert report.funnel.sessions_judge_malformed_on_rejudge == 2
        assert report.funnel.sessions_judge_malformed_gave_up == 2
        assert self._malformed_note(report) == (
            f"3 malformed distillation response(s): 1 {self._FULL}; "
            f"2 {self._REJUDGE}; 2 {self._GAVE_UP}; "
            "inspect distill_response_malformed warnings"
        )


class TestErroredSessionObservability:
    def test_errored_sessions_are_summed_and_named_in_a_note(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "errored.db")
        _emit_sweep(log, sessions_errored=2)
        _emit_sweep(log, sessions_errored=3)
        # A sweep that predates the counter carries no such key at all.
        _emit_sweep(log)

        report = summarize_capture_coverage(log, days=7)

        assert report.funnel.sessions_errored == 5
        assert any("5 session(s) raised mid-sweep" in note for note in report.notes)

    def test_no_note_when_nothing_errored(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "clean.db")
        _emit_sweep(log, sessions_errored=0)
        _emit_sweep(log)

        report = summarize_capture_coverage(log, days=7)

        assert report.funnel.sessions_errored == 0
        assert not any("raised mid-sweep" in note for note in report.notes)


class TestStoredMemoryCrossCheck:
    def test_counts_distinct_capture_sessions(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_memory_stored(event_log, "s1")
        _emit_memory_stored(event_log, "s1")  # same session, two memories
        _emit_memory_stored(event_log, "s2")
        report = summarize_capture_coverage(event_log, days=7)
        assert report.sessions_with_stored_memory == 2

    def test_ignores_other_sources(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_memory_stored(event_log, "s1", source="cli:ingest-corpus")
        report = summarize_capture_coverage(event_log, days=7)
        assert report.sessions_with_stored_memory == 0

    def test_unobserved_still_reports_that_capture_is_writing(
        self, tmp_path: Path
    ) -> None:
        """A build too old to emit the funnel still writes memories.

        The honest reading is "capture runs, its funnel is unreported" — not
        "capture is broken", and not a coverage of zero.
        """
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_memory_stored(event_log, "s1")
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "unobserved"
        assert report.sessions_with_stored_memory == 1
        assert any("only its funnel is unreported" in n for n in report.notes)


class TestFailsSoft:
    def test_empty_log_never_raises(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        assert summarize_capture_coverage(event_log, days=7).state == "unobserved"

    def test_non_dict_metadata_is_skipped(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        event_log.emit(
            EventType.MEMORY_STORED,
            "worker:session-capture",
            payload={"metadata": "not-a-dict"},
        )
        assert (
            summarize_capture_coverage(event_log, days=7).sessions_with_stored_memory
            == 0
        )

    def test_mock_event_log_with_no_events(self) -> None:
        event_log = MagicMock()
        event_log.get_events.return_value = []
        report = summarize_capture_coverage(event_log, days=7)
        assert isinstance(report, CaptureCoverageReport)
        assert report.capture_rate is None


class TestTheMetricIsNotAConstant:
    """Proof the metric can move. Delete these last.

    A measurement that cannot be shown to take more than one value is
    indistinguishable from a literal, and this repo has shipped four of those
    (a reference rate pinned at 1.00, a noise filter that excluded nothing, a
    hard-coded feedback rating, ``confidence`` baked into a prompt exemplar).
    Each assertion below fails if its dimension collapses to a constant.
    """

    def test_capture_rate_takes_many_distinct_values(self, tmp_path: Path) -> None:
        observed = set()
        for i, (triggered, with_memory) in enumerate(
            [(10, 0), (10, 3), (10, 5), (10, 7), (10, 10), (8, 1)]
        ):
            event_log = SQLiteEventLog(tmp_path / f"rate{i}.db")
            _emit_sweep(
                event_log,
                sessions_triggered=triggered,
                sessions_with_memory=with_memory,
            )
            observed.add(summarize_capture_coverage(event_log, days=7).capture_rate)
        assert len(observed) == 6, f"rate collapsed to {observed}"
        assert 0.0 in observed
        assert 1.0 in observed

    def test_every_state_is_reachable(self, tmp_path: Path) -> None:
        """All four states, or the three-way distinction is decorative."""
        states = set()

        empty = SQLiteEventLog(tmp_path / "s_none.db")
        states.add(summarize_capture_coverage(empty, days=7).state)

        stale = SQLiteEventLog(tmp_path / "s_stale.db")
        old = datetime.now(tz=UTC) - timedelta(days=40)
        stale.append(
            Event(
                event_type=EventType.CAPTURE_SWEEP_COMPLETED,
                source="worker:session-capture",
                occurred_at=old,
                recorded_at=old,
                payload=_sweep_payload(),
            )
        )
        states.add(summarize_capture_coverage(stale, days=7).state)

        degraded = SQLiteEventLog(tmp_path / "s_degraded.db")
        _emit_sweep(degraded, sessions_triggered=0, sessions_with_memory=0)
        states.add(summarize_capture_coverage(degraded, days=7).state)

        measured = SQLiteEventLog(tmp_path / "s_measured.db")
        _emit_sweep(measured, sessions_triggered=10, sessions_with_memory=5)
        states.add(summarize_capture_coverage(measured, days=7).state)

        assert states == {"unobserved", "stale", "degraded", "measured"}

    def test_suppressed_reason_takes_every_slug(self, tmp_path: Path) -> None:
        reasons = set()

        empty = SQLiteEventLog(tmp_path / "r_none.db")
        reasons.add(summarize_capture_coverage(empty, days=7).suppressed_reason)

        stale = SQLiteEventLog(tmp_path / "r_stale.db")
        old = datetime.now(tz=UTC) - timedelta(days=40)
        stale.append(
            Event(
                event_type=EventType.CAPTURE_SWEEP_COMPLETED,
                source="worker:session-capture",
                occurred_at=old,
                recorded_at=old,
                payload=_sweep_payload(),
            )
        )
        reasons.add(summarize_capture_coverage(stale, days=7).suppressed_reason)

        degraded = SQLiteEventLog(tmp_path / "r_degraded.db")
        _emit_sweep(degraded, sessions_triggered=0, sessions_with_memory=0)
        reasons.add(summarize_capture_coverage(degraded, days=7).suppressed_reason)

        thin = SQLiteEventLog(tmp_path / "r_thin.db")
        _emit_sweep(thin, sessions_triggered=2, sessions_with_memory=1)
        reasons.add(summarize_capture_coverage(thin, days=7).suppressed_reason)

        healthy = SQLiteEventLog(tmp_path / "r_ok.db")
        _emit_sweep(healthy, sessions_triggered=10, sessions_with_memory=5)
        reasons.add(summarize_capture_coverage(healthy, days=7).suppressed_reason)

        assert reasons == {
            SUPPRESSED_UNOBSERVED,
            SUPPRESSED_STALE,
            SUPPRESSED_DEGRADED,
            SUPPRESSED_THIN_SAMPLE,
            "",
        }

    def test_the_332_regression_is_visible_in_the_funnel(self, tmp_path: Path) -> None:
        """The regression this metric exists to catch, before and after.

        #332: ``resolve_thread`` dropped every turn of a pure-sidechain
        transcript, so 61% of the corpus parsed to zero turns. Those sessions
        failed ``should_distill`` and were counted as ``sessions_sampled_out``
        — a reader regression wearing a sampling decision's clothes. Split
        out, the same corpus reads unmistakably.
        """
        healthy = SQLiteEventLog(tmp_path / "before.db")
        _emit_sweep(
            healthy,
            sessions_parsed=100,
            sessions_skipped_empty=0,
            sessions_sampled_out=20,
            sessions_triggered=80,
            sessions_with_memory=40,
        )
        broken = SQLiteEventLog(tmp_path / "after.db")
        _emit_sweep(
            broken,
            sessions_parsed=100,
            sessions_skipped_empty=61,
            sessions_sampled_out=8,
            sessions_triggered=31,
            sessions_with_memory=15,
        )

        before = summarize_capture_coverage(healthy, days=7)
        after = summarize_capture_coverage(broken, days=7)

        # The rate barely moves — 0.50 vs 0.48 — which is exactly why a rate
        # alone could not have caught this. The funnel is what shows it.
        assert before.capture_rate == pytest.approx(0.5)
        assert after.capture_rate == pytest.approx(15 / 31, rel=1e-3)
        assert before.funnel.sessions_skipped_empty == 0
        assert after.funnel.sessions_skipped_empty == 61
        assert any("#332" in note for note in after.notes)
        assert not any("#332" in note for note in before.notes)


class TestEgressWithholdingIsVisible:
    """Sessions kept off the route are neither sampled out nor a judge outage."""

    def test_withheld_sessions_are_not_misread_as_sampling(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=4,
            sessions_sampled_out=1,
            sessions_skipped_egress_withheld=3,
            sessions_triggered=0,
            sessions_with_memory=0,
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert report.state == "degraded"
        assert "3 of 4 parsed" in report.degraded_reason
        assert "egress_withheld" in report.degraded_reason
        assert "all 1" not in report.degraded_reason
        assert report.funnel.sessions_skipped_egress_withheld == 3
        assert any("egress_withheld" in note for note in report.notes)

    def test_unreadable_sessions_are_named_as_a_fault(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=2,
            sessions_skipped_egress_unreadable=2,
            sessions_triggered=0,
            sessions_with_memory=0,
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert "a fault, not a label" in report.degraded_reason
        assert report.funnel.sessions_skipped_egress_unreadable == 2

    def test_a_run_with_nothing_withheld_reads_exactly_as_before(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_parsed=1,
            sessions_sampled_out=1,
            sessions_triggered=0,
            sessions_with_memory=0,
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert report.degraded_reason == (
            "all 1 parsed session(s) were sampled out — raise "
            "TRELLIS_CAPTURE_SAMPLE_DENOMINATOR's selectivity or accept that "
            "this window says nothing"
        )
        assert report.funnel.sessions_skipped_egress_withheld == 0
        assert not any("egress" in note for note in report.notes)

    def test_a_sweep_from_before_the_counters_reads_zero(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        payload = _sweep_payload()
        del payload["sessions_skipped_egress_withheld"]
        del payload["sessions_skipped_egress_unreadable"]
        event_log.emit(
            EventType.CAPTURE_SWEEP_COMPLETED,
            "worker:session-capture",
            entity_id="capture:claude-code",
            entity_type="capture_sweep",
            payload=payload,
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert report.funnel.sessions_skipped_egress_withheld == 0
        assert report.funnel.sessions_skipped_egress_unreadable == 0


class TestInheritedLabelsAreSummed:
    """#1237 F3: the per-sweep inherited-label counter reaches the funnel."""

    _SWEEPS: tuple[dict[str, Any], ...] = (
        {
            "memories_label_inherited": 2,
            "memories_label_inherited_by_level": {"confidential": 2},
        },
        {
            "memories_label_inherited": 3,
            "memories_label_inherited_by_level": {
                "confidential": 1,
                "restricted": 2,
            },
        },
        {
            "dry_run": True,
            "memories_label_inherited": 5,
            "memories_label_inherited_by_level": {"restricted": 5},
        },
    )

    def test_inherited_labels_are_summed_by_level_across_sweeps(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        bare_log = SQLiteEventLog(tmp_path / "bare.db")
        for sweep in self._SWEEPS:
            _emit_sweep(event_log, **sweep)
            bare = _sweep_payload(dry_run=sweep.get("dry_run", False))
            del bare["memories_label_inherited"]
            del bare["memories_label_inherited_by_level"]
            bare_log.emit(
                EventType.CAPTURE_SWEEP_COMPLETED,
                "worker:session-capture",
                entity_id="capture:claude-code",
                entity_type="capture_sweep",
                payload=bare,
            )

        report = summarize_capture_coverage(event_log, days=7)
        bare_report = summarize_capture_coverage(bare_log, days=7)

        assert report.funnel.memories_label_inherited == 5
        assert report.funnel.memories_label_inherited_by_level == {
            "confidential": 3,
            "restricted": 2,
        }
        assert report.funnel.sweeps_reporting_label_inheritance == 2
        assert report.dry_run_sweeps_excluded == 1
        # The counter is reported, never judged: nothing else moves.
        assert report.state == bare_report.state
        assert report.capture_rate == bare_report.capture_rate
        assert report.notes == bare_report.notes

    def test_a_sweep_from_before_the_label_counter_reads_zero_and_is_not_counted_as_reporting(  # noqa: E501
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        payload = _sweep_payload()
        del payload["memories_label_inherited"]
        del payload["memories_label_inherited_by_level"]
        event_log.emit(
            EventType.CAPTURE_SWEEP_COMPLETED,
            "worker:session-capture",
            entity_id="capture:claude-code",
            entity_type="capture_sweep",
            payload=payload,
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert report.funnel.memories_label_inherited == 0
        assert report.funnel.memories_label_inherited_by_level == {}
        assert report.funnel.sweeps_reporting_label_inheritance == 0
        assert report.funnel.sweeps == 1

    def test_a_malformed_level_map_is_skipped_not_raised(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(event_log, memories_label_inherited_by_level=3)
        _emit_sweep(
            event_log,
            memories_label_inherited_by_level={
                "restricted": "two",
                "confidential": True,
            },
        )

        report = summarize_capture_coverage(event_log, days=7)

        assert report.funnel.memories_label_inherited_by_level == {}
        assert report.funnel.sweeps == 2


def _emit_sweep_at(event_log: SQLiteEventLog, at: datetime, **overrides: Any) -> None:
    event_log.append(
        Event(
            event_type=EventType.CAPTURE_SWEEP_COMPLETED,
            source="worker:session-capture",
            entity_id="capture:claude-code",
            entity_type="capture_sweep",
            occurred_at=at,
            recorded_at=at,
            payload=_sweep_payload(**overrides),
        )
    )


#: The newest sweep could not judge any of its 9 sessions.
_OUTAGE = {
    "sessions_parsed": 9,
    "sessions_triggered": 0,
    "sessions_judge_unavailable": 9,
    "sessions_judge_unavailable_by_reason": {"billing": 9},
    "sessions_with_memory": 0,
    "memories_written": 0,
}


class TestJudgeOutage:
    """A sweep whose every judge call failed degrades capture health (#1329).

    Before this, nine credit-balance failures in a row read ``ok`` because
    earlier sweeps in the window kept the rate up.
    """

    def test_outage_after_healthy_sweeps_degrades_and_keeps_the_rate(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        now = datetime.now(tz=UTC)
        _emit_sweep_at(
            event_log,
            now - timedelta(days=2),
            sessions_triggered=20,
            sessions_with_memory=17,
        )
        _emit_sweep_at(event_log, now - timedelta(hours=1), **_OUTAGE)

        report = summarize_capture_coverage(event_log, days=7)

        assert report.state == "degraded"
        assert report.judge_outage is True
        assert report.judge_outage_cause == "billing"
        assert "dominant cause: billing, 9 of 9" in report.degraded_reason
        assert "credit balance" in report.degraded_reason
        # The window's rate is still worth reading; the outage is the reason.
        assert report.capture_rate == pytest.approx(17 / 20)
        assert report.funnel.sessions_judge_unavailable_by_reason == {"billing": 9}

    def test_dominant_cause_is_the_largest_count(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            **{
                **_OUTAGE,
                "sessions_judge_unavailable_by_reason": {"auth": 2, "billing": 7},
            },
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage_cause == "billing"
        assert "billing, 7 of 9" in report.degraded_reason

    def test_partial_outage_is_not_degraded_but_counted(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_triggered=10,
            sessions_with_memory=5,
            sessions_judge_unavailable=3,
            sessions_judge_unavailable_by_reason={"rate_limited": 3},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.state == "measured"
        assert report.judge_outage is False
        assert report.funnel.sessions_judge_unavailable_by_reason == {"rate_limited": 3}
        assert any("rate_limited 3" in note for note in report.notes)

    def test_an_earlier_outage_recovered_by_the_newest_sweep_is_not_current(
        self, tmp_path: Path
    ) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        now = datetime.now(tz=UTC)
        _emit_sweep_at(event_log, now - timedelta(days=1), **_OUTAGE)
        _emit_sweep_at(
            event_log,
            now - timedelta(hours=1),
            sessions_triggered=10,
            sessions_with_memory=5,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"

    def test_nothing_sent_to_the_judge_is_not_an_outage(self, tmp_path: Path) -> None:
        """A sweep with no new sessions triggered nothing and lost nothing."""
        event_log = SQLiteEventLog(tmp_path / "events.db")
        now = datetime.now(tz=UTC)
        _emit_sweep_at(
            event_log,
            now - timedelta(days=1),
            sessions_triggered=10,
            sessions_with_memory=5,
        )
        _emit_sweep_at(
            event_log,
            now - timedelta(hours=1),
            sessions_parsed=0,
            sessions_triggered=0,
            sessions_judge_unavailable=0,
            sessions_with_memory=0,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"

    def test_older_events_without_the_by_reason_key(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        payload = {**_OUTAGE}
        del payload["sessions_judge_unavailable_by_reason"]
        _emit_sweep(event_log, **payload)
        # ``_sweep_payload`` has no default for the key, so it is truly absent.
        (event,) = event_log.get_events(event_type=EventType.CAPTURE_SWEEP_COMPLETED)
        assert "sessions_judge_unavailable_by_reason" not in event.payload

        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause is None
        assert "cause not recorded" in report.degraded_reason

    def test_a_newer_dry_run_does_not_hide_the_outage(self, tmp_path: Path) -> None:
        event_log = SQLiteEventLog(tmp_path / "events.db")
        now = datetime.now(tz=UTC)
        _emit_sweep_at(event_log, now - timedelta(hours=2), **_OUTAGE)
        _emit_sweep_at(
            event_log,
            now - timedelta(hours=1),
            dry_run=True,
            sessions_triggered=10,
            sessions_with_memory=5,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True

    def test_the_outage_rule_rejects_a_subject_that_ignores_triggered(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Prove the partial-outage test discriminates, per testing.md.

        A defective rule that fires on any unavailable session (ignoring
        ``sessions_triggered``) must flip the partial-outage fixture to an
        outage, or ``test_partial_outage_is_not_degraded_but_counted`` would
        pass against it and guard nothing.
        """
        from trellis.ops import capture_coverage

        def _defective(events: list[Any]) -> tuple[str, str | None] | None:
            newest = max(events, key=lambda e: e.occurred_at)
            if newest.payload.get("sessions_judge_unavailable"):
                return "judge outage: defective", None
            return None

        monkeypatch.setattr(capture_coverage, "_judge_outage", _defective)
        event_log = SQLiteEventLog(tmp_path / "events.db")
        _emit_sweep(
            event_log,
            sessions_triggered=10,
            sessions_with_memory=5,
            sessions_judge_unavailable=3,
            sessions_judge_unavailable_by_reason={"rate_limited": 3},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True  # the real rule says False


def _after_a_good_sweep(tmp_path: Path, **newest: Any) -> SQLiteEventLog:
    """A healthy sweep two days ago, then *newest* an hour ago."""
    event_log = SQLiteEventLog(tmp_path / "events.db")
    now = datetime.now(tz=UTC)
    _emit_sweep_at(
        event_log,
        now - timedelta(days=2),
        sessions_triggered=20,
        sessions_with_memory=17,
    )
    _emit_sweep_at(
        event_log, now - timedelta(hours=1), **{"sessions_with_memory": 0, **newest}
    )
    return event_log


class TestJudgeOutageCauses:
    """Which causes make a sweep an outage (#1355)."""

    @pytest.mark.parametrize(
        "cause",
        sorted(JUDGE_FAILURE_REASONS - {"billing", "auth"}),
    )
    def test_one_transient_failure_is_not_an_outage(
        self, tmp_path: Path, cause: str
    ) -> None:
        """It clears on the next sweep's retry, so a warn for it is noise."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=1,
            sessions_triggered=0,
            sessions_judge_unavailable=1,
            sessions_judge_unavailable_by_reason={cause: 1},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"
        assert any(f"{cause} 1" in note for note in report.notes)

    def test_one_failure_without_a_recorded_cause_is_not_an_outage(
        self, tmp_path: Path
    ) -> None:
        """Only a cause known to persist makes a single failure an outage."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=1,
            sessions_triggered=0,
            sessions_judge_unavailable=1,
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"

    @pytest.mark.parametrize("cause", ["billing", "auth"])
    def test_one_persistent_failure_is_an_outage(
        self, tmp_path: Path, cause: str
    ) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=1,
            sessions_triggered=0,
            sessions_judge_unavailable=1,
            sessions_judge_unavailable_by_reason={cause: 1},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == cause
        assert report.state == "degraded"
        assert "could not judge any of its" in report.degraded_reason

    def test_two_transient_failures_are_an_outage(self, tmp_path: Path) -> None:
        """The single-session exemption is exactly one session wide."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=2,
            sessions_triggered=0,
            sessions_judge_unavailable=2,
            sessions_judge_unavailable_by_reason={"timeout": 2},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == "timeout"

    @pytest.mark.parametrize("cause", ["billing", "auth"])
    def test_a_partial_persistent_outage_warns_in_that_sweep(
        self, tmp_path: Path, cause: str
    ) -> None:
        """A balance that ran out mid-sweep is reported now, not one sweep late."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=43,
            sessions_triggered=3,
            sessions_with_memory=2,
            sessions_judge_unavailable=40,
            sessions_judge_unavailable_by_reason={cause: 40},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == cause
        assert report.state == "degraded"
        assert (
            "could not judge 40 of 43 session(s), while 3 were answered"
            in report.degraded_reason
        )
        assert f"dominant cause: {cause}, 40 of 40" in report.degraded_reason
        # The window's rate is still real and still reported.
        assert report.capture_rate == pytest.approx(19 / 23, abs=1e-4)

    def test_a_partial_outage_counts_by_its_dominant_cause(
        self, tmp_path: Path
    ) -> None:
        """One billing failure among many timeouts is a transient sweep."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_triggered=10,
            sessions_with_memory=5,
            sessions_judge_unavailable=6,
            sessions_judge_unavailable_by_reason={"billing": 1, "timeout": 5},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"

    def test_malformed_answers_mean_the_judge_answered(self, tmp_path: Path) -> None:
        """A sweep whose only answers were malformed still reached the judge.

        Triggered is 0 here, so only ``sessions_judge_malformed`` stops the
        transient failures from reading as a total outage.
        """
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=5,
            sessions_triggered=0,
            sessions_judge_malformed=2,
            sessions_judge_unavailable=3,
            sessions_judge_unavailable_by_reason={"timeout": 3},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is False
        assert report.state == "measured"


class TestJudgeOutageCounts:
    """The counts and wording in ``degraded_reason`` (#1355 round 2)."""

    def test_a_first_judge_malformed_reply_is_counted_once(
        self, tmp_path: Path
    ) -> None:
        """Three answered, one of them malformed on its first judgement.

        That reply is in both ``sessions_triggered`` and
        ``sessions_judge_malformed``, so summing them says 44 sent and 4
        answered.
        """
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=43,
            sessions_triggered=3,
            sessions_judge_malformed=1,
            sessions_judge_malformed_on_rejudge=0,
            sessions_with_memory=2,
            sessions_judge_unavailable=40,
            sessions_judge_unavailable_by_reason={"billing": 40},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        reason = report.degraded_reason or ""
        assert "could not judge 40 of 43 session(s), while 3 were answered" in reason
        assert "at least" not in reason

    def test_a_rejudge_malformed_reply_adds_to_the_answered(
        self, tmp_path: Path
    ) -> None:
        """A rejudged session's malformed reply is not in triggered."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_triggered=3,
            sessions_judge_malformed=1,
            sessions_judge_malformed_on_rejudge=1,
            sessions_judge_unavailable=40,
            sessions_judge_unavailable_by_reason={"billing": 40},
        )
        reason = summarize_capture_coverage(event_log, days=7).degraded_reason or ""
        assert "could not judge 40 of 44 session(s), while 4 were answered" in reason

    def test_a_sweep_without_the_rejudge_count_gives_a_lower_bound(
        self, tmp_path: Path
    ) -> None:
        """Either split is possible, so the smaller total is printed as a bound."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_triggered=3,
            sessions_judge_malformed=1,
            sessions_judge_unavailable=40,
            sessions_judge_unavailable_by_reason={"billing": 40},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        reason = report.degraded_reason or ""
        assert (
            "could not judge 40 of at least 43 session(s), "
            "while at least 3 were answered"
        ) in reason

    @pytest.mark.parametrize("other", ["bad_request", "timeout", "overloaded"])
    @pytest.mark.parametrize("persistent", ["billing", "auth"])
    def test_a_tie_goes_to_the_persistent_cause(
        self, tmp_path: Path, persistent: str, other: str
    ) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_triggered=5,
            sessions_judge_unavailable=2,
            sessions_judge_unavailable_by_reason={persistent: 1, other: 1},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == persistent

    def test_a_dominant_but_mixed_billing_cause_is_an_outage(
        self, tmp_path: Path
    ) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_triggered=5,
            sessions_judge_unavailable=40,
            sessions_judge_unavailable_by_reason={"billing": 30, "timeout": 10},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == "billing"
        assert "dominant cause: billing, 30 of 40" in (report.degraded_reason or "")

    @pytest.mark.parametrize("cause", ["billing", "auth"])
    def test_a_total_persistent_outage_does_not_promise_a_retry(
        self, tmp_path: Path, cause: str
    ) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=1,
            sessions_triggered=0,
            sessions_judge_unavailable=1,
            sessions_judge_unavailable_by_reason={cause: 1},
        )
        reason = summarize_capture_coverage(event_log, days=7).degraded_reason or ""
        assert "could not judge any of its" in reason
        assert f"A {cause} failure does not clear on retry" in reason
        assert "retried on the next sweep" not in reason

    def test_unsent_sessions_are_not_called_sent_in_a_total_outage(
        self, tmp_path: Path
    ) -> None:
        """``no_client`` and ``prompt_too_large`` sessions never reached the judge."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=4,
            sessions_triggered=0,
            sessions_judge_unavailable=4,
            sessions_judge_unavailable_by_reason={
                "billing": 2,
                "no_client": 1,
                "prompt_too_large": 1,
            },
        )
        reason = summarize_capture_coverage(event_log, days=7).degraded_reason or ""
        assert "could not judge any of its 4 session(s)" in reason
        assert "sent" not in reason
        assert "call" not in reason

    def test_two_no_client_sessions_are_a_total_outage(self, tmp_path: Path) -> None:
        """Neither session reached the judge, and that is still an outage."""
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=2,
            sessions_triggered=0,
            sessions_judge_unavailable=2,
            sessions_judge_unavailable_by_reason={"no_client": 2},
        )
        report = summarize_capture_coverage(event_log, days=7)
        assert report.judge_outage is True
        assert report.judge_outage_cause == "no_client"
        assert report.state == "degraded"
        reason = report.degraded_reason or ""
        assert "could not judge any of its 2 session(s)" in reason
        assert "no distillation judge is configured" in reason

    def test_unsent_sessions_are_not_called_sent_in_a_partial_outage(
        self, tmp_path: Path
    ) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=6,
            sessions_triggered=2,
            sessions_judge_unavailable=4,
            sessions_judge_unavailable_by_reason={
                "billing": 2,
                "no_client": 1,
                "prompt_too_large": 1,
            },
        )
        reason = summarize_capture_coverage(event_log, days=7).degraded_reason or ""
        assert "could not judge 4 of 6 session(s), while 2 were answered" in reason
        assert "sent" not in reason
        assert "call" not in reason

    def test_a_total_transient_outage_says_it_is_retried(self, tmp_path: Path) -> None:
        event_log = _after_a_good_sweep(
            tmp_path,
            sessions_parsed=2,
            sessions_triggered=0,
            sessions_judge_unavailable=2,
            sessions_judge_unavailable_by_reason={"timeout": 2},
        )
        reason = summarize_capture_coverage(event_log, days=7).degraded_reason or ""
        assert "retried on the next sweep" in reason
        assert "does not clear on retry" not in reason
