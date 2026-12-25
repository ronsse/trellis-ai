"""The memory-extraction state signal and its reader (#987).

Each test seeds ``MEMORY_EXTRACTION_STATE`` rows into a real SQLite event log
with timestamps the test chose, because the writer's own clock is "now" and
the reader's job is the order and age of rows.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

from trellis.ops.memory_extraction_health import (
    emit_memory_extraction_state,
    summarize_memory_extraction,
)
from trellis.ops.write_health import summarize_backend_health
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.sqlite.event_log import SQLiteEventLog


def _now() -> datetime:
    return datetime.now(tz=UTC).replace(microsecond=0)


def _row(
    event_log: SQLiteEventLog,
    state: str,
    *,
    hours_ago: float,
    reason: str | None = None,
) -> datetime:
    at = _now() - timedelta(hours=hours_ago)
    event_log.append(
        Event(
            event_type=EventType.MEMORY_EXTRACTION_STATE,
            source="mcp:memory_extraction",
            occurred_at=at,
            payload={"state": state, "reason": reason, "error_type": None},
        )
    )
    return at


class TestEmit:
    def test_writes_one_row_with_the_documented_payload(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "events.db")

        landed = emit_memory_extraction_state(
            log, state="unavailable", reason="build_failed", error_type="ValueError"
        )

        (event,) = log.get_events(event_type=EventType.MEMORY_EXTRACTION_STATE)
        assert landed is True
        assert event.source == "mcp:memory_extraction"
        assert event.payload == {
            "state": "unavailable",
            "reason": "build_failed",
            "error_type": "ValueError",
        }

    def test_a_broken_event_log_costs_the_row_not_the_caller(self) -> None:
        class _Broken:
            def emit(self, *args: Any, **kwargs: Any) -> None:
                msg = "event log down"
                raise OSError(msg)

        assert emit_memory_extraction_state(_Broken(), state="available") is False  # type: ignore[arg-type]


class TestSummarize:
    def test_a_window_with_no_row_is_unobserved_not_healthy(
        self, tmp_path: Path
    ) -> None:
        report = summarize_memory_extraction(SQLiteEventLog(tmp_path / "e.db"))

        assert report.state == "unobserved"
        assert report.since is None
        assert report.unavailable_events == 0

    def test_newest_unavailable_row_wins_and_dates_the_outage(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _row(log, "available", hours_ago=30)
        first = _row(log, "unavailable", hours_ago=20, reason="no_llm_client")
        _row(log, "unavailable", hours_ago=2, reason="no_llm_client")

        report = summarize_memory_extraction(log)

        assert report.state == "unavailable"
        assert report.reason == "no_llm_client"
        # "Dark since" is the start of the newest run, not the newest row:
        # the refresh row two hours ago is the same outage.
        assert report.since == first
        assert report.unavailable_events == 2

    def test_a_later_available_row_clears_it(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _row(log, "unavailable", hours_ago=5, reason="no_llm_client")
        recovered = _row(log, "available", hours_ago=1)

        report = summarize_memory_extraction(log)

        assert report.state == "available"
        assert report.reason is None
        assert report.since == recovered

    def test_a_row_older_than_the_window_is_not_read(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _row(log, "unavailable", hours_ago=24 * 10, reason="no_llm_client")

        assert summarize_memory_extraction(log, days=7).state == "unobserved"

    def test_a_malformed_row_is_skipped_not_fatal(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        log.append(
            Event(
                event_type=EventType.MEMORY_EXTRACTION_STATE,
                source="mcp:memory_extraction",
                payload={"state": "bogus"},
            )
        )

        assert summarize_memory_extraction(log).state == "unobserved"


class TestBackendHealth:
    def test_unavailable_warns_with_reason_and_onset(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        since = _row(log, "unavailable", hours_ago=3, reason="no_llm_client")

        report = summarize_backend_health(log, days=7)

        assert report.status == "warn"
        assert report.memory_extraction.state == "unavailable"
        (reason,) = [r for r in report.reasons if "memory extraction" in r]
        assert "no_llm_client" in reason
        assert f"{since:%Y-%m-%d %H:%M} UTC" in reason
        # A report about the newest event, scoped to one process: several
        # processes share the log, so it must not claim every save is bare.
        assert "most recent extraction-state report" in reason
        assert "saves on that process" in reason
        assert "every save" not in reason

    def test_available_and_unobserved_do_not_warn(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        assert summarize_backend_health(log, days=7).status == "ok"

        _row(log, "unavailable", hours_ago=4, reason="no_llm_client")
        _row(log, "available", hours_ago=1)
        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.state == "available"
        assert not [r for r in report.reasons if "memory extraction" in r]
        assert report.status == "ok"


#: Seeds a row with no ``failure_kind`` key at all.
_MISSING_KIND: Any = object()


def _failure(
    event_log: SQLiteEventLog,
    kind: Any,
    *,
    hours_ago: float,
    document_id: str | None,
    source_hint: str | None = "save_memory",
) -> None:
    payload: dict[str, Any] = {
        "extractor_id": "LLMExtractor",
        "extractor_tier": "llm",
        "failure_kind": kind,
        "source_hint": source_hint,
        "document_id": document_id,
    }
    if kind is _MISSING_KIND:
        del payload["failure_kind"]
    event_log.append(
        Event(
            event_type=EventType.EXTRACTION_FAILED,
            source="extraction_failure_helper",
            occurred_at=_now() - timedelta(hours=hours_ago),
            payload=payload,
        )
    )


class TestExtractionFailures:
    """#1424: a built extractor whose calls fail is named, not read as healthy."""

    def test_a_real_parse_failure_on_the_save_memory_path_is_counted(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """End to end: the factory's extractor writes the row the reader counts."""
        import asyncio

        import pytest

        from trellis.extract.context import ExtractionContext
        from trellis.extract.save_memory import build_save_memory_extractor
        from trellis.extract.telemetry import (
            ExtractionFailureError,
            reset_extraction_failure_state,
        )
        from trellis.llm.types import LLMResponse, TokenUsage

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        reset_extraction_failure_state()

        class _Truncating:
            async def generate(self, **kwargs: Any) -> LLMResponse:
                return LLMResponse(
                    content='{"entities": [{"na',
                    model="fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                )

        log = SQLiteEventLog(tmp_path / "e.db")
        extractor = build_save_memory_extractor(
            alias_resolver=lambda _alias: [],
            llm_client=_Truncating(),
            event_log=log,
        )
        with pytest.raises(ExtractionFailureError):
            asyncio.run(
                extractor.extract(
                    {"doc_id": "doc-a", "text": "a short note"},
                    source_hint="save_memory",
                    context=ExtractionContext(allow_llm_fallback=True),
                )
            )
        reset_extraction_failure_state()

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-a"]
        assert report.status == "warn"
        (reason,) = [r for r in report.reasons if "extraction call(s) failed" in r]
        assert "1 memory extraction call(s) failed (parse_error 1)" in reason
        assert "across 1 document(s)" in reason

    def test_a_reply_cut_off_at_max_tokens_counts_as_lost_and_warns(
        self, tmp_path: Path, monkeypatch: Any
    ) -> None:
        """End to end: ``max_tokens_reached`` is a loss the reader names."""
        import asyncio

        from trellis.extract.context import ExtractionContext
        from trellis.extract.save_memory import build_save_memory_extractor
        from trellis.extract.telemetry import (
            ExtractionFailureError,
            reset_extraction_failure_state,
        )
        from trellis.llm.types import (
            STOP_REASON_MAX_TOKENS,
            LLMResponse,
            TokenUsage,
        )

        monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
        reset_extraction_failure_state()

        class _CutOff:
            async def generate(self, **kwargs: Any) -> LLMResponse:
                return LLMResponse(
                    content='{"entities": [{"na',
                    model="fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                    stop_reason=STOP_REASON_MAX_TOKENS,
                )

        log = SQLiteEventLog(tmp_path / "e.db")
        extractor = build_save_memory_extractor(
            alias_resolver=lambda _alias: [],
            llm_client=_CutOff(),
            event_log=log,
        )
        with pytest.raises(ExtractionFailureError):
            asyncio.run(
                extractor.extract(
                    {"doc_id": "doc-cut", "text": "a short note"},
                    source_hint="save_memory",
                    context=ExtractionContext(allow_llm_fallback=True),
                )
            )
        reset_extraction_failure_state()

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.failures_by_kind == {"max_tokens_reached": 1}
        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-cut"]
        assert report.status == "warn"
        assert any(
            "1 memory extraction call(s) failed (max_tokens_reached 1)" in r
            for r in report.reasons
        )

    def test_counts_by_kind_and_lists_documents_newest_first(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _row(log, "available", hours_ago=10)
        _failure(log, "parse_error", hours_ago=5, document_id="doc-old")
        _failure(log, "validation_error", hours_ago=3, document_id="doc-new")
        _failure(log, "parse_error", hours_ago=2, document_id="doc-old")
        # Telemetry about a pass that still wrote its entities: counted by
        # kind, never as a lost memory.
        _failure(log, "model_identity_missing", hours_ago=1, document_id="doc-ok")
        # Another extraction path's failure is not this report's business.
        _failure(
            log, "parse_error", hours_ago=1, document_id="t-1", source_hint="trace"
        )

        report = summarize_memory_extraction(log, days=7)

        assert report.state == "available"
        assert report.failures_by_kind == {
            "parse_error": 2,
            "validation_error": 1,
            "model_identity_missing": 1,
        }
        assert report.lost_extractions == 3
        assert report.lost_documents == 2
        assert report.lost_document_ids == ["doc-old", "doc-new"]

    def test_failures_older_than_the_window_are_not_counted(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=24 * 8, document_id="doc-a")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.lost_extractions == 0
        assert report.status == "ok"

    def test_a_non_lost_kind_alone_does_not_warn(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "model_identity_missing", hours_ago=1, document_id="doc-a")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.failures_by_kind == {
            "model_identity_missing": 1
        }
        assert report.status == "ok"

    def test_an_unknown_kind_counts_as_lost_and_warns(self, tmp_path: Path) -> None:
        """A kind this reader has never heard of fails toward "lost"."""
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "kind_added_later", hours_ago=1, document_id="doc-u")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-u"]
        assert report.status == "warn"
        assert any("kind_added_later 1" in r for r in report.reasons)

    @pytest.mark.parametrize(
        "kind",
        [7, None, ["parse_error"], "", "   ", _MISSING_KIND],
        ids=["int", "none", "list", "empty", "blank", "missing"],
    )
    def test_a_malformed_kind_counts_as_lost_under_one_bucket(
        self, tmp_path: Path, kind: Any
    ) -> None:
        """A row whose kind cannot be read is a loss, never a skipped row."""
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, kind, hours_ago=1, document_id="doc-m")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.failures_by_kind == {"(malformed)": 1}
        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-m"]
        assert report.status == "warn"
        assert any("((malformed) 1)" in r for r in report.reasons)

    def test_entities_not_written_counts_as_lost_beside_an_exempt_kind(
        self, tmp_path: Path
    ) -> None:
        """The exempt kinds stay exempt; the write's loss is its own row."""
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "judged_op_correlation_failed", hours_ago=1, document_id="doc-w")
        _failure(log, "entities_not_written", hours_ago=1, document_id="doc-w")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.failures_by_kind == {
            "judged_op_correlation_failed": 1,
            "entities_not_written": 1,
        }
        assert report.memory_extraction.lost_extractions == 1
        assert report.memory_extraction.lost_document_ids == ["doc-w"]
        assert report.status == "warn"
        assert any("(entities_not_written 1)" in r for r in report.reasons)

    def test_lost_ids_are_newest_first_and_capped_at_twenty(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        for i in range(25):
            # doc-00 is oldest, doc-24 newest.
            _failure(log, "parse_error", hours_ago=30 - i, document_id=f"doc-{i:02d}")

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_extractions == 25
        assert report.lost_documents == 25
        assert report.lost_document_ids == [f"doc-{i:02d}" for i in range(24, 4, -1)]

    def test_a_truncated_failure_read_is_stated_and_warns(self, tmp_path: Path) -> None:
        """Other paths' rows can push a save_memory failure past the read cap."""
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=10, document_id="doc-lost")
        for i in range(3):
            _failure(
                log,
                "parse_error",
                hours_ago=1,
                document_id=f"t-{i}",
                source_hint="trace",
            )

        report = summarize_backend_health(log, days=7, limit=3)

        assert report.memory_extraction.failure_scan.truncated
        assert report.memory_extraction.lost_extractions == 0
        assert report.scan.truncated
        assert report.status == "warn"


def _entity(
    event_log: SQLiteEventLog,
    *,
    hours_ago: float,
    entity_id: str = "ent-1",
    document_ids: Any = (),
) -> None:
    event_log.append(
        Event(
            event_type=EventType.ENTITY_CREATED,
            source="mutation_executor",
            entity_id=entity_id,
            occurred_at=_now() - timedelta(hours=hours_ago),
            payload={
                "name": "n",
                "node_role": "semantic",
                "document_ids": list(document_ids)
                if isinstance(document_ids, tuple)
                else document_ids,
            },
        )
    )


def _success(
    event_log: SQLiteEventLog,
    *,
    hours_ago: float,
    document_id: str,
    source_hint: str = "save_memory",
) -> None:
    event_log.append(
        Event(
            event_type=EventType.EXTRACTION_SUCCEEDED,
            source="memory_extraction",
            entity_id=document_id,
            entity_type="document",
            occurred_at=_now() - timedelta(hours=hours_ago),
            payload={
                "document_id": document_id,
                "source_hint": source_hint,
                "requested_by": "cli:admin-reextract-memories",
                "commands_succeeded": 1,
                "commands_refused": 0,
            },
        )
    )


class TestRepairClearsALoss:
    """Only the document's own success row, strictly newer, clears a loss."""

    def test_a_success_row_after_the_loss_clears_it(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _failure(log, "max_tokens_reached", hours_ago=2, document_id="doc-b")
        _success(log, hours_ago=1, document_id="doc-a")

        report = summarize_backend_health(log, days=7)
        extraction = report.memory_extraction

        assert extraction.lost_document_ids == ["doc-b"]
        assert extraction.lost_documents == 1
        assert extraction.lost_extractions == 1
        assert extraction.repaired_documents == 1
        assert extraction.lost_by_kind == {"max_tokens_reached": 1}
        # Every row the path wrote is still counted by kind.
        assert extraction.failures_by_kind == {
            "parse_error": 1,
            "max_tokens_reached": 1,
        }
        assert any("(max_tokens_reached 1)" in r for r in report.reasons)
        assert not any("parse_error" in r for r in report.reasons)

    def test_every_loss_repaired_reads_ok(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _success(log, hours_ago=1, document_id="doc-a")

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.lost_extractions == 0
        assert report.memory_extraction.repaired_documents == 1
        assert report.status == "ok"

    def test_a_success_row_older_than_the_loss_does_not_clear_it(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _success(log, hours_ago=4, document_id="doc-a")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_document_ids == ["doc-a"]
        assert report.repaired_documents == 0

    def test_a_success_row_at_the_same_instant_stays_lost(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _success(log, hours_ago=3, document_id="doc-a")

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_document_ids == ["doc-a"]
        assert report.repaired_documents == 0

    def test_a_loss_after_the_repair_counts_again(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=5, document_id="doc-a")
        _success(log, hours_ago=4, document_id="doc-a")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_document_ids == ["doc-a"]
        assert report.lost_extractions == 2
        assert report.repaired_documents == 0

    def test_another_documents_success_clears_nothing(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _success(log, hours_ago=1, document_id="doc-b")
        _success(log, hours_ago=1, document_id="doc-a", source_hint="trace")

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_document_ids == ["doc-a"]

    @pytest.mark.parametrize(
        ("entity_id", "document_ids"),
        [("doc-a", ()), ("ent-1", ("doc-a",))],
        ids=["anchor_id", "document_ids"],
    )
    def test_a_later_linked_entity_clears_nothing(
        self, tmp_path: Path, entity_id: str, document_ids: tuple[str, ...]
    ) -> None:
        # Any writer can link an entity to any document (#1446 review).
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _entity(log, hours_ago=1, entity_id=entity_id, document_ids=document_ids)

        report = summarize_memory_extraction(log, days=7)

        assert report.lost_document_ids == ["doc-a"]
        assert report.repaired_documents == 0

    def test_a_capped_success_read_errs_toward_lost(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=5, document_id="doc-a")
        _success(log, hours_ago=4, document_id="doc-a")
        _success(log, hours_ago=2, document_id="doc-x")
        _success(log, hours_ago=1, document_id="doc-y")

        report = summarize_memory_extraction(log, days=7, limit=2)

        # The oldest success row fell off the capped read: still lost, and said.
        assert report.lost_document_ids == ["doc-a"]
        assert report.repair_scan.truncated is True

    def test_no_loss_leaves_the_merged_scan_total_known(self, tmp_path: Path) -> None:
        # Only an unrelated row in the window: the repair read is skipped, and
        # its coverage must not blank the report's merged ``matched``.
        log = SQLiteEventLog(tmp_path / "e.db")
        _row(log, "available", hours_ago=1)

        report = summarize_backend_health(log, days=7)

        assert report.memory_extraction.repair_scan.matched == 0
        assert report.scan.matched is not None
        assert report.scan.dropped == 0

    def test_lost_memory_documents_is_uncapped(self, tmp_path: Path) -> None:
        from trellis.ops.memory_extraction_health import lost_memory_documents

        log = SQLiteEventLog(tmp_path / "e.db")
        for i in range(25):
            _failure(log, "parse_error", hours_ago=30 - i, document_id=f"doc-{i:02d}")

        lost = lost_memory_documents(log, days=7)
        report = summarize_memory_extraction(log, days=7)

        assert lost.document_ids == [f"doc-{i:02d}" for i in range(24, -1, -1)]
        assert report.lost_document_ids == lost.document_ids[:20]


class TestOutcomeForOneDocument:
    def _outcome(self, log: SQLiteEventLog, doc_id: str = "doc-a") -> str:
        from trellis.ops.memory_extraction_health import memory_extraction_outcome

        return memory_extraction_outcome(log, doc_id)

    def test_no_rows_is_none(self, tmp_path: Path) -> None:
        assert self._outcome(SQLiteEventLog(tmp_path / "e.db")) == "none"

    def test_a_loss_older_than_any_window_is_lost(self, tmp_path: Path) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=24 * 60, document_id="doc-a")
        assert self._outcome(log) == "lost"

    def test_a_later_success_is_succeeded_and_a_tie_is_lost(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "parse_error", hours_ago=3, document_id="doc-a")
        _success(log, hours_ago=3, document_id="doc-a")
        assert self._outcome(log) == "lost"
        _success(log, hours_ago=2, document_id="doc-a")
        assert self._outcome(log) == "succeeded"
        _failure(log, "parse_error", hours_ago=1, document_id="doc-a")
        assert self._outcome(log) == "lost"

    def test_an_exempt_kind_is_not_a_loss_and_other_documents_do_not_count(
        self, tmp_path: Path
    ) -> None:
        log = SQLiteEventLog(tmp_path / "e.db")
        _failure(log, "model_identity_missing", hours_ago=1, document_id="doc-a")
        _failure(log, "parse_error", hours_ago=1, document_id="doc-b")
        _success(log, hours_ago=1, document_id="doc-c")
        assert self._outcome(log) == "none"
        _success(log, hours_ago=2, document_id="doc-a")
        assert self._outcome(log) == "succeeded"
