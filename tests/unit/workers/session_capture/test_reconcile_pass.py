"""The capture sweep's reconcile pass — verdicts, and when they are applied.

This module had **zero** tests before #407/#408, which is how two silent
failures lived in it: a ``--dry-run`` that stale-marked pre-existing documents
and emitted audit events, and a ``mark_document_superseded`` return value that
both callers discarded.

Everything here is synthetic (this repo is public) and the local model is a
canned :class:`~.conftest.FakeLLMClient`; no test makes a network call.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, NamedTuple
from unittest.mock import MagicMock

import pytest

from trellis.core.document_write import REDACTION_TOMBSTONE_REASON
from trellis.core.precedent_document import PRECEDENT_ENTITY_ID_PREFIX
from trellis.retrieve.lifecycle import declared_successor
from trellis.stores.base.event_log import EventType
from trellis_workers.session_capture import reconcile_pass
from trellis_workers.session_capture.capture import run_capture
from trellis_workers.session_capture.models import CandidateMemory, CaptureReport

from .conftest import (
    FakeLLMClient,
    assistant_turn,
    candidates_json,
    good_candidate,
    tool_result_turn,
    user_turn,
    write_transcript,
)

_SUPERSEDE = '{"decision": "supersede", "confidence": 0.9}'


@pytest.fixture(autouse=True)
def _reconcile_on(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test here is about the flag-gated verdict tier."""
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")


def _registry(tmp_path: Path) -> MagicMock:
    from trellis.stores.sqlite.document import SQLiteDocumentStore
    from trellis.stores.sqlite.event_log import SQLiteEventLog
    from trellis.stores.sqlite.vector import SQLiteVectorStore

    reg = MagicMock()
    reg.knowledge.document_store = SQLiteDocumentStore(tmp_path / "docs.db")
    reg.knowledge.vector_store = SQLiteVectorStore(tmp_path / "vectors.db")
    reg.operational.event_log = SQLiteEventLog(tmp_path / "events.db")
    return reg


def _error_session(path: Path, session_id: str) -> None:
    """A capture-mandatory (has_error) transcript."""
    write_transcript(
        path,
        [
            user_turn("run the deploy", session_id),
            assistant_turn("running the migration", "Bash", session_id),
            tool_result_turn(is_error=True, session_id=session_id),
        ],
    )


def _near_duplicate() -> dict[str, Any]:
    """A candidate ~0.9 Jaccard from :func:`good_candidate` — near, not exact."""
    return good_candidate(memory=good_candidate()["memory"].replace("boots", "starts"))


def _candidate(
    doc_id: str, *, content: str = "", supersedes: str | None = None
) -> CandidateMemory:
    """A post-gating candidate: only the writer-populated fields matter here."""
    candidate = CandidateMemory(
        title="t",
        memory="m",
        memory_type="factual",
        signal="success",
        evidence="e",
        non_derivable=True,
        durable=True,
        actionable=True,
        confidence=0.9,
    )
    candidate.doc_id = doc_id
    candidate.content = content
    candidate.supersedes_doc_id = supersedes
    return candidate


def _captures(registry: MagicMock) -> dict[str, dict[str, Any]]:
    docs = registry.knowledge.document_store.list_documents(limit=1000)
    return {
        d["doc_id"]: d for d in docs if d["doc_id"].startswith("capture:claude-code:")
    }


def _seed_one_memory(registry: MagicMock, root: Path, wm: Path) -> str:
    """Run a live sweep that stores exactly one capture, and return its id."""
    _error_session(root / "proj" / "sess-fake-0001.jsonl", "sess-fake-0001")
    run_capture(
        registry,
        transcripts_root=root,
        watermark_path=wm,
        llm_client=FakeLLMClient([candidates_json(good_candidate())]),
    )
    stored = _captures(registry)
    assert len(stored) == 1
    return next(iter(stored))


def _count_puts(store: Any, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every ``put`` against *store* for the rest of the test."""
    seen: list[str] = []
    real = store.put

    def _spy(doc_id: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(str(doc_id))
        return real(doc_id, *args, **kwargs)

    monkeypatch.setattr(store, "put", _spy)
    return seen


# ---------------------------------------------------------------------------
# #408 — a dry run plans; it does not write and does not emit
# ---------------------------------------------------------------------------


class _DryRun(NamedTuple):
    """What one dry-run sweep left behind, for the assertions below."""

    registry: MagicMock
    report: CaptureReport
    seed_id: str
    puts: list[str]
    new_events: list[Any]


class TestDryRunSupersede:
    """A ``--dry-run`` sweep whose judge returns SUPERSEDE.

    The target is a *pre-existing* document, not one of the sweep's own
    candidates, which is what made the un-fixed behaviour worse than a
    stray write: an operator previewing a sweep silently changed the
    lifecycle state of memories already in the store.
    """

    @staticmethod
    def _run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _DryRun:
        registry = _registry(tmp_path)
        root = tmp_path / "projects"
        wm = tmp_path / "wm.json"
        seed_id = _seed_one_memory(registry, root, wm)

        _error_session(root / "proj" / "sess-fake-0002.jsonl", "sess-fake-0002")
        puts = _count_puts(registry.knowledge.document_store, monkeypatch)
        log = registry.operational.event_log
        before = {e.event_id for e in log.get_events(limit=1000)}
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([candidates_json(_near_duplicate()), _SUPERSEDE]),
            dry_run=True,
        )
        return _DryRun(
            registry=registry,
            report=report,
            seed_id=seed_id,
            puts=puts,
            new_events=[
                e for e in log.get_events(limit=1000) if e.event_id not in before
            ],
        )

    def test_writes_nothing_to_the_document_store(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Asserted against the store, not against a returned plan.

        Un-fixed, ``_apply_verdict`` reached ``mark_document_superseded`` →
        ``document_store.put`` for the seeded doc. Since #397 that write
        preserves ``updated_at``, so the row is byte-identical apart from the
        lifecycle key — the stray write got *less* visible, not less real.
        """
        run = self._run(tmp_path, monkeypatch)

        assert run.puts == []
        stored = _captures(run.registry)
        assert set(stored) == {run.seed_id}
        assert "lifecycle" not in (stored[run.seed_id]["metadata"] or {})

    def test_emits_no_audit_events_but_the_flagged_funnel_records(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No ``MEMORY_OP_JUDGED`` — the event the un-fixed dry run appended.

        The whole set of new events is asserted, not just the absence of the
        judged one, so "a dry run writes no history" stays a claim about a
        known list rather than about the one type this fix touched. Two types
        survive and both are pre-existing plan records that carry
        ``dry_run=True`` in their own payload: ``CORPUS_SYNCED`` from the
        write seam, and ``CAPTURE_SWEEP_COMPLETED``, which is emitted
        unconditionally so that a sweep judging sessions and keeping none
        cannot look like a sweep that never ran.
        """
        run = self._run(tmp_path, monkeypatch)

        assert {e.event_type for e in run.new_events} == {
            EventType.CORPUS_SYNCED,
            EventType.CAPTURE_SWEEP_COMPLETED,
        }
        assert all(e.payload["dry_run"] is True for e in run.new_events)

    def test_still_reports_the_verdict_it_would_have_applied(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The half of the fix that is easy to lose.

        Gating the *model call* instead of the two side-effect sites would
        also make the two assertions above pass — and would make a dry run
        preview a different sweep from the one it claims to be previewing.
        """
        report = self._run(tmp_path, monkeypatch).report

        assert report.dry_run is True
        assert report.candidates_reconciled_supersede == 1
        assert report.supersessions_failed == 0
        assert report.to_payload()["candidates_reconciled_supersede"] == 1


# ---------------------------------------------------------------------------
# #407 — the same-sweep supersession is ordinary operation, not a race
# ---------------------------------------------------------------------------


class TestSameSweepSupersession:
    def test_second_candidate_supersedes_the_first_end_to_end(
        self, tmp_path: Path
    ) -> None:
        """Two candidates of one session, the second superseding the first.

        ``adjudicate`` adds each survivor to its own ``index`` inside the
        candidate loop while nothing is persisted until ``_write_records``
        runs afterwards, so the target of this supersession does not exist
        yet at verdict time. Un-fixed, ``mark_document_superseded`` returned
        ``False``, the bool was discarded, and the sweep wrote the earlier doc
        with no lifecycle marker while the later one carried a
        ``supersedes_doc_id`` pointing at it — a claim contradicted by the
        very row it named.
        """
        registry = _registry(tmp_path)
        root = tmp_path / "projects"
        _error_session(root / "proj" / "sess-fake-0001.jsonl", "sess-fake-0001")
        client = FakeLLMClient(
            [candidates_json(good_candidate(), _near_duplicate()), _SUPERSEDE]
        )

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=tmp_path / "wm.json",
            llm_client=client,
        )

        stored = _captures(registry)
        assert report.memories_written == 2
        assert report.candidates_reconciled_supersede == 1
        assert report.supersessions_failed == 0
        # The write seam's own near-duplicate notice is expected here and is
        # not a supersession failure; nothing from apply_supersessions fires.
        assert [w for w in report.warnings if w["kind"].startswith("supersede")] == []

        successors = [
            d for d in stored.values() if d["metadata"].get("supersedes_doc_id")
        ]
        assert len(successors) == 1
        successor = successors[0]
        target_id = successor["metadata"]["supersedes_doc_id"]
        # Not dangling: the named row exists...
        assert target_id in stored
        # ...and it agrees that it was superseded, by this successor.
        lifecycle = stored[target_id]["metadata"]["lifecycle"]
        assert lifecycle["state"] == "superseded"
        assert lifecycle["superseded_by"] == successor["doc_id"]

    def test_adjudicate_writes_nothing_to_the_document_store(
        self, tmp_path: Path
    ) -> None:
        """The structural half of the fix, pinned as a property.

        Ordering is what makes the two issues go away, so it is asserted
        directly: with a store that refuses every ``put``, adjudication still
        completes. A future side effect added inside the candidate loop fails
        here whether or not whoever added it remembered ``dry_run``.
        """
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        seed_id = _seed_one_memory(
            registry, tmp_path / "projects", tmp_path / "wm.json"
        )

        def _refuse(*_args: Any, **_kwargs: Any) -> str:
            msg = "adjudicate must not write to the document store"
            raise AssertionError(msg)

        seed_content = _captures(registry)[seed_id]["content"]
        docs.put = _refuse  # type: ignore[method-assign]
        candidate = _candidate(
            "capture:claude-code:deadbeefdeadbeef",
            content=seed_content.replace("boots", "starts"),
        )
        report = CaptureReport(transcripts_root="/nowhere")

        survivors = reconcile_pass.adjudicate(
            registry,
            [candidate],
            client=FakeLLMClient([_SUPERSEDE]),
            id_prefix="capture:claude-code:",
            report=report,
            dry_run=False,
        )

        assert survivors == [candidate]
        assert candidate.supersedes_doc_id == seed_id
        assert report.candidates_reconciled_supersede == 1


# ---------------------------------------------------------------------------
# #407 — apply_supersessions reads the bool it is handed
# ---------------------------------------------------------------------------


class TestApplySupersessions:
    def test_vanished_target_is_counted_and_warned(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The counter, the warning, the withdrawn claim — and the stamp.

        The withdrawal is a metadata-only correction, so it must not move
        ``updated_at`` (#397): a public column whose readers include
        ``KeywordSearch``'s recency decay, ``mutate.retention``'s age gate and
        ``file_context._newest_timestamp``, which is a *gate*. Pinned against
        an advancing clock rather than wall time — the two puts are
        microseconds apart, so a frozen or real clock gives them the same
        stamp and the assertion would hold with the flag removed.
        """
        import itertools
        from datetime import UTC, datetime, timedelta

        from trellis.stores.sqlite.document import SQLiteDocumentStore

        ticks = itertools.count()
        base = datetime.now(UTC) - timedelta(days=30)
        monkeypatch.setattr(
            "trellis.stores.sqlite.document.utc_now",
            lambda: base + timedelta(minutes=next(ticks)),
        )
        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("new-doc", "successor", {"supersedes_doc_id": "gone-doc"})
        report = CaptureReport(transcripts_root="/nowhere")

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes="gone-doc")],
            report,
            vector_store=None,
        )

        assert report.supersessions_failed == 1
        assert report.warnings == [
            {
                "kind": "supersede_target_missing",
                "old_doc_id": "gone-doc",
                "new_doc_id": "new-doc",
            }
        ]
        # The successor stops claiming it — the counter records the failure,
        # it does not excuse leaving a pointer to a document that is not
        # there, which is #407's title.
        row = docs.get("new-doc")
        assert "supersedes_doc_id" not in row["metadata"]
        assert row["metadata"]["reconciliation"] == "stale_recheck"
        assert row["updated_at"] == row["created_at"]

    def test_a_protected_target_is_reported_as_protected_not_missing(
        self, tmp_path: Path
    ) -> None:
        """A promoted precedent's row is refused, and the sweep says so (#994).

        Unreachable from a live sweep today: ``_load_existing`` reads only the
        capture id prefix, so a precedent is never a candidate's target. The
        test drives ``apply_supersessions`` directly, which is the contract a
        wider loader would meet. Un-fixed, the refusal read as
        ``supersede_target_missing`` and the successor was filed under
        ``stale_recheck``, the queue a later sweep re-judges.
        """
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        precedent_id = "precedent://learning/fixture-gateway"
        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put(precedent_id, "a promoted precedent", {"document_form": "precedent"})
        docs.put("new-doc", "successor", {"supersedes_doc_id": precedent_id})
        before = docs.get(precedent_id)
        report = CaptureReport(transcripts_root="/nowhere")

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes=precedent_id)],
            report,
            vector_store=None,
        )

        assert report.supersessions_failed == 1
        assert report.warnings == [
            {
                "kind": "supersede_target_protected",
                "old_doc_id": precedent_id,
                "new_doc_id": "new-doc",
            }
        ]
        # The precedent row is untouched, and the successor stops claiming it.
        assert docs.get(precedent_id) == before
        row = docs.get("new-doc")
        assert "supersedes_doc_id" not in row["metadata"]
        assert row["metadata"]["reconciliation"] == "target_protected"

    def test_missing_successor_does_not_stale_mark_anything(
        self, tmp_path: Path
    ) -> None:
        """The mirror image, and the reason the successor is checked first.

        If the write seam dropped the successor, stale-marking the target
        would point ``superseded_by`` at a document that does not exist — the
        same defect as #407, aimed the other way.
        """
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("old-doc", "target", {})
        report = CaptureReport(transcripts_root="/nowhere")

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("never-written", supersedes="old-doc")],
            report,
            vector_store=None,
        )

        assert report.supersessions_failed == 1
        assert report.warnings[0]["kind"] == "supersede_successor_missing"
        assert "lifecycle" not in (docs.get("old-doc")["metadata"] or {})

    def test_candidates_without_a_verdict_are_untouched(self, tmp_path: Path) -> None:
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        report = CaptureReport(transcripts_root="/nowhere")

        reconcile_pass.apply_supersessions(
            docs, [_candidate("plain-add")], report, vector_store=None
        )

        assert report.supersessions_failed == 0
        assert report.warnings == []


# ---------------------------------------------------------------------------
# Egress: a labelled stored capture is never shown to a judge that is not local
# ---------------------------------------------------------------------------


class TestAdjudicateEgress:
    def _labelled_seed(self, tmp_path: Path, *, local: bool = False) -> tuple[Any, str]:
        registry = _registry(tmp_path)
        registry.llm_route.side_effect = None
        registry.llm_route.return_value.local = local
        docs = registry.knowledge.document_store
        seed_id = _seed_one_memory(
            registry, tmp_path / "projects", tmp_path / "wm.json"
        )
        stored = docs.get(seed_id)
        docs.put(
            seed_id,
            stored["content"],
            {
                **stored["metadata"],
                "data_classification": {"sensitivity": "confidential"},
            },
        )
        return registry, seed_id

    def _adjudicate(
        self, registry: Any, seed_id: str, client: Any
    ) -> tuple[CaptureReport, CandidateMemory, list[CandidateMemory]]:
        content = registry.knowledge.document_store.get(seed_id)["content"]
        candidate = _candidate(
            "capture:claude-code:deadbeefdeadbeef",
            content=content.replace("boots", "starts"),
        )
        report = CaptureReport(transcripts_root="/nowhere")
        survivors = reconcile_pass.adjudicate(
            registry,
            [candidate],
            client=client,
            id_prefix="capture:claude-code:",
            report=report,
            dry_run=False,
        )
        return report, candidate, survivors

    def test_a_labelled_match_is_not_judged_and_is_counted(
        self, tmp_path: Path
    ) -> None:
        registry, seed_id = self._labelled_seed(tmp_path)
        client = FakeLLMClient([_SUPERSEDE])

        report, candidate, survivors = self._adjudicate(registry, seed_id, client)

        assert client.calls == []
        assert survivors == [candidate]
        assert candidate.supersedes_doc_id is None
        assert report.candidates_skipped_egress_withheld == 1
        assert report.candidates_reconciled_supersede == 0
        assert report.to_payload()["candidates_skipped_egress_withheld"] == 1

    def test_a_route_declared_local_judges_the_labelled_match(
        self, tmp_path: Path
    ) -> None:
        registry, seed_id = self._labelled_seed(tmp_path, local=True)
        client = FakeLLMClient([_SUPERSEDE])

        report, candidate, _survivors = self._adjudicate(registry, seed_id, client)

        assert len(client.calls) == 1
        assert report.candidates_skipped_egress_withheld == 0
        assert candidate.supersedes_doc_id == seed_id

    @pytest.mark.parametrize("local", [False, True])
    def test_the_gate_reads_the_session_capture_route_not_another_consumers(
        self, tmp_path: Path, local: bool
    ) -> None:
        from tests.llm_routes import per_consumer_config, route_from
        from trellis.llm.routing import LLMConsumer

        registry, seed_id = self._labelled_seed(tmp_path)
        registry.llm_route.side_effect = route_from(
            per_consumer_config(LLMConsumer.SESSION_CAPTURE, local=local)
        )
        client = FakeLLMClient([_SUPERSEDE])

        report, _candidate, _survivors = self._adjudicate(registry, seed_id, client)

        assert len(client.calls) == (1 if local else 0)
        assert report.candidates_skipped_egress_withheld == (0 if local else 1)

    def test_an_unlabelled_match_is_judged_as_before(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        seed_id = _seed_one_memory(
            registry, tmp_path / "projects", tmp_path / "wm.json"
        )
        client = FakeLLMClient([_SUPERSEDE])

        report, candidate, _survivors = self._adjudicate(registry, seed_id, client)

        assert len(client.calls) == 1
        assert report.candidates_skipped_egress_withheld == 0
        assert candidate.supersedes_doc_id == seed_id


# ---------------------------------------------------------------------------
# Archived captures are never judged against (#1402)
# ---------------------------------------------------------------------------

_NOOP = '{"decision": "noop", "confidence": 0.9}'
_PREFIX = "capture:claude-code:"
# Invented near-duplicates. Against _NEW, _ARCHIVED_TEXT ranks first and
# _LIVE_TEXT second; none is byte-identical to another, so the exact-hash
# branch never answers for them.
_LIVE_TEXT = (
    "invented runbook note: the staging object bucket rotates its access "
    "keys every ninety days and the rotation job pages the storage rota"
)
_NEW = _LIVE_TEXT.replace("ninety days", "ninety-one days")
_ARCHIVED_TEXT = _NEW.replace("rota", "rota.")
_ARCHIVED_META = {"lifecycle": {"state": "archived"}}


class _JudgeSpy:
    """Stands in for ``judge_reconcile``; records each candidate it is shown."""

    def __init__(self, decision: str) -> None:
        self.decision = decision
        self.candidate_ids: list[str] = []

    def __call__(self, _client: Any, *, candidate: Any, **_kw: Any) -> Any:
        from trellis.mcp.reconcile import ReconcileDecision, ReconcileOutcome

        self.candidate_ids.append(candidate.doc_id)
        return ReconcileOutcome(
            decision=ReconcileDecision(self.decision),
            confidence=0.9,
            model_id="invented-judge",
        )


def _adjudicate_one(
    registry: Any, client: Any, content: str = _NEW
) -> tuple[CaptureReport, CandidateMemory, list[CandidateMemory]]:
    candidate = _candidate(f"{_PREFIX}feedfacefeedface", content=content)
    report = CaptureReport(transcripts_root="/nowhere")
    survivors = reconcile_pass.adjudicate(
        registry,
        [candidate],
        client=client,
        id_prefix=_PREFIX,
        report=report,
        dry_run=False,
    )
    return report, candidate, survivors


class TestArchivedCapturesAreNotJudged:
    def test_a_noop_verdict_cannot_drop_a_capture_for_an_archived_match(
        self, tmp_path: Path
    ) -> None:
        """The issue's shape: the only near-duplicate is archived."""
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        docs.put(f"{_PREFIX}0000000000000a01", _ARCHIVED_TEXT, _ARCHIVED_META)
        client = FakeLLMClient([_NOOP])

        report, candidate, survivors = _adjudicate_one(registry, client)

        assert client.calls == []
        assert survivors == [candidate]
        assert candidate.reconciliation == "add"
        assert report.candidates_reconciled_noop == 0

    @pytest.mark.parametrize("decision", ["noop", "supersede", "update", "add"])
    def test_no_verdict_names_an_archived_capture(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        decision: str,
    ) -> None:
        """The judge sees the live match behind an archived one, never it."""
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        archived_id = f"{_PREFIX}0000000000000a01"
        live_id = f"{_PREFIX}0000000000000b02"
        docs.put(archived_id, _ARCHIVED_TEXT, _ARCHIVED_META)
        docs.put(live_id, _LIVE_TEXT)
        spy = _JudgeSpy(decision)
        monkeypatch.setattr(reconcile_pass, "judge_reconcile", spy)

        _report, candidate, survivors = _adjudicate_one(registry, object())

        assert spy.candidate_ids == [live_id]
        assert archived_id not in (
            candidate.supersedes_doc_id,
            candidate.updates_doc_id,
        )
        assert survivors == ([] if decision == "noop" else [candidate])

    def test_a_deleted_capture_is_not_judged(self, tmp_path: Path) -> None:
        """A regression pin: a deleted row is not listed, so never loaded."""
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        gone = f"{_PREFIX}0000000000000c03"
        docs.put(gone, _LIVE_TEXT)
        assert docs.delete(gone)
        client = FakeLLMClient([_NOOP])

        _report, candidate, survivors = _adjudicate_one(registry, client)

        assert client.calls == []
        assert survivors == [candidate]

    def test_a_live_near_duplicate_is_still_judged(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        docs.put(f"{_PREFIX}0000000000000b02", _LIVE_TEXT)
        client = FakeLLMClient([_NOOP])

        report, _candidate, survivors = _adjudicate_one(registry, client)

        assert len(client.calls) == 1
        assert survivors == []
        assert report.candidates_reconciled_noop == 1


# ---------------------------------------------------------------------------
# A superseded capture is never re-pointed (#1411)
# ---------------------------------------------------------------------------

_OLD_ID = f"{_PREFIX}0000000000000d04"
_HOLDER_ID = f"{_PREFIX}0000000000000e05"


def _superseded_by(successor_id: str) -> dict[str, Any]:
    return {"lifecycle": {"state": "superseded", "superseded_by": successor_id}}


class TestSupersededCapturesAreNotJudged:
    """Option 1: the judge is shown only ``current`` captures."""

    def test_a_superseded_only_match_is_not_judged(self, tmp_path: Path) -> None:
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        docs.put(_OLD_ID, _ARCHIVED_TEXT, _superseded_by(_HOLDER_ID))
        client = FakeLLMClient([_SUPERSEDE])

        report, candidate, survivors = _adjudicate_one(registry, client)

        assert client.calls == []
        assert survivors == [candidate]
        assert candidate.reconciliation == "add"
        assert candidate.supersedes_doc_id is None
        assert report.candidates_reconciled_supersede == 0

    def test_the_judge_sees_the_current_match_behind_a_superseded_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        docs.put(_OLD_ID, _ARCHIVED_TEXT, _superseded_by(_HOLDER_ID))
        docs.put(_HOLDER_ID, _LIVE_TEXT)
        spy = _JudgeSpy("supersede")
        monkeypatch.setattr(reconcile_pass, "judge_reconcile", spy)

        _report, candidate, _survivors = _adjudicate_one(registry, object())

        assert spy.candidate_ids == [_HOLDER_ID]
        assert candidate.supersedes_doc_id == _HOLDER_ID


class TestApplySupersessionsNeverRepoints:
    """Option 2: ``apply_supersessions`` refuses to overwrite ``superseded_by``."""

    def test_a_target_held_by_another_successor_is_refused(
        self, tmp_path: Path
    ) -> None:
        from structlog.testing import capture_logs

        from tests.structlog_isolation import reset_structlog_global_state
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        reset_structlog_global_state()
        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("old-doc", "target", _superseded_by("holder-doc"))
        docs.put("holder-doc", "first successor", {"supersedes_doc_id": "old-doc"})
        docs.put("new-doc", "second successor", {"supersedes_doc_id": "old-doc"})
        before = docs.get("old-doc")
        report = CaptureReport(transcripts_root="/nowhere")

        with capture_logs() as logs:
            reconcile_pass.apply_supersessions(
                docs,
                [_candidate("new-doc", supersedes="old-doc")],
                report,
                vector_store=None,
            )

        assert docs.get("old-doc") == before
        assert report.supersessions_refused == 1
        assert report.supersessions_failed == 0
        assert report.warnings == [
            {
                "kind": "supersede_target_already_superseded",
                "old_doc_id": "old-doc",
                "new_doc_id": "new-doc",
                "existing_successor_id": "holder-doc",
            }
        ]
        assert [
            entry
            for entry in logs
            if entry["event"] == "supersede_target_already_superseded"
        ] == [
            {
                "event": "supersede_target_already_superseded",
                "log_level": "warning",
                "old_doc_id": "old-doc",
                "new_doc_id": "new-doc",
                "existing_successor_id": "holder-doc",
            }
        ]
        # The successor stops claiming a supersession that did not happen.
        row = docs.get("new-doc")
        assert "supersedes_doc_id" not in row["metadata"]
        assert row["metadata"]["reconciliation"] == "stale_recheck"
        assert docs.get("holder-doc")["metadata"] == {"supersedes_doc_id": "old-doc"}

    def test_reapplying_the_same_link_is_not_a_failure(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("old-doc", "target", _superseded_by("new-doc"))
        docs.put("new-doc", "successor", {"supersedes_doc_id": "old-doc"})
        puts = _count_puts(docs, monkeypatch)
        report = CaptureReport(transcripts_root="/nowhere")

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes="old-doc")],
            report,
            vector_store=None,
        )

        assert report.supersessions_failed == 0
        assert report.supersessions_refused == 0
        assert report.warnings == []
        assert puts == []
        assert docs.get("new-doc")["metadata"] == {"supersedes_doc_id": "old-doc"}

    @pytest.mark.parametrize(
        ("lifecycle", "state"),
        [
            ({"state": "archived"}, "archived"),
            ({"state": "deprecated"}, "deprecated"),
            ({"state": "superseded"}, "superseded"),  # no readable successor
        ],
    )
    def test_a_target_no_longer_current_is_refused_and_left_as_it_is(
        self, tmp_path: Path, lifecycle: dict[str, Any], state: str
    ) -> None:
        """Stamping would rewrite the lifecycle record and un-archive the row."""
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("old-doc", "target", {"lifecycle": lifecycle})
        docs.put("new-doc", "successor", {"supersedes_doc_id": "old-doc"})
        before = docs.get("old-doc")
        report = CaptureReport(transcripts_root="/nowhere")
        stamped: set[str] = set()

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes="old-doc")],
            report,
            vector_store=None,
            stamped=stamped,
        )

        assert docs.get("old-doc") == before
        assert stamped == set()
        assert report.supersessions_refused == 1
        assert report.supersessions_failed == 0
        assert report.warnings == [
            {
                "kind": "supersede_target_not_current",
                "old_doc_id": "old-doc",
                "new_doc_id": "new-doc",
                "target_state": state,
            }
        ]
        row = docs.get("new-doc")
        assert "supersedes_doc_id" not in row["metadata"]
        assert row["metadata"]["reconciliation"] == "stale_recheck"

    @pytest.mark.parametrize(
        ("target_id", "content", "lifecycle"),
        [
            pytest.param(
                "old-doc",
                "",
                {"state": "archived", "deprecation_reason": REDACTION_TOMBSTONE_REASON},
                id="redaction-tombstone",
            ),
            pytest.param(
                f"{PRECEDENT_ENTITY_ID_PREFIX}old",
                "precedent",
                {"state": "deprecated"},
                id="deprecated-precedent",
            ),
        ],
    )
    def test_a_protected_target_stays_a_protected_failure(
        self,
        tmp_path: Path,
        target_id: str,
        content: str,
        lifecycle: dict[str, Any],
    ) -> None:
        """A protected row is not a race, even when its state is not current.

        A tombstone reads ``archived``, so the not-current refusal would claim
        it and file the successor under ``stale_recheck``; it is the #994
        ``target_protected`` failure instead.
        """
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put(target_id, content, {"lifecycle": lifecycle})
        docs.put("new-doc", "successor", {"supersedes_doc_id": target_id})
        before = docs.get(target_id)
        report = CaptureReport(transcripts_root="/nowhere")
        stamped: set[str] = set()

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes=target_id)],
            report,
            vector_store=None,
            stamped=stamped,
        )

        assert docs.get(target_id) == before
        assert stamped == set()
        assert report.supersessions_failed == 1
        assert report.supersessions_refused == 0
        assert report.warnings == [
            {
                "kind": "supersede_target_protected",
                "old_doc_id": target_id,
                "new_doc_id": "new-doc",
            }
        ]
        row = docs.get("new-doc")
        assert "supersedes_doc_id" not in row["metadata"]
        assert row["metadata"]["reconciliation"] == "target_protected"

    def test_an_applied_stamp_is_recorded_for_the_sweep(self, tmp_path: Path) -> None:
        from trellis.stores.sqlite.document import SQLiteDocumentStore

        docs = SQLiteDocumentStore(tmp_path / "docs.db")
        docs.put("old-doc", "target")
        docs.put("new-doc", "successor", {"supersedes_doc_id": "old-doc"})
        report = CaptureReport(transcripts_root="/nowhere")
        stamped: set[str] = set()

        reconcile_pass.apply_supersessions(
            docs,
            [_candidate("new-doc", supersedes="old-doc")],
            report,
            vector_store=None,
            stamped=stamped,
        )

        assert stamped == {"old-doc"}
        assert declared_successor(docs.get("old-doc")["metadata"]) == "new-doc"
        assert report.supersessions_refused == report.supersessions_failed == 0


class TestTheSweepStartCarveOut:
    """Only a stamp this sweep applied keeps a superseded capture judged.

    ``hidden_doc_ids`` holds every id the sweep handed to the write seam,
    including a pre-sweep capture it re-put, so it cannot say who superseded
    a row; a non-empty one must not let any non-current row back in.
    """

    _OTHER_ID = f"{_PREFIX}0000000000000f06"

    def _judged(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        metadata: dict[str, Any],
        *,
        hidden: frozenset[str],
        swept: frozenset[str] = frozenset(),
    ) -> list[str]:
        registry = _registry(tmp_path)
        registry.knowledge.document_store.put(_OLD_ID, _ARCHIVED_TEXT, metadata)
        spy = _JudgeSpy("noop")
        monkeypatch.setattr(reconcile_pass, "judge_reconcile", spy)
        reconcile_pass.adjudicate(
            registry,
            [_candidate(f"{_PREFIX}feedfacefeedface", content=_NEW)],
            client=object(),
            id_prefix=_PREFIX,
            report=CaptureReport(transcripts_root="/nowhere"),
            dry_run=False,
            hidden_doc_ids=hidden,
            swept_superseded=swept,
        )
        return spy.candidate_ids

    def test_an_archived_row_stays_out_beside_a_non_empty_hidden_set(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judged = self._judged(
            tmp_path, monkeypatch, _ARCHIVED_META, hidden=frozenset({self._OTHER_ID})
        )
        assert judged == []

    def test_a_row_superseded_before_the_sweep_stays_out_though_its_successor_is_hidden(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """This sweep re-put the successor, which does not make it the stamper."""
        judged = self._judged(
            tmp_path,
            monkeypatch,
            _superseded_by(_HOLDER_ID),
            hidden=frozenset({_HOLDER_ID}),
        )
        assert judged == []

    def test_a_row_this_sweep_superseded_is_still_judged(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judged = self._judged(
            tmp_path,
            monkeypatch,
            _superseded_by(_HOLDER_ID),
            hidden=frozenset({_HOLDER_ID}),
            swept=frozenset({_OLD_ID}),
        )
        assert judged == [_OLD_ID]

    def test_a_row_this_sweep_superseded_and_someone_archived_stays_out(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        judged = self._judged(
            tmp_path,
            monkeypatch,
            _ARCHIVED_META,
            hidden=frozenset({_HOLDER_ID}),
            swept=frozenset({_OLD_ID}),
        )
        assert judged == []


class TestIssue1411EndToEnd:
    def test_a_supersede_verdict_leaves_the_old_capture_pointed_at_its_successor(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Old is superseded by B; a new capture C is judged SUPERSEDE.

        Against C, old ranks above B, so before #1411 the judge was shown old,
        and ``apply_supersessions`` re-pointed old from B to C and reported no
        failure. Now old stays pointed at B whichever guard answers: the
        loader keeps old from the judge (C supersedes B, the chain stays
        old -> B -> C), and if the judge were shown it anyway the apply step
        refuses and counts it. The test fails only with both guards removed;
        each guard has its own test above that fails without it.
        """
        registry = _registry(tmp_path)
        docs = registry.knowledge.document_store
        docs.put(_OLD_ID, _ARCHIVED_TEXT, _superseded_by(_HOLDER_ID))
        docs.put(_HOLDER_ID, _LIVE_TEXT, {"supersedes_doc_id": _OLD_ID})
        spy = _JudgeSpy("supersede")
        monkeypatch.setattr(reconcile_pass, "judge_reconcile", spy)

        report, candidate, survivors = _adjudicate_one(registry, object())
        assert survivors == [candidate]
        docs.put(
            candidate.doc_id,
            candidate.content,
            {"supersedes_doc_id": candidate.supersedes_doc_id},
        )
        reconcile_pass.apply_supersessions(docs, survivors, report, vector_store=None)

        old = docs.get(_OLD_ID)["metadata"]["lifecycle"]
        assert old == {"state": "superseded", "superseded_by": _HOLDER_ID}
        if spy.candidate_ids == [_HOLDER_ID]:
            holder = docs.get(_HOLDER_ID)["metadata"]["lifecycle"]
            assert holder["state"] == "superseded"
            assert holder["superseded_by"] == candidate.doc_id
            assert report.supersessions_refused == 0
        else:
            # Only reachable with the loader's filter gone: the apply guard
            # is then what keeps old pointed at B.
            assert spy.candidate_ids == [_OLD_ID]
            assert report.supersessions_refused == 1
            assert report.warnings[0]["existing_successor_id"] == _HOLDER_ID
        assert report.supersessions_failed == 0


# ---------------------------------------------------------------------------
# The judge's completion budget reaches the request (#1419)
# ---------------------------------------------------------------------------


class _BudgetRecordingClient(FakeLLMClient):
    """A ``FakeLLMClient`` that also records the ``max_tokens`` it was sent."""

    def __init__(self, responses: list[str]) -> None:
        super().__init__(responses)
        self.budgets: list[int] = []

    async def generate(self, *, max_tokens: int = 500, **kwargs: Any) -> Any:
        self.budgets.append(max_tokens)
        return await super().generate(max_tokens=max_tokens, **kwargs)


class TestAdjudicateCompletionBudget:
    @pytest.mark.parametrize(("raw", "sent"), [(None, 200), ("4321", 4321)])
    def test_the_budget_reaches_the_judge_request(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        raw: str | None,
        sent: int,
    ) -> None:
        if raw is None:
            monkeypatch.delenv("TRELLIS_RECONCILE_COMPLETION_TOKENS", raising=False)
        else:
            monkeypatch.setenv("TRELLIS_RECONCILE_COMPLETION_TOKENS", raw)
        registry = _registry(tmp_path)
        registry.knowledge.document_store.put(f"{_PREFIX}0000000000000f06", _LIVE_TEXT)
        client = _BudgetRecordingClient([_NOOP])

        _adjudicate_one(registry, client)

        assert client.budgets == [sent]
