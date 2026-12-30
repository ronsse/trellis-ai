"""Capture checkpoints: a sweep keeps its progress as it goes.

The write, the supersessions, the training pairs and the watermark save run
every ``checkpoint_every`` judged sessions rather than once after the last, so a
sweep that dies, or whose store refuses a record, keeps what it had finished.
All tests are synchronous for the reason ``test_capture`` gives.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import trellis.ingest_corpus.sync as sync_module
from trellis.core.document_write import put_document
from trellis.retrieve.lifecycle import declared_successor
from trellis.retrieve.pack_builder import PackBuilder
from trellis.retrieve.strategies import KeywordSearch
from trellis.schemas.classification import Lifecycle
from trellis.stores.base.event_log import EventType
from trellis_workers.session_capture import capture, reconcile_pass
from trellis_workers.session_capture.capture import run_capture
from trellis_workers.session_capture.watermark import WatermarkStore

from .conftest import (
    FakeLLMClient,
    assistant_turn,
    candidates_json,
    good_candidate,
    tool_result_turn,
    user_turn,
    write_transcript,
)

_SESSIONS = tuple(f"sess-ck-{i:04d}" for i in range(4))


def _registry(tmp_path: Path) -> MagicMock:
    from trellis.stores.sqlite.document import SQLiteDocumentStore
    from trellis.stores.sqlite.event_log import SQLiteEventLog
    from trellis.stores.sqlite.vector import SQLiteVectorStore

    reg = MagicMock()
    reg.knowledge.document_store = SQLiteDocumentStore(tmp_path / "docs.db")
    reg.knowledge.vector_store = SQLiteVectorStore(tmp_path / "vectors.db")
    reg.operational.event_log = SQLiteEventLog(tmp_path / "events.db")
    return reg


def _session(root: Path, session_id: str, project: str = "proj") -> Path:
    """A capture-mandatory (has_error) transcript."""
    path = root / project / f"{session_id}.jsonl"
    write_transcript(
        path,
        [
            user_turn("run the deploy", session_id),
            assistant_turn("running the migration", "Bash", session_id),
            tool_result_turn(is_error=True, session_id=session_id),
        ],
    )
    return path


def _sessions(root: Path, count: int = len(_SESSIONS)) -> list[Path]:
    return [_session(root, session_id) for session_id in _SESSIONS[:count]]


def _candidate(n: int) -> dict:
    return good_candidate(title=f"Widget deploy needs flag {n}")


def _replies(count: int) -> list[str]:
    return [candidates_json(_candidate(n)) for n in range(count)]


def _stored(registry: MagicMock) -> list[dict]:
    docs = registry.knowledge.document_store.list_documents(limit=1000)
    return [d for d in docs if d["doc_id"].startswith("capture:claude-code:")]


def _documents(registry: MagicMock) -> list[tuple]:
    """Every stored row, metadata and lifecycle included, as comparable values."""
    docs = registry.knowledge.document_store.list_documents(limit=1000)
    return sorted(
        (
            d["doc_id"],
            d["content"],
            d.get("content_hash"),
            json.dumps(d["metadata"], sort_keys=True, default=str),
        )
        for d in docs
    )


def _stored_sessions(registry: MagicMock) -> list[str]:
    return sorted(d["metadata"]["session_id"] for d in _stored(registry))


def _cursors(wm: Path, paths: list[Path]) -> list[bool]:
    """Whether the watermark on disk covers each path."""
    store = WatermarkStore(wm)
    return [store.is_unchanged(path) for path in paths]


def _sweep_events(registry: MagicMock) -> list[dict]:
    events = registry.operational.event_log.get_events(
        event_type=EventType.CAPTURE_SWEEP_COMPLETED, limit=20
    )
    return [event.payload for event in events]


#: A second memory, unrelated to ``_candidate(n)`` so no reconcile judge is asked.
_OTHER = good_candidate(
    title="Billing cron drops rows",
    memory=(
        "The zebra billing cron drops rows whenever the ledger snapshot lags "
        "behind the nightly export, so rerun the export first."
    ),
)


def _distillation_decisions(registry: MagicMock) -> list[str]:
    """Every training-pair decision emitted so far, sorted."""
    events = registry.operational.event_log.get_events(
        event_type=EventType.MEMORY_OP_JUDGED, limit=200
    )
    return sorted(
        e.payload["decision"]
        for e in events
        if e.payload.get("op_type") == "distillation"
    )


class _Killed(BaseException):
    """Stands in for the process going away, which no ``except Exception`` sees."""


class _DiesOnCall(FakeLLMClient):
    def __init__(self, responses: list[str], die_at: int) -> None:
        super().__init__(responses)
        self._die_at = die_at

    async def generate(self, **kwargs):  # type: ignore[no-untyped-def]
        if len(self.calls) + 1 == self._die_at:
            raise _Killed
        return await super().generate(**kwargs)


class _SyncSpy:
    """Records every ``SyncRecord`` the sweep hands the write seam, in order."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.passes: list[list[tuple]] = []
        real = capture.sync_records

        def spy(registry, records, **kwargs):  # type: ignore[no-untyped-def]
            records = list(records)
            self.passes.append(
                [
                    (r.doc_id, r.source_key, r.content, r.handler_metadata)
                    for r in records
                ]
            )
            return real(registry, records, **kwargs)

        monkeypatch.setattr(capture, "sync_records", spy)

    @property
    def records(self) -> list[tuple]:
        return [record for one_pass in self.passes for record in one_pass]


class TestKeepsProgress:
    def test_a_killed_sweep_keeps_the_sessions_it_checkpointed(
        self, tmp_path: Path
    ) -> None:
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        paths = _sessions(root)

        # Killed in the 4th judge call: sessions 0 and 1 had been checkpointed,
        # session 2 was judged and paid for but was not yet written.
        with pytest.raises(_Killed):
            run_capture(
                registry,
                transcripts_root=root,
                watermark_path=wm,
                llm_client=_DiesOnCall(_replies(4), die_at=4),
                checkpoint_every=2,
            )

        assert _stored_sessions(registry) == list(_SESSIONS[:2])
        assert _cursors(wm, paths) == [True, True, False, False]

        # The next sweep judges the two that are left, and only those.
        client = FakeLLMClient(_replies(4)[2:])
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=client,
            checkpoint_every=2,
        )
        assert len(client.calls) == 2
        assert report.sessions_skipped_watermark == 2
        assert _stored_sessions(registry) == list(_SESSIONS)

    def test_a_cursor_is_saved_only_after_its_records(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """At every save, each session in the file already has its memory stored."""
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        paths = _sessions(root)
        seen: list[tuple[int, int]] = []
        real_save = WatermarkStore.save

        def save(self: WatermarkStore) -> None:
            real_save(self)
            cursors = json.loads(wm.read_text())["cursors"]
            seen.append((len(cursors), len(_stored(registry))))

        monkeypatch.setattr(WatermarkStore, "save", save)

        run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(_replies(4)),
            checkpoint_every=1,
        )

        assert seen[:4] == [(1, 1), (2, 2), (3, 3), (4, 4)]
        assert all(_cursors(wm, paths))

    def test_checkpoints_fall_every_n_judged_sessions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        root = tmp_path / "projects"
        _sessions(root)
        spy = _SyncSpy(monkeypatch)

        run_capture(
            registry,
            transcripts_root=root,
            watermark_path=tmp_path / "wm.json",
            llm_client=FakeLLMClient(_replies(4)),
            checkpoint_every=3,
        )

        assert [len(one_pass) for one_pass in spy.passes] == [3, 1]

    def test_checkpoint_every_must_be_positive(self, tmp_path: Path) -> None:
        with pytest.raises(ValueError, match="checkpoint_every"):
            run_capture(
                _registry(tmp_path),
                transcripts_root=tmp_path / "projects",
                watermark_path=tmp_path / "wm.json",
                llm_client=FakeLLMClient([]),
                checkpoint_every=0,
            )

    def test_a_dry_run_writes_one_pass_whatever_the_cadence(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        _sessions(root)
        spy = _SyncSpy(monkeypatch)

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(_replies(4)),
            dry_run=True,
            checkpoint_every=1,
        )

        assert [len(one_pass) for one_pass in spy.passes] == [4]
        assert report.sessions_with_memory == 4
        assert _stored(registry) == []
        assert not wm.exists()


class TestStoreFault:
    @staticmethod
    def _fail_on(monkeypatch: pytest.MonkeyPatch, marker: str) -> None:
        real = sync_module.put_document

        def flaky(doc_store, vector_store, doc_id, content, *args, **kwargs):  # type: ignore[no-untyped-def]
            if marker in content:
                msg = "transient store error"
                raise RuntimeError(msg)
            return real(doc_store, vector_store, doc_id, content, *args, **kwargs)

        monkeypatch.setattr(sync_module, "put_document", flaky)

    def test_one_failed_record_leaves_the_other_sessions_written(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        paths = _sessions(root, 3)
        self._fail_on(monkeypatch, "flag 1")

        # The default cadence: all three sessions share one write pass.
        client = FakeLLMClient(_replies(3))
        report = run_capture(
            registry, transcripts_root=root, watermark_path=wm, llm_client=client
        )

        assert _stored_sessions(registry) == [_SESSIONS[0], _SESSIONS[2]]
        assert _cursors(wm, paths) == [True, False, True]
        assert report.sessions_errored == 1
        assert report.memories_written == 2
        assert report.sessions_with_memory == 2
        assert [w for w in report.warnings if w["kind"] == "session_error"] == [
            {
                "kind": "session_error",
                "session_id": _SESSIONS[1],
                "error_class": "RuntimeError",
            }
        ]

        # The sweep event still fires, and it reports the error.
        (event,) = _sweep_events(registry)
        assert event["sessions_errored"] == 1
        assert event["warning_kinds"]["session_error"] == 1

        # The retry judges the failed session and nothing else.
        monkeypatch.undo()
        retry = FakeLLMClient(_replies(3)[1:2])
        report = run_capture(
            registry, transcripts_root=root, watermark_path=wm, llm_client=retry
        )
        assert len(retry.calls) == 1
        assert report.sessions_errored == 0
        assert _stored_sessions(registry) == list(_SESSIONS[:3])

    @pytest.mark.parametrize(
        ("reconcile", "expected"),
        [(False, ["discard", "keep", "keep"]), (True, ["discard", "keep"])],
        ids=["reconcile_off", "reconcile_on"],
    )
    def test_a_failed_session_emits_no_pairs_and_its_retry_emits_each_once(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        reconcile: bool,
        expected: list[str],
    ) -> None:
        """A half-written session has no watermark, so its pairs wait for the retry.

        Run 1 lands one of two memories and emits nothing. The retry judges the
        session afresh; with reconcile off the landed memory is skipped as
        unchanged but still paired, and it is paired once, not once per run.
        With reconcile on the landed memory is dropped as an exact duplicate, so
        it is never paired: the cost of a session that fails part way, bounded
        by that one session.
        """
        if reconcile:
            monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        (path,) = _sessions(root, 1)
        unworthy = good_candidate(
            durable=False,
            title="Ran the test suite once",
            memory=(
                "Ran the full test suite and it passed, which is what always "
                "happens and tells a future session nothing it could act on."
            ),
        )
        reply = candidates_json(_candidate(0), unworthy, _OTHER)
        self._fail_on(monkeypatch, "zebra")

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([reply]),
        )

        assert report.sessions_errored == 1
        assert _cursors(wm, [path]) == [False]
        assert len(_stored(registry)) == 1
        assert _distillation_decisions(registry) == []

        monkeypatch.undo()
        if reconcile:
            monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([reply]),
        )
        assert report.sessions_errored == 0
        assert _cursors(wm, [path]) == [True]
        assert len(_stored(registry)) == 2
        assert _distillation_decisions(registry) == expected

    def test_a_write_seam_that_raises_errors_the_batch_and_the_sweep_ends(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        paths = _sessions(root, 3)

        def refuse(*args, **kwargs):  # type: ignore[no-untyped-def]
            msg = "store down"
            raise OSError(msg)

        monkeypatch.setattr(capture, "sync_records", refuse)

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(_replies(3)),
            checkpoint_every=2,
        )

        assert report.sessions_errored == 3
        assert _cursors(wm, paths) == [False, False, False]
        (event,) = _sweep_events(registry)
        assert event["sessions_errored"] == 3

    def test_a_failure_after_the_write_leaves_the_batch_to_be_retried(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        paths = _sessions(root, 2)

        def refuse(*args, **kwargs):  # type: ignore[no-untyped-def]
            msg = "event log down"
            raise OSError(msg)

        monkeypatch.setattr(capture, "_emit_training_pairs", refuse)

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(_replies(2)),
        )

        assert report.sessions_errored == 2
        assert len(_stored(registry)) == 2
        assert _cursors(wm, paths) == [False, False]
        assert len(_sweep_events(registry)) == 1


class TestNulInAReply:
    def test_a_nul_in_the_judge_reply_never_reaches_the_store(
        self, tmp_path: Path
    ) -> None:
        registry = _registry(tmp_path)
        root = tmp_path / "projects"
        _sessions(root, 1)
        candidate = good_candidate()
        candidate["memory"] += " nul\x00here"

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=tmp_path / "wm.json",
            llm_client=FakeLLMClient([candidates_json(candidate)]),
        )

        (doc,) = _stored(registry)
        assert report.memories_written == 1
        assert "\x00" not in doc["content"]
        assert "nulhere" in doc["content"]
        assert not any("\x00" in str(value) for value in doc["metadata"].values())


# ---------------------------------------------------------------------------
# A clean run is the same run, whatever the cadence
# ---------------------------------------------------------------------------

_NEAR_MEMORY = good_candidate()["memory"].replace("boots", "starts")


def _clean_scenario() -> list[str]:
    """Five judged sessions, built to cross every checkpoint boundary.

    Session 1's memory is a near-duplicate of session 0's, session 2's is
    identical to it, session 3 adds a memory and a judge refusal, and session 4
    yields nothing. Each reconciliation and each warning the single-pass sweep
    produced between these sessions is therefore one a checkpoint could change.
    """
    unworthy = good_candidate(
        durable=False,
        title="Ran the test suite once",
        memory=(
            "Ran the full test suite and it passed, which is what always "
            "happens and tells a future session nothing it could act on."
        ),
    )
    return [
        candidates_json(good_candidate()),
        candidates_json(good_candidate(memory=_NEAR_MEMORY)),
        candidates_json(good_candidate()),
        candidates_json(_candidate(3), unworthy),
        candidates_json(),
    ]


def _run_arm(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch, every: int
) -> tuple[list[tuple], dict, list[dict], list[str], FakeLLMClient]:
    arm = tmp_path / name
    arm.mkdir()
    registry = _registry(arm)
    root = arm / "projects"
    spy = _SyncSpy(monkeypatch)
    sessions = tuple(f"sess-id-{i:04d}" for i in range(5))
    for session_id in sessions:
        _session(root, session_id)
    client = FakeLLMClient(_clean_scenario())
    report = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=arm / "wm.json",
        llm_client=client,
        checkpoint_every=every,
    )
    payload = report.to_payload()
    payload.pop("transcripts_root")
    stored = _documents(registry)
    judged = sorted(
        json.dumps(e.payload, sort_keys=True)
        for e in registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED, limit=100
        )
    )
    return spy.records, payload, stored, judged, client


@pytest.mark.parametrize(
    "reconcile", [False, True], ids=["reconcile_off", "reconcile_on"]
)
@pytest.mark.parametrize("every", [1, 2, 4])
def test_a_clean_run_writes_the_same_records_in_the_same_order_at_any_cadence(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    reconcile: bool,
    every: int,
) -> None:
    if reconcile:
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    once = _run_arm(tmp_path, "once", monkeypatch, every=100)
    cadence = _run_arm(tmp_path, f"every{every}", monkeypatch, every=every)

    records_once, payload_once, stored_once, judged_once, client_once = once
    records_n, payload_n, stored_n, judged_n, client_n = cadence

    assert len(records_once) == 4  # sessions 0-3 write one each; 4 has none
    assert records_n == records_once  # content, order, metadata, source keys
    assert stored_n == stored_once
    assert payload_n == payload_once  # counts and every warning, near-duplicates too
    assert judged_n == judged_once
    assert len(client_n.calls) == len(client_once.calls)
    assert any(w["kind"] == "near_duplicate" for w in payload_once["warnings"])


def test_a_checkpoint_does_not_show_a_later_session_the_sweeps_own_memories(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With reconcile on, session 1 must not be judged against session 0's memory.

    A sweep that writes once at its end never lets one session's adjudication
    see another's candidate; a checkpoint writes session 0 first, so without the
    hidden ids session 1 would be reconciled against it, a model call and a
    verdict the single pass never made.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    registry = _registry(tmp_path)
    root = tmp_path / "projects"
    _sessions(root, 2)
    client = FakeLLMClient(
        [
            candidates_json(good_candidate()),
            candidates_json(good_candidate(memory=_NEAR_MEMORY)),
            '{"decision": "noop", "confidence": 0.9}',
        ]
    )

    report = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=tmp_path / "wm.json",
        llm_client=client,
        checkpoint_every=1,
    )

    assert len(client.calls) == 2  # two distillations, no reconcile judge
    assert report.candidates_reconciled_noop == 0
    assert report.memories_written == 2
    assert len(_stored(registry)) == 2


# ---------------------------------------------------------------------------
# A stored parent is not a landed record
# ---------------------------------------------------------------------------


def _big_candidate() -> dict:
    """A memory long enough to be stored as a parent with chunk documents."""
    paragraph = "The frobnicator migration must run first because the probe fails. "
    return good_candidate(memory="\n\n".join([paragraph * 20] * 12))


def _chunk_rows(registry: MagicMock) -> list[dict]:
    docs = registry.knowledge.document_store.list_documents(limit=1000)
    return [d for d in docs if "#chunk-" in d["doc_id"]]


def _fail_chunks(patch: pytest.MonkeyPatch) -> None:
    real = sync_module.put_document

    def flaky(doc_store, vector_store, doc_id, content, *args, **kwargs):  # type: ignore[no-untyped-def]
        if "#chunk-" in doc_id:
            msg = "transient store error"
            raise RuntimeError(msg)
        return real(doc_store, vector_store, doc_id, content, *args, **kwargs)

    patch.setattr(sync_module, "put_document", flaky)


@pytest.mark.parametrize(
    "reconcile", [False, True], ids=["reconcile_off", "reconcile_on"]
)
def test_a_record_whose_chunk_fails_is_written_again_by_the_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconcile: bool
) -> None:
    """A parent stored without its chunks must not read as landed to the retry.

    Run 1 dies on a chunk write, after the parent is stored. The retry finds the
    parent's chunk rows missing, so neither the write's same-hash skip nor
    reconcile's exact-duplicate drop applies; it stores the whole record, in
    either reconcile mode, and only then watermarks the session.
    """
    if reconcile:
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    registry = _registry(tmp_path)
    root, wm = tmp_path / "projects", tmp_path / "wm.json"
    (path,) = _sessions(root, 1)
    reply = candidates_json(_big_candidate())

    with monkeypatch.context() as patch:
        _fail_chunks(patch)
        first = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([reply]),
        )

    assert first.sessions_errored == 1
    assert _cursors(wm, [path]) == [False]
    assert len(_stored(registry)) == 1  # the parent, with no chunk behind it
    assert _chunk_rows(registry) == []

    second = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=wm,
        llm_client=FakeLLMClient([reply]),
    )

    assert second.sessions_errored == 0
    assert second.memories_written == 1
    assert second.candidates_reconciled_noop == 0
    assert _cursors(wm, [path]) == [True]
    (parent,) = [d for d in _stored(registry) if "#chunk-" not in d["doc_id"]]
    assert parent["metadata"]["chunk_count"] == len(_chunk_rows(registry)) >= 2
    stored_events = registry.operational.event_log.get_events(
        event_type=EventType.MEMORY_STORED, limit=10
    )
    assert len(stored_events) == 1


@pytest.mark.parametrize(
    "reconcile", [False, True], ids=["reconcile_off", "reconcile_on"]
)
def test_a_record_with_all_its_chunks_is_still_dropped_as_a_duplicate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reconcile: bool
) -> None:
    """The check does not turn every re-judged chunked memory into a rewrite."""
    if reconcile:
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    registry = _registry(tmp_path)
    root, wm = tmp_path / "projects", tmp_path / "wm.json"
    _sessions(root, 1)
    reply = candidates_json(_big_candidate())
    run_capture(
        registry,
        transcripts_root=root,
        watermark_path=wm,
        llm_client=FakeLLMClient([reply]),
    )
    rows = _documents(registry)

    wm.unlink()  # a reset cursor judges the session again
    second = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=wm,
        llm_client=FakeLLMClient([reply]),
    )

    assert second.memories_written == 0
    assert (
        second.candidates_reconciled_noop,
        second.memories_skipped_unchanged,
    ) == ((1, 0) if reconcile else (0, 1))
    assert _documents(registry) == rows
    stored = registry.operational.event_log.get_events(
        event_type=EventType.MEMORY_STORED, limit=10
    )
    assert len(stored) == 1


# ---------------------------------------------------------------------------
# Supersessions survive a fault, and a retry repairs one that was lost
# ---------------------------------------------------------------------------

_SUPERSEDE = '{"decision": "supersede", "confidence": 0.9}'
_UPDATE = '{"decision": "update", "confidence": 0.9}'
_NOOP = '{"decision": "noop", "confidence": 0.9}'


def _seed(registry: MagicMock, doc_id: str, memory: str) -> None:
    """A capture stored before the sweep, as an earlier sweep would have left it."""
    put_document(
        registry.knowledge.document_store,
        registry.knowledge.vector_store,
        doc_id,
        (
            "# Widget deploy needs the migrate flag first\n\n"
            f"{memory}\n\n**Signal:** failure\n"
            "**Evidence:** deploy/playbook.yml step order; observed boot-probe error\n"
            "**Source:** Claude Code session `old`\n"
        ),
        {"session_id": "old"},
        preserve_updated_at=False,
    )


def _superseded_by(registry: MagicMock, doc_id: str) -> str | None:
    doc = registry.knowledge.document_store.get(doc_id)
    return declared_successor(doc["metadata"])


def _doc_of_session(registry: MagicMock, session_id: str) -> dict:
    (doc,) = [
        d for d in _stored(registry) if d["metadata"].get("session_id") == session_id
    ]
    return doc


class TestSupersessionIsRepaired:
    _OLD = "capture:claude-code:old-y"

    def _setup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> tuple[MagicMock, Path, Path, list[Path]]:
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        _seed(registry, self._OLD, _NEAR_MEMORY)
        paths = [_session(root, "sess-a"), _session(root, "sess-b")]
        return registry, root, wm, paths

    @staticmethod
    def _refuse(monkeypatch: pytest.MonkeyPatch, exc: type[BaseException]) -> None:
        def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
            msg = "store blip"
            raise exc(msg)

        monkeypatch.setattr(reconcile_pass, "mark_document_superseded", boom)

    def test_a_raise_keeps_the_pairs_and_the_retry_applies_the_supersession(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry, root, wm, paths = self._setup(tmp_path, monkeypatch)
        replies = [
            candidates_json(good_candidate()),
            _SUPERSEDE,
            candidates_json(_OTHER),
        ]
        with monkeypatch.context() as patch:
            self._refuse(patch, RuntimeError)
            first = run_capture(
                registry,
                transcripts_root=root,
                watermark_path=wm,
                llm_client=FakeLLMClient(list(replies)),
            )

        # Only the session that held the supersession is left for the retry.
        assert first.sessions_errored == 1
        assert _cursors(wm, paths) == [False, True]
        assert _superseded_by(registry, self._OLD) is None
        # The raise did not take the batch's training pairs down with it.
        assert _distillation_decisions(registry) == ["keep", "keep"]

        retry = FakeLLMClient([replies[0]])
        second = run_capture(
            registry, transcripts_root=root, watermark_path=wm, llm_client=retry
        )

        assert len(retry.calls) == 1  # no reconcile judge: an exact duplicate
        assert second.sessions_errored == 0
        assert second.candidates_reconciled_noop == 1
        assert _cursors(wm, paths) == [True, True]
        successor = _doc_of_session(registry, "sess-a")
        assert _superseded_by(registry, self._OLD) == successor["doc_id"]
        # Still two pairs: the retry's duplicate is dropped, not paired again.
        assert _distillation_decisions(registry) == ["keep", "keep"]

    def test_a_kill_loses_the_batchs_pairs_but_the_retry_applies_the_supersession(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry, root, wm, paths = self._setup(tmp_path, monkeypatch)
        replies = [
            candidates_json(good_candidate()),
            _SUPERSEDE,
            candidates_json(_OTHER),
        ]
        with monkeypatch.context() as patch:
            self._refuse(patch, _Killed)
            with pytest.raises(_Killed):
                run_capture(
                    registry,
                    transcripts_root=root,
                    watermark_path=wm,
                    llm_client=FakeLLMClient(list(replies)),
                )

        assert _cursors(wm, paths) == [False, False]
        assert _superseded_by(registry, self._OLD) is None

        second = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([replies[0], replies[2]]),
        )

        assert second.sessions_errored == 0
        assert second.candidates_reconciled_noop == 2
        assert _cursors(wm, paths) == [True, True]
        successor = _doc_of_session(registry, "sess-a")
        assert _superseded_by(registry, self._OLD) == successor["doc_id"]
        # The documented limit: the killed batch's keep pairs are not recovered.
        assert _distillation_decisions(registry) == []

    def test_a_repair_that_is_already_applied_changes_nothing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry, root, wm, _paths = self._setup(tmp_path, monkeypatch)
        run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(
                [candidates_json(good_candidate()), _SUPERSEDE, candidates_json(_OTHER)]
            ),
        )
        before = registry.knowledge.document_store.get(self._OLD)
        assert _superseded_by(registry, self._OLD) is not None

        # Re-judge both sessions in full (a watermark reset; a touch alone is
        # no new material and is no longer judged): every candidate is an
        # exact duplicate.
        calls: list[tuple] = []
        real = reconcile_pass.mark_document_superseded

        def spy(*args, **kwargs):  # type: ignore[no-untyped-def]
            calls.append((args, kwargs))
            return real(*args, **kwargs)

        monkeypatch.setattr(reconcile_pass, "mark_document_superseded", spy)
        second = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm.with_name("wm-reset.json"),
            llm_client=FakeLLMClient(
                [candidates_json(good_candidate()), candidates_json(_OTHER)]
            ),
        )

        assert second.candidates_reconciled_noop == 2
        assert calls == []
        assert registry.knowledge.document_store.get(self._OLD) == before

    def test_a_landed_candidate_of_a_failed_session_still_gets_its_supersession(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Run 1, before any retry: the stale-mark is not left for the repair."""
        registry, root, wm, paths = self._setup(tmp_path, monkeypatch)
        TestStoreFault._fail_on(monkeypatch, "zebra")

        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient(
                [
                    candidates_json(good_candidate(), _OTHER),
                    _SUPERSEDE,
                    candidates_json(_candidate(7)),
                ]
            ),
        )

        assert report.sessions_errored == 1
        assert _cursors(wm, paths) == [False, True]
        successor = _doc_of_session(registry, "sess-a")
        assert _superseded_by(registry, self._OLD) == successor["doc_id"]


# ---------------------------------------------------------------------------
# A clean run is the same run with documents already in the store
# ---------------------------------------------------------------------------


def _store_arm(
    tmp_path: Path, name: str, monkeypatch: pytest.MonkeyPatch, every: int
) -> dict:
    arm = tmp_path / name
    arm.mkdir()
    registry = _registry(arm)
    root = arm / "projects"
    _seed(registry, "capture:claude-code:old-y1", _NEAR_MEMORY)
    _seed(
        registry, "capture:claude-code:old-y2", _NEAR_MEMORY.replace("first", "before")
    )
    for index in range(5):
        _session(root, f"sess-st-{index}")
    spy = _SyncSpy(monkeypatch)
    replies = []
    for verdict in (_SUPERSEDE, _SUPERSEDE, _UPDATE, _NOOP, _SUPERSEDE):
        replies += [candidates_json(good_candidate()), verdict]
    client = FakeLLMClient(replies)
    report = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=arm / "wm.json",
        llm_client=client,
        checkpoint_every=every,
    )
    payload = report.to_payload()
    payload.pop("transcripts_root")
    return {
        "records": spy.records,
        "report": payload,
        "documents": _documents(registry),
        "prompts": [repr(call) for call in client.calls],
        "events": sorted(
            json.dumps(e.payload, sort_keys=True)
            for e in registry.operational.event_log.get_events(
                event_type=EventType.MEMORY_OP_JUDGED, limit=200
            )
        ),
    }


@pytest.mark.parametrize("every", [1, 2])
def test_supersessions_against_stored_documents_are_the_same_at_any_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, every: int
) -> None:
    """Each batch's supersessions land in the one place a single pass put them."""
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    once = _store_arm(tmp_path, "once", monkeypatch, every=100)
    cadence = _store_arm(tmp_path, f"every{every}", monkeypatch, every=every)

    assert once["report"]["candidates_reconciled_supersede"] == 3
    # All three claims name old-y1. The first holds it, and the other two are
    # refused rather than re-pointing it (#1411), at every cadence: a capture
    # this sweep superseded is still judged after a checkpoint, as in one pass.
    # A refusal is an ordinary outcome, so it is not counted as a failure.
    assert once["report"]["supersessions_refused"] == 2
    assert once["report"]["supersessions_failed"] == 0
    refused = [
        w
        for w in once["report"]["warnings"]
        if w["kind"] == "supersede_target_already_superseded"
    ]
    assert len({w["existing_successor_id"] for w in refused}) == 1
    old = [d for d in once["documents"] if d[0].endswith(("old-y1", "old-y2"))]
    assert any('"state": "superseded"' in d[3] for d in old)
    # A refusal is raised where its batch's supersessions are applied, so it
    # lands at the checkpoint that applies it: the same warnings, in batch order.
    for arm in (once, cadence):
        arm["report"]["warnings"] = _split_refusals(arm["report"]["warnings"])
    for key in once:
        assert cadence[key] == once[key], key


def test_a_capture_superseded_before_the_sweep_stays_unjudged_at_any_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successor the sweep re-puts does not make its target this sweep's.

    An earlier sweep stored a chunked capture B and stamped O superseded by B;
    one of B's chunk rows then went missing. Session a re-captures B, so B is
    rewritten and joins the ids handed to the write seam. Session b's memory
    is a near-duplicate of O. O was superseded before the sweep began, so no
    cadence shows it to the judge: session b's memory is a plain ADD whether
    B was flushed at a checkpoint before it or not.
    """
    from trellis.classify.dedup.minhash import MinHashIndex

    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    old_id = "capture:claude-code:old-o"
    reply_a = candidates_json(good_candidate(memory=_varied_memory(1)))
    memory_b = _varied_memory(2)
    reply_b = candidates_json(good_candidate(memory=memory_b))
    arms = {}
    for name, every in (("once", 100), ("each", 1)):
        arm = tmp_path / name
        arm.mkdir()
        registry = _registry(arm)
        docs = registry.knowledge.document_store
        root, wm = arm / "projects", arm / "wm.json"
        (path_a,) = _sessions(root, 1)
        with monkeypatch.context() as patch:
            _fail_chunks(patch)
            first = run_capture(
                registry,
                transcripts_root=root,
                watermark_path=wm,
                llm_client=FakeLLMClient([reply_a]),
            )
        assert first.sessions_errored == 1
        (parent,) = _stored(registry)
        assert _chunk_rows(registry) == []
        _seed(registry, old_id, _varied_memory(2, drop_every=40))
        stamped = docs.get(old_id)
        docs.put(
            old_id,
            stamped["content"],
            {
                **stamped["metadata"],
                "lifecycle": {
                    "state": "superseded",
                    "superseded_by": parent["doc_id"],
                },
            },
        )
        # The canary: without it the test could pass by never matching O.
        index = MinHashIndex()
        index.add(old_id, docs.get(old_id)["content"])
        similarity = dict(index.query(memory_b)).get(old_id, 0.0)
        assert 0.5 < similarity < reconcile_pass._NEAR_CEILING
        _session(root, _SESSIONS[1])
        client = FakeLLMClient([reply_a, reply_b, _NOOP])
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=client,
            checkpoint_every=every,
        )
        payload = report.to_payload()
        payload.pop("transcripts_root")
        arms[name] = (len(client.calls), payload, _documents(registry))
        assert _cursors(wm, [path_a]) == [True]

    assert arms["once"][0] == 2  # the two distillations; no reconcile judge
    assert arms["once"][1]["memories_written"] == 2
    assert arms["once"][1]["candidates_reconciled_noop"] == 0
    assert arms["each"] == arms["once"]


def _split_refusals(warnings: list[dict]) -> tuple[list[dict], list[str]]:
    """Set the supersession warnings apart, in a fixed order.

    They are raised after each checkpoint's write, so where they fall among
    the other warnings depends on the cadence; which ones are raised must not.
    """

    def is_supersede(w: dict) -> bool:
        return str(w["kind"]).startswith("supersede_")

    return (
        [w for w in warnings if not is_supersede(w)],
        sorted(json.dumps(w, sort_keys=True) for w in warnings if is_supersede(w)),
    )


def test_two_transcripts_with_one_session_id_are_the_same_run_at_any_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The one way a later session can render exactly an earlier one's memory.

    Two transcripts sharing a session id and a reply produce one document id and
    one text. The single pass adjudicates both against the store as it was and
    writes the second as unchanged; a checkpoint must not instead drop it as an
    exact duplicate of the first, which is what the hidden ids prevent.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    arms = {}
    for name, every in (("once", 100), ("each", 1)):
        arm = tmp_path / name
        arm.mkdir()
        registry = _registry(arm)
        root = arm / "projects"
        _session(root, "sess-twin", project="proj-one")
        _session(root, "sess-twin", project="proj-two")
        spy = _SyncSpy(monkeypatch)
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=arm / "wm.json",
            llm_client=FakeLLMClient([candidates_json(good_candidate())] * 2),
            checkpoint_every=every,
        )
        payload = report.to_payload()
        payload.pop("transcripts_root")
        arms[name] = (
            len(spy.records),
            payload,
            _documents(registry),
            _distillation_decisions(registry),
        )

    assert arms["once"][0] == 2
    assert arms["once"][1]["candidates_reconciled_noop"] == 0
    assert arms["once"][3] == ["keep", "keep"]
    assert arms["each"] == arms["once"]


class TestRepairLeavesATargetAlone:
    """The repair stamps a supersession; it must not undo what an operator did."""

    _OLD = "capture:claude-code:old-y"

    def _first(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        refuse: bool = False,
    ) -> tuple[MagicMock, Path, Path, Path]:
        """A sweep whose capture supersedes the seeded memory, or fails to."""
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        _seed(registry, self._OLD, _NEAR_MEMORY)
        path = _session(root, "sess-a")
        replies = [candidates_json(good_candidate()), _SUPERSEDE]
        with monkeypatch.context() as patch:
            if refuse:

                def boom(*args, **kwargs):  # type: ignore[no-untyped-def]
                    msg = "store blip"
                    raise RuntimeError(msg)

                patch.setattr(reconcile_pass, "mark_document_superseded", boom)
            run_capture(
                registry,
                transcripts_root=root,
                watermark_path=wm,
                llm_client=FakeLLMClient(list(replies)),
            )
        return registry, root, wm, path

    @staticmethod
    def _set_lifecycle(registry: MagicMock, doc_id: str, record: dict) -> None:
        docs = registry.knowledge.document_store
        doc = docs.get(doc_id)
        put_document(
            docs,
            registry.knowledge.vector_store,
            doc_id,
            doc["content"],
            {**doc["metadata"], "lifecycle": record},
            preserve_updated_at=True,
        )

    @staticmethod
    def _resweep(registry, root, wm, *, dry_run=False):  # type: ignore[no-untyped-def]
        wm.unlink(missing_ok=True)  # a reset cursor judges the session again
        return run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            dry_run=dry_run,
            llm_client=FakeLLMClient([candidates_json(good_candidate())]),
        )

    @staticmethod
    def _pack(registry: MagicMock, query: str) -> list[str]:
        docs = registry.knowledge.document_store
        builder = PackBuilder(strategies=[KeywordSearch(docs)], document_store=docs)
        return [i.item_id for i in builder.build(query, clearance="restricted").items]

    def test_repair_does_not_unarchive_an_archived_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry, root, wm, _ = self._first(tmp_path, monkeypatch)
        self._set_lifecycle(
            registry,
            self._OLD,
            {"state": "archived", "deprecation_reason": "operator retired it"},
        )
        self._resweep(registry, root, wm)
        stored = registry.knowledge.document_store.get(self._OLD)
        assert stored["metadata"]["lifecycle"]["state"] == "archived"

    def test_archived_target_does_not_return_to_a_pack(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The query matches only the target, so its successor withholds nothing."""
        registry, root, wm, _ = self._first(tmp_path, monkeypatch)
        archived = Lifecycle(state="archived", deprecation_reason="retention")
        self._set_lifecycle(registry, self._OLD, archived.model_dump(mode="json"))
        assert self._OLD not in self._pack(registry, "starts")

        self._resweep(registry, root, wm)

        assert self._OLD not in self._pack(registry, "starts")

    def test_a_target_deleted_after_a_good_supersession_is_a_counted_refusal(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A landed claimant's deleted target is a counted refusal, nothing more.

        Not a failure, and not a claim to strip: the row keeps it, as before
        #1457, which added only the count and the warning.
        """
        registry, root, wm, _ = self._first(tmp_path, monkeypatch)
        doc = _doc_of_session(registry, "sess-a")
        assert doc["metadata"]["supersedes_doc_id"] == self._OLD
        registry.knowledge.document_store.delete(self._OLD)

        report = self._resweep(registry, root, wm)

        after = registry.knowledge.document_store.get(doc["doc_id"])["metadata"]
        assert report.supersessions_failed == 0
        assert report.supersessions_refused == 1
        refusals = [w for w in report.warnings if "supersede" in str(w.get("kind"))]
        assert [(w["kind"], w["target_state"]) for w in refusals] == [
            ("supersede_target_not_current", "deleted")
        ]
        assert after["supersedes_doc_id"] == self._OLD
        assert after["reconciliation"] == "supersede"
        assert registry.knowledge.document_store.get(self._OLD) is None

    def test_dry_run_stamps_nothing_then_live_repairs_and_keeps_the_clock(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry, root, wm, path = self._first(tmp_path, monkeypatch, refuse=True)
        docs = registry.knowledge.document_store
        before = docs.get(self._OLD)
        assert _superseded_by(registry, self._OLD) is None
        raw = wm.read_bytes() if wm.exists() else None

        dry = run_capture(
            registry,
            transcripts_root=tmp_path / "projects",
            watermark_path=wm,
            dry_run=True,
            llm_client=FakeLLMClient([candidates_json(good_candidate())]),
        )

        assert dry.candidates_reconciled_noop == 1
        assert docs.get(self._OLD) == before
        assert (wm.read_bytes() if wm.exists() else None) == raw

        run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=FakeLLMClient([candidates_json(good_candidate())]),
        )

        after = docs.get(self._OLD)
        assert (
            _superseded_by(registry, self._OLD)
            == (_doc_of_session(registry, "sess-a")["doc_id"])
        )
        assert after["updated_at"] == before["updated_at"]
        assert _cursors(wm, [path]) == [True]


# ---------------------------------------------------------------------------
# An unlanded record keeps the verdict it was stored with
# ---------------------------------------------------------------------------


def _varied_memory(seed: int, *, drop_every: int = 0) -> str:
    """A chunked memory whose shingles are distinct, so near-duplicates match.

    :func:`_big_candidate` repeats one paragraph, which gives MinHash almost
    nothing to compare. ``drop_every`` removes words, for the near-duplicate.
    """
    rng = random.Random(seed)  # noqa: S311 - a fixture, not a secret
    words = [f"w{rng.randrange(100_000)}" for _ in range(1900)]
    if drop_every:
        words = [w for i, w in enumerate(words) if i % drop_every]
    return "\n\n".join(" ".join(words[i : i + 150]) for i in range(0, len(words), 150))


class TestAnUnlandedRecordKeepsItsVerdict:
    """The retry of a half-written record is not judged again.

    Run 1 stores the parent and dies before its chunks. Its record already
    carries the verdict that run reached; a second judgement of the same record
    can only contradict it, and the contradictions both lose something.
    """

    _NEIGHBOUR = "capture:claude-code:old-near"

    def _half_written(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        *,
        replies: list[str],
        seed_before: bool,
    ) -> tuple[MagicMock, Path, Path, Path]:
        monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
        registry = _registry(tmp_path)
        root, wm = tmp_path / "projects", tmp_path / "wm.json"
        (path,) = _sessions(root, 1)
        if seed_before:
            _seed(registry, self._NEIGHBOUR, _varied_memory(1, drop_every=40))
        with monkeypatch.context() as patch:
            _fail_chunks(patch)
            first = run_capture(
                registry,
                transcripts_root=root,
                watermark_path=wm,
                llm_client=FakeLLMClient(replies),
            )
        assert first.sessions_errored == 1
        assert _cursors(wm, [path]) == [False]
        assert _chunk_rows(registry) == []
        return registry, root, wm, path

    @classmethod
    def _parent_of_the_capture(cls, registry: MagicMock) -> dict[str, Any]:
        (parent,) = [
            d
            for d in _stored(registry)
            if d["doc_id"] != cls._NEIGHBOUR and "#chunk-" not in d["doc_id"]
        ]
        return parent

    @classmethod
    def _assert_the_neighbour_is_a_near_duplicate(cls, registry: MagicMock) -> None:
        """The canary: without it the tests below could pass by never judging."""
        from trellis.classify.dedup.minhash import MinHashIndex

        docs = registry.knowledge.document_store
        index = MinHashIndex()
        index.add(cls._NEIGHBOUR, docs.get(cls._NEIGHBOUR)["content"])
        parent = cls._parent_of_the_capture(registry)
        hits = dict(index.query(docs.get(parent["doc_id"])["content"]))
        assert hits.get(cls._NEIGHBOUR, 0.0) > 0.5
        assert hits[cls._NEIGHBOUR] < reconcile_pass._NEAR_CEILING

    def test_a_judge_that_says_noop_cannot_drop_a_record_whose_chunks_are_missing(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reply = candidates_json(good_candidate(memory=_varied_memory(1)))
        registry, root, wm, path = self._half_written(
            tmp_path, monkeypatch, replies=[reply], seed_before=False
        )
        # The neighbour arrives between the runs, so this run would judge.
        _seed(registry, self._NEIGHBOUR, _varied_memory(1, drop_every=40))
        self._assert_the_neighbour_is_a_near_duplicate(registry)

        retry = FakeLLMClient([reply, _NOOP])
        second = run_capture(
            registry, transcripts_root=root, watermark_path=wm, llm_client=retry
        )

        assert len(retry.calls) == 1  # the distillation; no reconcile judge
        assert second.sessions_errored == 0
        assert second.candidates_reconciled_noop == 0
        assert second.memories_written == 1
        assert _cursors(wm, [path]) == [True]
        parent = self._parent_of_the_capture(registry)
        assert parent["metadata"]["chunk_count"] == len(_chunk_rows(registry)) >= 2

    def test_a_retry_that_cannot_judge_keeps_the_supersession_the_first_run_claimed(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        reply = candidates_json(good_candidate(memory=_varied_memory(1)))
        registry, root, wm, path = self._half_written(
            tmp_path, monkeypatch, replies=[reply, _SUPERSEDE], seed_before=True
        )
        self._assert_the_neighbour_is_a_near_duplicate(registry)
        parent = self._parent_of_the_capture(registry)
        # What run 1 left: a claim on the stored row, and an unmarked target.
        assert parent["metadata"]["supersedes_doc_id"] == self._NEIGHBOUR
        assert parent["metadata"]["reconciliation"] == "supersede"
        assert _superseded_by(registry, self._NEIGHBOUR) is None

        # The model is unreachable, which reconcile reads as "add, skipped".
        retry = FakeLLMClient([reply])
        second = run_capture(
            registry, transcripts_root=root, watermark_path=wm, llm_client=retry
        )

        assert len(retry.calls) == 1
        assert second.sessions_errored == 0
        assert _cursors(wm, [path]) == [True]
        stored = registry.knowledge.document_store.get(parent["doc_id"])
        assert stored["metadata"]["reconciliation"] == "supersede"
        assert stored["metadata"]["supersedes_doc_id"] == self._NEIGHBOUR
        assert _superseded_by(registry, self._NEIGHBOUR) == parent["doc_id"]
        assert stored["metadata"]["chunk_count"] == len(_chunk_rows(registry)) >= 2

    # -- the bypass stamps a target only while it still reads as current ------

    def _retry_with_the_target_changed(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        change: Any,
        *,
        dry_run: bool = False,
    ) -> tuple[MagicMock, dict[str, Any], Any]:
        """Run 1 half-writes a superseding capture; *change* then edits the target.

        Returns the registry, the stored parent, and the retry's report.
        """
        reply = candidates_json(good_candidate(memory=_varied_memory(1)))
        registry, root, wm, _ = self._half_written(
            tmp_path, monkeypatch, replies=[reply, _SUPERSEDE], seed_before=True
        )
        parent = self._parent_of_the_capture(registry)
        assert parent["metadata"]["supersedes_doc_id"] == self._NEIGHBOUR
        assert _superseded_by(registry, self._NEIGHBOUR) is None
        change(registry)
        retry = FakeLLMClient([reply])
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=wm,
            llm_client=retry,
            dry_run=dry_run,
        )
        assert len(retry.calls) == 1  # the bypass: no reconcile judge
        return registry, parent, report

    def test_a_dry_run_counts_no_declined_claim(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A dry run applies no supersession, so it counts no decline (#1457)."""

        def retire(registry: MagicMock) -> None:
            record = Lifecycle(state="archived", deprecation_reason="retired")
            TestRepairLeavesATargetAlone._set_lifecycle(
                registry, self._NEIGHBOUR, record.model_dump(mode="json")
            )

        registry, parent, report = self._retry_with_the_target_changed(
            tmp_path, monkeypatch, retire, dry_run=True
        )

        assert (report.supersessions_refused, report.supersessions_failed) == (0, 0)
        assert not [w for w in report.warnings if "supersede" in str(w["kind"])]
        stored = registry.knowledge.document_store.get(parent["doc_id"])["metadata"]
        assert stored["supersedes_doc_id"] == self._NEIGHBOUR

    @pytest.mark.parametrize("state", ["archived", "deprecated"])
    def test_the_bypass_does_not_restamp_a_retired_target(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, state: str
    ) -> None:
        def retire(registry: MagicMock) -> None:
            record = Lifecycle(state=state, deprecation_reason="retired")  # type: ignore[arg-type]
            TestRepairLeavesATargetAlone._set_lifecycle(
                registry, self._NEIGHBOUR, record.model_dump(mode="json")
            )
            if state == "archived":
                # The canary: the query reaches the target, and only the state
                # withholds it (a deprecated one is still served).
                assert self._NEIGHBOUR not in TestRepairLeavesATargetAlone._pack(
                    registry, "old"
                )

        registry, parent, report = self._retry_with_the_target_changed(
            tmp_path, monkeypatch, retire
        )

        target = registry.knowledge.document_store.get(self._NEIGHBOUR)
        assert target["metadata"]["lifecycle"]["state"] == state
        assert _superseded_by(registry, self._NEIGHBOUR) is None
        if state == "archived":
            assert self._NEIGHBOUR not in TestRepairLeavesATargetAlone._pack(
                registry, "old"
            )
        assert report.supersessions_failed == 0
        # The decline is counted (#1457); the row keeps the claim it was
        # stored with, as it did before.
        assert report.supersessions_refused == 1
        kinds = [w["kind"] for w in report.warnings if "supersede" in str(w["kind"])]
        assert kinds == ["supersede_target_not_current"]
        stored = registry.knowledge.document_store.get(parent["doc_id"])["metadata"]
        assert stored["supersedes_doc_id"] == self._NEIGHBOUR
        assert stored["reconciliation"] == "supersede"
        assert stored["chunk_count"] == len(_chunk_rows(registry)) >= 2

    def test_the_bypass_keeps_the_successor_a_target_already_has(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        third = "capture:claude-code:third"

        def resupersede(registry: MagicMock) -> None:
            _seed(registry, third, "A third memory, unrelated to the others.")
            record = Lifecycle(state="superseded", superseded_by=third)
            TestRepairLeavesATargetAlone._set_lifecycle(
                registry, self._NEIGHBOUR, record.model_dump(mode="json")
            )

        registry, _, report = self._retry_with_the_target_changed(
            tmp_path, monkeypatch, resupersede
        )

        assert _superseded_by(registry, self._NEIGHBOUR) == third
        assert report.supersessions_failed == 0
        # The claim is still dropped before the stamp is tried (keeping it
        # whenever the target names *any* successor would reach
        # apply_supersessions and withdraw it there), and now counted (#1457).
        assert report.supersessions_refused == 1
        refusals = [w for w in report.warnings if "supersede" in str(w.get("kind"))]
        assert [(w["kind"], w["existing_successor_id"]) for w in refusals] == [
            ("supersede_target_already_superseded", third)
        ]

    def test_the_bypass_counts_a_refusal_for_a_target_deleted_since(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The claim on a target gone at adjudication is counted, and kept.

        A refusal with ``target_state: "deleted"``, as for a landed claimant
        (#1457): not a failure, so not the red line. The row keeps its claim,
        as before.
        """
        registry, parent, report = self._retry_with_the_target_changed(
            tmp_path,
            monkeypatch,
            lambda registry: registry.knowledge.document_store.delete(self._NEIGHBOUR),
        )

        assert report.supersessions_failed == 0
        assert report.supersessions_refused == 1
        refusals = [w for w in report.warnings if "supersede" in str(w["kind"])]
        assert [(w["kind"], w["target_state"]) for w in refusals] == [
            ("supersede_target_not_current", "deleted")
        ]
        stored = registry.knowledge.document_store.get(parent["doc_id"])["metadata"]
        assert stored["supersedes_doc_id"] == self._NEIGHBOUR
        assert stored["reconciliation"] == "supersede"
        assert registry.knowledge.document_store.get(self._NEIGHBOUR) is None
        assert stored["chunk_count"] == len(_chunk_rows(registry)) >= 2

    def test_the_bypass_still_stamps_a_target_that_reads_as_current(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard narrows the stamp; it must not switch it off."""
        registry, parent, report = self._retry_with_the_target_changed(
            tmp_path, monkeypatch, lambda registry: None
        )

        assert _superseded_by(registry, self._NEIGHBOUR) == parent["doc_id"]
        assert report.supersessions_failed == 0


# ---------------------------------------------------------------------------
# A capture the sweep only put again is not one it created (#1417)
# ---------------------------------------------------------------------------


def _family_memory(letters: str, seed: int, *, respell_every: int = 0) -> str:
    """A chunked memory spelled only from *letters*, for near-duplicates by family.

    Character shingles of two memories over disjoint alphabets never meet, so
    a memory is a near-duplicate of its own family and of nothing else.
    ``respell_every`` replaces every n-th word, which keeps it below the
    identity ceiling.
    """
    rng = random.Random(seed)  # noqa: S311 - a fixture, not a secret
    respell = random.Random(seed + 1000)  # noqa: S311 - a fixture, not a secret
    words = ["".join(rng.choice(letters) for _ in range(6)) for _ in range(1900)]
    if respell_every:
        for i in range(0, len(words), respell_every):
            words[i] = "".join(respell.choice(letters) for _ in range(6))
    return "\n\n".join(" ".join(words[i : i + 150]) for i in range(0, len(words), 150))


class _Judged:
    """Wraps ``judge_reconcile``; records which stored capture each call shows."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.shown: list[str] = []
        real = reconcile_pass.judge_reconcile

        def spy(client, *, candidate, **kwargs):  # type: ignore[no-untyped-def]
            self.shown.append(candidate.doc_id)
            return real(client, candidate=candidate, **kwargs)

        monkeypatch.setattr(reconcile_pass, "judge_reconcile", spy)


def _leave_unlanded(registry: MagicMock, arm: Path, reply: str) -> dict:
    """An earlier sweep stored session 0's parent row and died before its chunks."""
    with pytest.MonkeyPatch.context() as patch:
        _fail_chunks(patch)
        first = run_capture(
            registry,
            transcripts_root=arm / "earlier",
            watermark_path=arm / "earlier-wm.json",
            llm_client=FakeLLMClient([reply]),
        )
    assert first.sessions_errored == 1
    (parent,) = _stored(registry)
    assert _chunk_rows(registry) == []
    return parent


def test_a_capture_the_sweep_re_put_is_judged_at_any_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Session a re-puts R, stored before the sweep; session b is a near-duplicate.

    A single pass shows session b's memory to the judge against R, which was
    current when the sweep began. A checkpoint after session a must not hide R
    from session b: R is a capture the sweep put again, not one it created.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    reply_a = candidates_json(good_candidate(memory=_family_memory("abcdefgh", 1)))
    reply_b = candidates_json(
        good_candidate(memory=_family_memory("abcdefgh", 1, respell_every=3))
    )
    arms = {}
    for name, every in (("once", 100), ("each", 1)):
        arm = tmp_path / name
        arm.mkdir()
        registry = _registry(arm)
        _session(arm / "earlier", _SESSIONS[0])
        parent = _leave_unlanded(registry, arm, reply_a)
        root = arm / "projects"
        _sessions(root, 2)
        client = FakeLLMClient([reply_a, reply_b, _NOOP])
        with monkeypatch.context() as patch:
            judged, spy = _Judged(patch), _SyncSpy(patch)
            report = run_capture(
                registry,
                transcripts_root=root,
                watermark_path=arm / "wm.json",
                llm_client=client,
                checkpoint_every=every,
            )
        payload = report.to_payload()
        payload.pop("transcripts_root")
        arms[name] = (
            judged.shown,
            len(client.calls),
            [record[0] for record in spy.records],
            payload,
            _documents(registry),
        )

    # The single pass: b is judged against R and dropped as a no-op.
    assert arms["once"][0] == [parent["doc_id"]]
    assert arms["once"][1] == 3
    assert arms["once"][2] == [parent["doc_id"]]
    assert arms["once"][3]["candidates_reconciled_noop"] == 1
    assert arms["each"] == arms["once"]


class _RoutedClient(FakeLLMClient):
    """Answers by what a prompt is about, so a skipped call cannot shift the rest.

    A distillation is answered by the transcript's key, a reconcile verdict by
    the family of the NEW memory it shows.
    """

    def __init__(self, replies: dict[str, str], verdicts: dict[str, str]) -> None:
        super().__init__([])
        self._replies, self._verdicts = replies, verdicts

    async def generate(self, *, messages, **_kwargs):  # type: ignore[no-untyped-def]
        from trellis.llm.types import LLMResponse

        self.calls.append(messages)
        text = "\n".join(str(getattr(m, "content", m)) for m in messages)
        if "EXISTING memory" in text:
            new = text.split("NEW memory:", 1)[1].split("EXISTING memory", 1)[0]
            (verdict,) = [v for tag, v in self._verdicts.items() if tag in new]
            return LLMResponse(content=verdict, model="fake-local")
        (reply,) = [r for key, r in self._replies.items() if key in text]
        return LLMResponse(content=reply, model="fake-local")


#: Session id and reply of each transcript. ``a2`` is ``a`` under another
#: project: one session id and one reply, so one document id (``R``); ``e2``
#: is ``e`` the same way (``X``, a capture this sweep creates).
_FAMILY_R, _FAMILY_T, _FAMILY_X = "abcdefgh", "nopqrstu", "ijklmvwx"
_PROPERTY_SESSIONS = {
    "a": ("sess-pr-a", "rfam", _family_memory(_FAMILY_R, 1)),
    "a2": ("sess-pr-a", "rfam", _family_memory(_FAMILY_R, 1)),
    "b": ("sess-pr-b", "rfam", _family_memory(_FAMILY_R, 1, respell_every=3)),
    "c": ("sess-pr-c", "tfam", _family_memory(_FAMILY_T, 3, respell_every=3)),
    "d": ("sess-pr-d", "tfam", _family_memory(_FAMILY_T, 3, respell_every=2)),
    "e": ("sess-pr-e", "xfam", _family_memory(_FAMILY_X, 7)),
    "e2": ("sess-pr-e", "xfam", _family_memory(_FAMILY_X, 7)),
    "f": ("sess-pr-f", "xfam", _family_memory(_FAMILY_X, 7, respell_every=3)),
}
_PROPERTY_VERDICTS = {"rfam": _NOOP, "tfam": _SUPERSEDE, "xfam": _NOOP}


def _property_reply(key: str) -> str:
    _session_id, tag, memory = _PROPERTY_SESSIONS[key]
    return candidates_json(
        good_candidate(title=f"Widget deploy needs the {tag} step", memory=memory)
    )


def _keyed_session(path: Path, session_id: str, key: str) -> None:
    write_transcript(
        path,
        [
            user_turn(f"run the deploy for [transcript {key}]", session_id),
            assistant_turn("running the migration", "Bash", session_id),
            tool_result_turn(is_error=True, session_id=session_id),
        ],
    )


def _sweep_property_sessions(
    registry: MagicMock,
    arm: Path,
    monkeypatch: pytest.MonkeyPatch,
    order: tuple[str, ...],
    every: int,
) -> dict[str, Any]:
    """Sweep the sessions *order* names at *every*; record what it did."""
    replies = {
        f"[transcript {key}]": _property_reply(key) for key in _PROPERTY_SESSIONS
    }
    root = arm / "projects"
    for rank, key in enumerate(order):
        session_id = _PROPERTY_SESSIONS[key][0]
        _keyed_session(root / f"p{rank}-{key}" / f"{session_id}.jsonl", session_id, key)
    client = _RoutedClient(replies, _PROPERTY_VERDICTS)
    with monkeypatch.context() as patch:
        judged, spy = _Judged(patch), _SyncSpy(patch)
        report = run_capture(
            registry,
            transcripts_root=root,
            watermark_path=arm / "wm.json",
            llm_client=client,
            checkpoint_every=every,
        )
    payload = report.to_payload()
    payload.pop("transcripts_root")
    payload["warnings"] = _split_refusals(payload["warnings"])
    docs = registry.knowledge.document_store
    return {
        "shown": judged.shown,
        "calls": len(client.calls),
        # Each written record with the supersession it claims.
        "written": [
            (record[0], record[3].get("supersedes_doc_id")) for record in spy.records
        ],
        "stamps": {
            d["doc_id"]: (
                d["metadata"].get("lifecycle"),
                declared_successor(d["metadata"]),
            )
            for d in docs.list_documents(limit=1000)
        },
        "report": payload,
        "documents": _documents(registry),
    }


def _assert_same_at_every_cadence(arms: dict[int, dict[str, Any]]) -> None:
    once = arms[100]
    for every, got in arms.items():
        for key in once:
            assert got[key] == once[key], (every, key)


def _property_arm(
    arm: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...], every: int
) -> dict[str, Any]:
    """Store R (unlanded) and T, then sweep *order* at *every*.

    R is a capture an earlier sweep left without its chunks; session ``a``
    (and its twin ``a2``) re-put it, and ``b`` is a near-duplicate of it that
    the judge calls a no-op. T is a current capture; ``c`` and ``d`` are each
    a near-duplicate of it that the judge calls a supersession, so whichever
    comes second is judged against a capture this sweep superseded (#1414)
    and refused. ``e`` (and its twin ``e2``) create X, and ``f`` is a
    near-duplicate of X that a single pass never judges against it.
    """
    arm.mkdir()
    registry = _registry(arm)
    session_a = _PROPERTY_SESSIONS["a"][0]
    _keyed_session(arm / "earlier" / "proj" / f"{session_a}.jsonl", session_a, "a")
    r_row = _leave_unlanded(registry, arm, _property_reply("a"))
    t_id = "capture:claude-code:old-t"
    _seed(registry, t_id, _family_memory(_FAMILY_T, 3))
    got = _sweep_property_sessions(registry, arm, monkeypatch, order, every)
    return {"r_id": r_row["doc_id"], "t_id": t_id, **got}


_PROPERTY_ORDERS = (
    ("a", "b", "c", "d", "a2"),
    ("b", "a", "d", "c", "a2"),
    ("a2", "c", "a", "b", "d"),
    ("c", "a", "a2", "d", "b"),
)


@pytest.mark.parametrize(
    "order", _PROPERTY_ORDERS, ids=["-".join(o) for o in _PROPERTY_ORDERS]
)
def test_the_judged_set_is_the_same_at_every_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...]
) -> None:
    """Written ids, supersession stamps and judge calls do not depend on the cadence.

    Both carve-outs are pinned together: a pre-sweep capture the sweep re-put
    stays judged (#1417), and so does a capture this sweep superseded (#1414),
    while a capture the sweep created stays hidden.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    arms = {
        every: _property_arm(tmp_path / f"every{every}", monkeypatch, order, every)
        for every in (100, 2, 1)
    }
    once = arms[100]
    r_id, t_id = once["r_id"], once["t_id"]

    # The single pass this property is measured against: b is judged against R
    # and dropped; c and d are both judged against T, and the second claim is
    # refused, so T keeps the first successor.
    assert sorted(once["shown"]) == sorted([r_id, t_id, t_id])
    assert once["calls"] == len(order) + 3
    assert once["report"]["candidates_reconciled_noop"] == 1
    assert once["report"]["candidates_reconciled_supersede"] == 2
    assert once["report"]["supersessions_refused"] == 1
    written_ids = [doc_id for doc_id, _claim in once["written"]]
    assert written_ids.count(r_id) == 2  # a and its twin, never dropped
    assert len(written_ids) == 4  # R twice, c and d
    successor = once["stamps"][t_id][1]
    assert (successor, t_id) in once["written"]
    _assert_same_at_every_cadence(arms)


_CREATED_ORDERS = (("e", "e2", "f"), ("e", "a", "e2", "b", "f"))


@pytest.mark.parametrize(
    "order", _CREATED_ORDERS, ids=["-".join(o) for o in _CREATED_ORDERS]
)
def test_a_capture_the_sweep_created_stays_hidden_when_put_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...]
) -> None:
    """An id is filed the first time it is handed over, not each time.

    ``e`` creates X; its twin ``e2`` hands X over again at a later checkpoint,
    when X is stored. X is still this sweep's own, so ``f``, its
    near-duplicate, is never judged against it, as in a single pass.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    arms = {
        every: _property_arm(tmp_path / f"every{every}", monkeypatch, order, every)
        for every in (100, 2, 1)
    }
    x_id = arms[100]["written"][0][0]
    for every, got in arms.items():
        assert x_id not in got["shown"], every
        assert [doc_id for doc_id, _ in got["written"]].count(x_id) == 2, every
    _assert_same_at_every_cadence(arms)


def test_a_written_id_is_filed_once_by_its_first_read() -> None:
    """The store is read once per id; a later hand-over does not re-file it.

    X is absent when first handed over (created) and stored when handed over
    again: it stays created only, never both. R is stored at its first
    hand-over (re-put) and stays re-put only.
    """
    stored: set[str] = {"capture:claude-code:r"}
    reads: list[str] = []

    class _Store:
        def get(self, doc_id: str) -> dict | None:
            reads.append(doc_id)
            return {"doc_id": doc_id} if doc_id in stored else None

    registry = MagicMock()
    registry.knowledge.document_store = _Store()
    writes = capture._SweepWrites()

    def handed_over(*doc_ids: str) -> list[MagicMock]:
        return [MagicMock(doc_id=doc_id) for doc_id in doc_ids]

    capture._sort_written_ids(
        registry, handed_over("capture:claude-code:x", "capture:claude-code:r"), writes
    )
    stored.add("capture:claude-code:x")  # the first checkpoint wrote it
    capture._sort_written_ids(
        registry, handed_over("capture:claude-code:x", "capture:claude-code:r"), writes
    )
    assert writes.created_doc_ids == {"capture:claude-code:x"}
    assert writes.reput_doc_ids == {"capture:claude-code:r"}
    assert sorted(reads) == ["capture:claude-code:r", "capture:claude-code:x"]


def test_an_unreadable_written_id_is_filed_as_created(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A read that raises while filing an id hides it, as every id was before.

    Filing it as re-put instead would show ``f`` the capture ``e`` created.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")

    class _Unreadable:
        def get(self, doc_id: str) -> None:
            msg = f"store read failed for {doc_id}"
            raise RuntimeError(msg)

    real_sort = capture._sort_written_ids

    def sort_without_reads(registry, records, writes):  # type: ignore[no-untyped-def]
        blind = MagicMock()
        blind.knowledge.document_store = _Unreadable()
        real_sort(blind, records, writes)

    monkeypatch.setattr(capture, "_sort_written_ids", sort_without_reads)
    got = _property_arm(tmp_path / "every1", monkeypatch, ("e", "f"), 1)
    assert got["shown"] == []
    assert len(got["written"]) == 2  # X and f, both stored


def _leave_unlanded_with_supersede(
    registry: MagicMock, arm: Path, target_id: str
) -> dict:
    """Store R unlanded, its stored verdict a supersession of *target_id*.

    The earlier sweep wrote R's parent and died before its chunks and before
    stamping the target, which is still current.
    """
    session_a = _PROPERTY_SESSIONS["a"][0]
    _keyed_session(arm / "earlier" / "proj" / f"{session_a}.jsonl", session_a, "a")
    with pytest.MonkeyPatch.context() as patch:
        _fail_chunks(patch)
        first = run_capture(
            registry,
            transcripts_root=arm / "earlier",
            watermark_path=arm / "earlier-wm.json",
            llm_client=FakeLLMClient([_property_reply("a"), _SUPERSEDE]),
        )
    assert first.sessions_errored == 1
    (parent,) = [d for d in _stored(registry) if d["doc_id"] != target_id]
    assert parent["metadata"]["supersedes_doc_id"] == target_id
    target = registry.knowledge.document_store.get(target_id)
    assert declared_successor(target["metadata"]) is None
    return parent


_TWIN_ORDERS = (("a", "a2"), ("a", "b", "a2"), ("a", "a2", "b"))


@pytest.mark.parametrize("order", _TWIN_ORDERS, ids=["-".join(o) for o in _TWIN_ORDERS])
def test_a_twin_of_a_re_put_capture_keeps_its_stored_supersession(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...]
) -> None:
    """Both twins carry R's stored claim on its target at every cadence.

    Once a checkpoint has stamped the target with R as its successor, the
    target is no longer current, but it names R: the twin keeps the claim, and
    applying it again is the same link, as in a single pass.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    target_id = "capture:claude-code:old-r-target"
    arms = {}
    for every in (100, 2, 1):
        arm = tmp_path / f"every{every}"
        arm.mkdir()
        registry = _registry(arm)
        # In R's family, so the earlier judge was shown it beside R.
        _seed(registry, target_id, _family_memory(_FAMILY_R, 1, respell_every=2))
        r_id = _leave_unlanded_with_supersede(registry, arm, target_id)["doc_id"]
        arms[every] = _sweep_property_sessions(registry, arm, monkeypatch, order, every)
    once = arms[100]
    assert [w for w in once["written"] if w[0] == r_id] == [(r_id, target_id)] * 2
    assert once["stamps"][target_id][1] == r_id
    _assert_same_at_every_cadence(arms)


# ---------------------------------------------------------------------------
# A re-put capture's stored claim on a target this sweep superseded (#1437)
# ---------------------------------------------------------------------------

#: ``c`` (and ``d``) supersede T before ``a`` re-puts R, whose stored claim
#: names T too; ``b`` and ``d`` vary what the batches around it hold.
#: ``a2`` is a twin re-put of R: one claim, refused once at every cadence.
_CLAIM_ORDERS = (
    ("c", "a"),
    ("c", "b", "a"),
    ("c", "d", "a"),
    ("c", "a", "d"),
    ("c", "a", "a2"),
)


def _claim_arm(
    arm: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...], every: int
) -> dict[str, Any]:
    """Store R unlanded with a stored claim on T, then sweep *order* at *every*.

    The claim is written onto R's stored parent directly, as an earlier sweep
    that judged R a supersession of T and died before its chunks would have
    left it; T is still current when this sweep begins.
    """
    arm.mkdir()
    registry = _registry(arm)
    session_a = _PROPERTY_SESSIONS["a"][0]
    _keyed_session(arm / "earlier" / "proj" / f"{session_a}.jsonl", session_a, "a")
    r_row = _leave_unlanded(registry, arm, _property_reply("a"))
    t_id = "capture:claude-code:old-t"
    _seed(registry, t_id, _family_memory(_FAMILY_T, 3))
    docs = registry.knowledge.document_store
    put_document(
        docs,
        registry.knowledge.vector_store,
        r_row["doc_id"],
        r_row["content"],
        {
            **r_row["metadata"],
            "reconciliation": "supersede",
            "supersedes_doc_id": t_id,
        },
        preserve_updated_at=True,
    )
    got = _sweep_property_sessions(registry, arm, monkeypatch, order, every)
    (event,) = _sweep_events(registry)[-1:]
    r_meta = docs.get(r_row["doc_id"])["metadata"]
    return {
        "r_id": r_row["doc_id"],
        "t_id": t_id,
        "r_claim": (r_meta.get("reconciliation"), r_meta.get("supersedes_doc_id")),
        "event": (event["supersessions_refused"], event["warning_kinds"]),
        **got,
    }


@pytest.mark.parametrize(
    "order", _CLAIM_ORDERS, ids=["-".join(o) for o in _CLAIM_ORDERS]
)
def test_a_re_put_claim_on_a_target_the_sweep_superseded_is_refused_at_any_cadence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...]
) -> None:
    """R's stored claim on T is refused and recorded, never dropped unrecorded.

    In a single pass R reaches :func:`apply_supersessions` with its claim
    after ``c``'s stamp has taken T, so the claim is refused, counted on
    ``supersessions_refused`` (and on the ``CAPTURE_SWEEP_COMPLETED`` event)
    and withdrawn under ``stale_recheck``. A checkpoint after ``c`` must not
    instead strip the claim off the candidate in adjudication, which counted
    nothing and left R's stored row claiming a target that names ``c``.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    arms = {
        every: _claim_arm(tmp_path / f"every{every}", monkeypatch, order, every)
        for every in (100, 2, 1)
    }
    once = arms[100]
    r_id, t_id = once["r_id"], once["t_id"]
    refused = 1 + order.count("d")
    assert once["report"]["supersessions_refused"] == refused
    assert once["report"]["supersessions_failed"] == 0
    assert once["event"][0] == refused
    assert once["event"][1]["supersede_target_already_superseded"] == refused
    assert (r_id, t_id) in once["written"]
    # T keeps c's stamp; R no longer claims it.
    successor = once["stamps"][t_id][1]
    assert successor not in (None, r_id)
    assert once["r_claim"] == ("stale_recheck", None)
    for every, got in arms.items():
        assert got["event"] == once["event"], every
        assert got["r_claim"] == once["r_claim"], every
    if "a2" in order:
        # A twin put after a checkpoint takes R's stored verdict once the claim
        # is already withdrawn, so it is handed to the writer without one; the
        # stored rows and counts above are the same at every cadence.
        for got in arms.values():
            del got["written"]
    _assert_same_at_every_cadence(arms)


@pytest.mark.parametrize("every", [100, 1])
def test_a_re_put_claim_on_a_target_that_already_names_it_is_carried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, every: int
) -> None:
    """A target stamped for R before the sweep keeps R's claim on the record.

    T already names R, so applying the claim is the same link again: R's
    record carries it to the writer, and nothing is refused or failed.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    target_id = "capture:claude-code:old-r-target"
    registry = _registry(tmp_path)
    _seed(registry, target_id, _family_memory(_FAMILY_R, 1, respell_every=2))
    r_id = _leave_unlanded_with_supersede(registry, tmp_path, target_id)["doc_id"]
    record = Lifecycle(state="superseded", superseded_by=r_id)
    TestRepairLeavesATargetAlone._set_lifecycle(
        registry, target_id, record.model_dump(mode="json")
    )
    got = _sweep_property_sessions(registry, tmp_path, monkeypatch, ("a",), every)
    assert got["written"] == [(r_id, target_id)]
    assert got["stamps"][target_id][1] == r_id
    assert got["report"]["supersessions_refused"] == 0
    assert got["report"]["supersessions_failed"] == 0


# ---------------------------------------------------------------------------
# A re-put claim on a target not current before the sweep, or after a kill
# (#1457)
# ---------------------------------------------------------------------------

_T_ID = "capture:claude-code:old-t"
_OTHER_HOLDER = "capture:claude-code:other-holder"


def _retire(state: str) -> Any:
    def change(registry: MagicMock) -> None:
        record = Lifecycle(state=state, deprecation_reason="retired")  # type: ignore[arg-type]
        TestRepairLeavesATargetAlone._set_lifecycle(
            registry, _T_ID, record.model_dump(mode="json")
        )

    return change


def _supersede_by_other(registry: MagicMock) -> None:
    _seed(registry, _OTHER_HOLDER, "A third memory, unrelated to the others.")
    record = Lifecycle(state="superseded", superseded_by=_OTHER_HOLDER)
    TestRepairLeavesATargetAlone._set_lifecycle(
        registry, _T_ID, record.model_dump(mode="json")
    )


def _delete_target(registry: MagicMock) -> None:
    registry.knowledge.document_store.delete(_T_ID)


def _tombstone_target(registry: MagicMock) -> None:
    from trellis.core.document_write import REDACTION_TOMBSTONE_REASON

    docs = registry.knowledge.document_store
    record = Lifecycle(state="archived", deprecation_reason=REDACTION_TOMBSTONE_REASON)
    put_document(
        docs,
        registry.knowledge.vector_store,
        _T_ID,
        "",
        {**docs.get(_T_ID)["metadata"], "lifecycle": record.model_dump(mode="json")},
        preserve_updated_at=True,
    )


#: How T reads before the sweep -> (counter, warning kind).
_PRE_STATES: dict[str, tuple[Any, str, str]] = {
    "archived": (
        _retire("archived"),
        "supersessions_refused",
        "supersede_target_not_current",
    ),
    "deprecated": (
        _retire("deprecated"),
        "supersessions_refused",
        "supersede_target_not_current",
    ),
    "superseded-by-other": (
        _supersede_by_other,
        "supersessions_refused",
        "supersede_target_already_superseded",
    ),
    "deleted": (
        _delete_target,
        "supersessions_refused",
        "supersede_target_not_current",
    ),
    "tombstone": (
        _tombstone_target,
        "supersessions_failed",
        "supersede_target_protected",
    ),
}


def _pre_state_arm(
    arm: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: Any,
    order: tuple[str, ...],
    every: int,
) -> dict[str, Any]:
    """R unlanded claiming T; *change* edits T; then sweep *order* at *every*."""
    arm.mkdir()
    registry = _registry(arm)
    # A near-duplicate of R, so the earlier sweep judged R a supersession of it.
    _seed(registry, _T_ID, _family_memory(_FAMILY_R, 1, respell_every=2))
    r_id = _leave_unlanded_with_supersede(registry, arm, _T_ID)["doc_id"]
    change(registry)
    got = _sweep_property_sessions(registry, arm, monkeypatch, order, every)
    (event,) = _sweep_events(registry)[-1:]
    r_meta = registry.knowledge.document_store.get(r_id)["metadata"]
    return {
        "r_id": r_id,
        "r_claim": (r_meta.get("reconciliation"), r_meta.get("supersedes_doc_id")),
        "event": (
            event["supersessions_refused"],
            event["supersessions_failed"],
            event["warning_kinds"],
        ),
        **got,
    }


#: ``a2`` is a twin re-put of R: its claim is one claim, counted once at
#: every cadence (#1457).
_PRE_ORDERS = (("a",), ("a", "b"), ("b", "a"), ("a", "a2"), ("a", "b", "a2"))


@pytest.mark.parametrize("order", _PRE_ORDERS, ids=["-".join(o) for o in _PRE_ORDERS])
@pytest.mark.parametrize("pre_state", list(_PRE_STATES))
def test_a_re_put_claim_on_a_target_not_current_before_the_sweep_is_recorded(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    pre_state: str,
    order: tuple[str, ...],
) -> None:
    """R's stored claim on a T that was not current is counted, never silent.

    Before #1457 adjudication stripped the claim off the candidate and
    counted nothing. It is still declined there, so nothing stamps T (T keeps
    its lifecycle record) and R's stored row keeps its claim, as before; the
    decline is now counted once, at every cadence.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    change, counter, kind = _PRE_STATES[pre_state]
    before = {}
    arms = {}
    for every in (100, 2, 1):
        arms[every] = _pre_state_arm(
            tmp_path / f"every{every}", monkeypatch, change, order, every
        )
        before[every] = arms[every]["stamps"].get(_T_ID)
    once = arms[100]
    other = (
        "supersessions_failed"
        if counter == "supersessions_refused"
        else "supersessions_refused"
    )
    assert once["report"][counter] == 1
    assert once["report"][other] == 0
    assert once["event"][0] == once["report"]["supersessions_refused"]
    assert once["event"][1] == once["report"]["supersessions_failed"]
    assert once["event"][2][kind] == 1
    # Declined at adjudication: the candidate is written without the claim,
    # and the stored row keeps it.
    assert (once["r_id"], None) in once["written"]
    assert once["r_claim"] == ("supersede", _T_ID)
    # Nothing stamped T: the lifecycle it was given before the sweep stands.
    if pre_state == "deleted":
        assert _T_ID not in once["stamps"]
    else:
        assert declared_successor_of(once, _T_ID) != once["r_id"]
    _assert_same_at_every_cadence(arms)


def declared_successor_of(got: dict[str, Any], doc_id: str) -> str | None:
    return got["stamps"][doc_id][1]


class _KilledOnTranscript(_RoutedClient):
    """A :class:`_RoutedClient` the process dies under at one transcript."""

    def __init__(self, replies: dict[str, str], key: str) -> None:
        super().__init__(replies, _PROPERTY_VERDICTS)
        self._key = key

    async def generate(self, *, messages, **kwargs):  # type: ignore[no-untyped-def]
        text = "\n".join(str(getattr(m, "content", m)) for m in messages)
        if f"[transcript {self._key}]" in text and "EXISTING memory" not in text:
            raise _Killed
        return await super().generate(messages=messages, **kwargs)


def test_a_re_put_claim_after_an_interrupted_sweep_is_counted_as_in_one_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kill after the checkpoint that stamped T for ``c`` loses no count.

    The set of targets a sweep stamped lives in memory, so the re-run reads
    T as superseded by ``c`` before it began and declines R's claim at
    adjudication. It is counted, as the uninterrupted pass counts it. The
    rows still differ: the uninterrupted pass withdraws R's claim under
    ``stale_recheck`` (#1437), the re-run leaves it on the row, as before.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    once = _claim_arm(tmp_path / "once", monkeypatch, ("c", "a"), 100)

    arm = tmp_path / "killed"
    arm.mkdir()
    registry = _registry(arm)
    session_a = _PROPERTY_SESSIONS["a"][0]
    _keyed_session(arm / "earlier" / "proj" / f"{session_a}.jsonl", session_a, "a")
    r_row = _leave_unlanded(registry, arm, _property_reply("a"))
    _seed(registry, _T_ID, _family_memory(_FAMILY_T, 3))
    docs = registry.knowledge.document_store
    put_document(
        docs,
        registry.knowledge.vector_store,
        r_row["doc_id"],
        r_row["content"],
        {
            **r_row["metadata"],
            "reconciliation": "supersede",
            "supersedes_doc_id": _T_ID,
        },
        preserve_updated_at=True,
    )
    replies = {f"[transcript {k}]": _property_reply(k) for k in _PROPERTY_SESSIONS}
    root = arm / "projects"
    for rank, key in enumerate(("c", "a")):
        session_id = _PROPERTY_SESSIONS[key][0]
        _keyed_session(root / f"p{rank}-{key}" / f"{session_id}.jsonl", session_id, key)
    with pytest.raises(_Killed):
        run_capture(
            registry,
            transcripts_root=root,
            watermark_path=arm / "wm.json",
            llm_client=_KilledOnTranscript(replies, "a"),
            checkpoint_every=1,
        )
    # The checkpoint before the kill stamped T for c.
    holder = declared_successor(docs.get(_T_ID)["metadata"])
    assert holder not in (None, r_row["doc_id"])

    rerun = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=arm / "wm.json",
        llm_client=_RoutedClient(replies, _PROPERTY_VERDICTS),
        checkpoint_every=1,
    )

    assert once["report"]["supersessions_refused"] == 1
    assert rerun.supersessions_refused == 1
    assert rerun.supersessions_failed == 0
    kinds = [w["kind"] for w in rerun.warnings if "supersede" in str(w.get("kind"))]
    assert kinds == ["supersede_target_already_superseded"]
    r_meta = docs.get(r_row["doc_id"])["metadata"]
    assert once["r_claim"] == ("stale_recheck", None)
    assert (r_meta.get("reconciliation"), r_meta.get("supersedes_doc_id")) == (
        "supersede",
        _T_ID,
    )
    assert declared_successor(docs.get(_T_ID)["metadata"]) == holder


# ---------------------------------------------------------------------------
# A stored claim on a target deleted before the sweep and re-created by it
# (#1457, round 2)
# ---------------------------------------------------------------------------

_RECREATED_SESSION = "sess-recreated-t"
_RECREATED_REPLY = candidates_json(
    good_candidate(
        title="Widget deploy needs the gfam step",
        memory=_family_memory("yz012345", 11),
    )
)


def _recreated_arm(
    arm: Path, monkeypatch: pytest.MonkeyPatch, order: tuple[str, ...], every: int
) -> dict[str, Any]:
    """T landed, R unlanded claiming T, T deleted; then sweep *order* at *every*.

    ``t`` is the session T was distilled from, so the sweep re-creates T under
    the same content-derived id; ``a`` re-puts R with its stored claim.
    """
    arm.mkdir()
    registry = _registry(arm)
    session_a = _PROPERTY_SESSIONS["a"][0]
    _keyed_session(arm / "earlier" / "proj" / f"{session_a}.jsonl", session_a, "a")
    r_row = _leave_unlanded(registry, arm, _property_reply("a"))
    _keyed_session(
        arm / "earlier-t" / "p" / f"{_RECREATED_SESSION}.jsonl",
        _RECREATED_SESSION,
        "t",
    )
    first = run_capture(
        registry,
        transcripts_root=arm / "earlier-t",
        watermark_path=arm / "wm-t.json",
        llm_client=FakeLLMClient([_RECREATED_REPLY]),
    )
    assert first.sessions_errored == 0
    (t_row,) = [
        d
        for d in _stored(registry)
        if "#chunk-" not in d["doc_id"] and d["doc_id"] != r_row["doc_id"]
    ]
    t_id = t_row["doc_id"]
    docs = registry.knowledge.document_store
    put_document(
        docs,
        registry.knowledge.vector_store,
        r_row["doc_id"],
        r_row["content"],
        {**r_row["metadata"], "reconciliation": "supersede", "supersedes_doc_id": t_id},
        preserve_updated_at=True,
    )
    for row in _stored(registry):
        if row["doc_id"] == t_id or row["doc_id"].startswith(f"{t_id}#"):
            docs.delete(row["doc_id"])
    assert docs.get(t_id) is None

    replies = {
        "[transcript a]": _property_reply("a"),
        "[transcript a2]": _property_reply("a"),
        "[transcript t]": _RECREATED_REPLY,
    }
    sessions = {
        "a": _PROPERTY_SESSIONS["a"][0],
        "a2": _PROPERTY_SESSIONS["a"][0],
        "t": _RECREATED_SESSION,
    }
    root = arm / "projects"
    for rank, key in enumerate(order):
        _keyed_session(
            root / f"p{rank}-{key}" / f"{sessions[key]}.jsonl", sessions[key], key
        )
    report = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=arm / "wm.json",
        llm_client=_RoutedClient(replies, {"rfam": _NOOP, "gfam": _NOOP}),
        checkpoint_every=every,
    )
    t_after = docs.get(t_id)
    r_meta = docs.get(r_row["doc_id"])["metadata"]
    return {
        "t_id": t_id,
        "r_id": r_row["doc_id"],
        "t_holder": declared_successor(t_after["metadata"]) if t_after else "gone",
        "r_claim": (r_meta.get("reconciliation"), r_meta.get("supersedes_doc_id")),
        "refused": report.supersessions_refused,
        "failed": report.supersessions_failed,
        "warnings": [
            (w["kind"], w.get("target_state"))
            for w in report.warnings
            if "supersede" in str(w.get("kind"))
        ],
    }


_RECREATE_ORDERS = (("a", "t"), ("t", "a"), ("a", "t", "a2"), ("a", "a2", "t"))


@pytest.mark.parametrize("every", [100, 2, 1])
@pytest.mark.parametrize(
    "order", _RECREATE_ORDERS, ids=["-".join(o) for o in _RECREATE_ORDERS]
)
def test_a_stored_claim_on_a_target_the_sweep_re_creates(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    order: tuple[str, ...],
    every: int,
) -> None:
    """The claim is decided against T as it read when R was adjudicated.

    Property, at every cadence and in both orders: either T was already
    re-created by an earlier checkpoint, read as current, and R stamps it with
    its claim kept (what main does); or T was gone when R was adjudicated, and
    nothing stamps it even though the same batch re-creates it, and R's
    decline is a counted refusal. Never a decline with no count, and never a
    stamp on a target that was gone at adjudication. R's row keeps its claim
    either way, as before #1457.

    ``a2`` is a twin re-put of R. A twin adjudicated after a checkpoint
    re-created T reads the claim still on the row and stamps T; an earlier
    twin's decline stays counted, once however many twins share a batch.
    """
    monkeypatch.setenv("TRELLIS_ENABLE_RECONCILE_ON_WRITE", "1")
    got = _recreated_arm(tmp_path / "arm", monkeypatch, order, every)

    def batch(key: str) -> int:
        return order.index(key) // every

    twins = [k for k in order if k.startswith("a")]
    declined_first = batch(twins[0]) <= batch("t")
    stamped = any(batch(k) > batch("t") for k in twins)
    # T is back, re-created under the id it had.
    assert got["t_holder"] != "gone"
    assert got["r_claim"] == ("supersede", got["t_id"])
    assert got["t_holder"] == (got["r_id"] if stamped else None)
    assert got["failed"] == 0
    if declined_first:
        assert got["refused"] == 1
        assert got["warnings"] == [("supersede_target_not_current", "deleted")]
    else:
        assert (got["refused"], got["warnings"]) == (0, [])
