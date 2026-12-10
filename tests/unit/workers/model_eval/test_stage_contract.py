"""The stage contract fits a stage that is not the capture judge.

The stage here exists only in tests: an embedder-shaped arm (no prompt, no
reasoning effort, no completion) "embeds" each case's text with a fake
embedder that returns a vector of the arm's dimensions. Nothing touches a
network or a store.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from trellis_workers.model_eval import (
    CORE_CALL_COLUMNS,
    OUTCOME_EMPTY,
    OUTCOME_OK,
    CallResult,
    CallUsage,
    CoreScorer,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
    run_stage,
)
from trellis_workers.model_eval import runner as runner_module
from trellis_workers.model_eval.files import append_jsonl
from trellis_workers.model_eval.summary import core_summary
from trellis_workers.session_capture.judge_eval import JudgeArm

TEXTS = {"c1": "alpha beta gamma", "c2": "", "c3": "delta epsilon", "c4": "zeta"}


class EmbedArm(EvalArm):
    """An embeddings arm: a model and a vector size, nothing chat-shaped."""

    model: str
    dimensions: int


class FakeEmbedder:
    def __init__(self, dimensions: int, *, delay: float = 0.0) -> None:
        self.dimensions = dimensions
        self.delay = delay
        self.calls = 0

    def embed(self, text: str) -> list[float]:
        self.calls += 1
        if self.delay:
            time.sleep(self.delay)
        return [] if not text else [0.5] * self.dimensions


class Samples:
    def __init__(self, ids: Sequence[str] = tuple(TEXTS)) -> None:
        self.ids = list(ids)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(case_id, TEXTS[case_id]) for case_id in self.ids]


class EmbedRunner:
    """Executes one arm on one case; counts what the loop asked of it."""

    def __init__(self, *, delay: float = 0.0, columns: dict[str, Any] | None = None):
        self.delay = delay
        self.extra_columns = columns or {}
        self.prepared: list[str] = []
        self.built: list[str] = []
        self.ran: list[tuple[str, str]] = []
        self.in_flight = 0
        self.peak = 0
        self._lock = threading.Lock()

    def prepare(self, case: EvalCase) -> str:
        self.prepared.append(case.case_id)
        return str(case.source)

    def needs_client(self, prepared: Any) -> bool:
        return True

    def build_client(self, arm: EmbedArm) -> FakeEmbedder:
        self.built.append(arm.name)
        return FakeEmbedder(arm.dimensions, delay=self.delay)

    def run(
        self,
        arm: EmbedArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        with self._lock:
            self.in_flight += 1
            self.peak = max(self.peak, self.in_flight)
            self.ran.append((case.case_id, arm.name))
        try:
            vector = client.embed(prepared)
        finally:
            with self._lock:
                self.in_flight -= 1
        tokens = len(prepared.split())
        return CallResult(
            outcome=OUTCOME_OK if vector else OUTCOME_EMPTY,
            usage=CallUsage(
                prompt_tokens=tokens,
                latency_s=0.01,
                cost_usd=0.001 if arm.name == "reported" else None,
            ),
            columns={"vector_length": len(vector), **self.extra_columns},
            rows=[
                {
                    "case_id": case.case_id,
                    "arm": arm.name,
                    "attempt_id": attempt_id,
                    "norm_sq": sum(v * v for v in vector),
                }
            ],
        )


def _stage(runner: EmbedRunner, **overrides: Any) -> EvalStage:
    fields: dict[str, Any] = {
        "name": "embed_echo",
        "builder": Samples(),
        "runner": runner,
        "scorer": CoreScorer(completed_outcomes=frozenset({OUTCOME_OK})),
        "rows_file": "vectors.jsonl",
        "client_scope": "per_arm",
    }
    fields.update(overrides)
    return EvalStage(**fields)


def _arm(name: str, **overrides: Any) -> EmbedArm:
    return EmbedArm.model_validate(
        {"name": name, "model": "fake-embed", "dimensions": 4, **overrides}
    )


def _rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def test_an_embeddings_arm_carries_no_chat_fields() -> None:
    shared = set(EvalArm.model_fields)
    assert shared == {
        "name",
        "concurrency",
        "input_usd_per_mtok",
        "output_usd_per_mtok",
    }
    chat_only = set(JudgeArm.model_fields) - shared
    assert {"prompt_variant", "reasoning_effort", "max_tokens"} <= chat_only
    assert _arm("e").fingerprint_fields() == {"model": "fake-embed", "dimensions": 4}


def test_every_arm_runs_on_every_case_with_the_core_columns(tmp_path: Path) -> None:
    runner = EmbedRunner()
    arms = [
        _arm("small", input_usd_per_mtok=0.02, output_usd_per_mtok=0),
        _arm("reported", dimensions=8),
    ]
    report = run_stage(_stage(runner), arms, tmp_path / "out", settings={"tag": "x"})

    calls = _rows(tmp_path / "out" / "calls.jsonl")
    assert len(calls) == 8
    for call in calls:
        assert set(CORE_CALL_COLUMNS) <= set(call)
        assert call["tag"] == "x"
    # One client per arm under ``per_arm``; each case prepared once.
    assert runner.built == ["small", "reported"]
    assert runner.prepared == list(TEXTS)
    assert len(_rows(tmp_path / "out" / "vectors.jsonl")) == 8

    small = report["arms"]["small"]
    assert small["cases"] == 4
    assert small["outcomes"] == {OUTCOME_EMPTY: 1, OUTCOME_OK: 3}
    assert small["prompt_tokens"] == 6
    assert small["completion_tokens"] == 0
    assert small["reasoning_tokens"] is None
    assert small["estimated_cost_usd"] == round(6 * 0.02 / 1_000_000, 6)
    assert small["reported_cost_usd"] is None
    reported = report["arms"]["reported"]
    assert reported["reported_cost_usd"] == 0.004
    assert reported["calls_reporting_cost"] == 4
    assert reported["estimated_cost_usd"] is None
    assert json.loads((tmp_path / "out" / "summary-small.json").read_text()) == small
    # The cost column appears only where a cost was reported.
    assert {"cost_usd" in c for c in calls if c["arm"] == "small"} == {False}


def test_a_rerun_skips_recorded_pairs_and_runs_only_new_cases(tmp_path: Path) -> None:
    out = tmp_path / "out"
    first = EmbedRunner()
    run_stage(_stage(first, builder=Samples(["c1", "c2"])), [_arm("a")], out)
    assert first.ran == [("c1", "a"), ("c2", "a")]
    second = EmbedRunner()
    report = run_stage(_stage(second), [_arm("a")], out)
    assert second.ran == [("c3", "a"), ("c4", "a")]
    assert second.prepared == ["c3", "c4"]
    assert report["arms"]["a"]["cases"] == 4
    third = EmbedRunner()
    run_stage(_stage(third), [_arm("a")], out)
    assert third.ran == []
    assert third.built == []


def test_a_changed_arm_or_setting_is_refused_on_resume(tmp_path: Path) -> None:
    out = tmp_path / "out"
    run_stage(_stage(EmbedRunner()), [_arm("a")], out, settings={"split": "dev"})
    with pytest.raises(EvalConfigError, match="'a' was recorded"):
        run_stage(_stage(EmbedRunner()), [_arm("a", dimensions=16)], out)
    with pytest.raises(EvalConfigError, match="'split'"):
        run_stage(_stage(EmbedRunner()), [_arm("a")], out, settings={"split": "test"})
    # Neither the concurrency limit nor a price is part of the fingerprint.
    run_stage(
        _stage(EmbedRunner()),
        [_arm("a", concurrency=4, input_usd_per_mtok=1.0)],
        out,
        settings={"split": "dev"},
    )


def test_the_per_arm_concurrency_limit_is_honoured(tmp_path: Path) -> None:
    ids = [f"k{i}" for i in range(9)]
    TEXTS.update(dict.fromkeys(ids, "word"))
    try:
        runner = EmbedRunner(delay=0.05)
        run_stage(
            _stage(runner, builder=Samples(ids)),
            [_arm("wide", concurrency=3)],
            tmp_path / "out",
        )
    finally:
        for case_id in ids:
            TEXTS.pop(case_id)
    assert 1 < runner.peak <= 3
    assert len(_rows(tmp_path / "out" / "calls.jsonl")) == 9


class GatedRunner(EmbedRunner):
    """``slow`` blocks until every ``fast`` call is done; ``fast`` meets at a barrier.

    Under a loop where a full ``slow`` arm held up dispatch, ``fast`` would
    never have three calls in flight and the barrier would break.
    """

    def __init__(self, fast_calls: int, fast_limit: int) -> None:
        super().__init__()
        self.fast_left = fast_calls
        self.fast_done = threading.Event()
        self.barrier = threading.Barrier(fast_limit, timeout=10)
        self.peaks: dict[str, int] = {"slow": 0, "fast": 0}
        self.live: dict[str, int] = {"slow": 0, "fast": 0}

    def run(
        self,
        arm: EmbedArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        with self._lock:
            self.live[arm.name] += 1
            self.peaks[arm.name] = max(self.peaks[arm.name], self.live[arm.name])
        try:
            if arm.name == "slow":
                assert self.fast_done.wait(timeout=10)
            else:
                self.barrier.wait()
        finally:
            with self._lock:
                self.live[arm.name] -= 1
                if arm.name == "fast":
                    self.fast_left -= 1
                    if self.fast_left == 0:
                        self.fast_done.set()
        return CallResult(outcome=OUTCOME_OK, usage=CallUsage(latency_s=0.0))


def test_a_full_arm_never_holds_up_another_arm(tmp_path: Path) -> None:
    ids = [f"g{i}" for i in range(6)]
    TEXTS.update(dict.fromkeys(ids, "word"))
    try:
        runner = GatedRunner(fast_calls=len(ids), fast_limit=3)
        run_stage(
            _stage(runner, builder=Samples(ids)),
            [_arm("slow", concurrency=1), _arm("fast", concurrency=3)],
            tmp_path / "out",
        )
    finally:
        for case_id in ids:
            TEXTS.pop(case_id)
    assert runner.peaks == {"slow": 1, "fast": 3}
    calls = _rows(tmp_path / "out" / "calls.jsonl")
    assert sorted((c["case_id"], c["arm"]) for c in calls) == sorted(
        (case_id, arm) for case_id in ids for arm in ("slow", "fast")
    )


def test_a_client_that_cannot_be_built_fails_before_any_call(tmp_path: Path) -> None:
    class NoKey(EmbedRunner):
        def build_client(self, arm: EmbedArm) -> FakeEmbedder:
            if arm.name == "broken":
                msg = "no key"
                raise EvalConfigError(msg)
            return super().build_client(arm)

    runner = NoKey()
    with pytest.raises(EvalConfigError, match="no key"):
        run_stage(
            _stage(runner, client_scope="per_call"),
            [_arm("broken", concurrency=2), _arm("ok", concurrency=2)],
            tmp_path / "out",
        )
    assert ("c1", "broken") not in runner.ran


def test_concurrent_per_call_scope_builds_a_client_for_every_call(
    tmp_path: Path,
) -> None:
    runner = EmbedRunner()
    run_stage(
        _stage(runner, client_scope="per_call"),
        [_arm("a", concurrency=2)],
        tmp_path / "o",
    )
    assert runner.built == ["a"] * 4


def test_per_call_scope_builds_a_client_for_every_call(tmp_path: Path) -> None:
    runner = EmbedRunner()
    run_stage(_stage(runner, client_scope="per_call"), [_arm("a")], tmp_path / "o")
    assert runner.built == ["a"] * 4


def test_a_stage_column_may_not_shadow_a_core_column(tmp_path: Path) -> None:
    runner = EmbedRunner(columns={"outcome": "mine"})
    with pytest.raises(ValueError, match="reserved call columns"):
        run_stage(_stage(runner), [_arm("a")], tmp_path / "out")


def test_an_output_dir_inside_a_git_tree_is_refused(tmp_path: Path) -> None:
    (tmp_path / "repo" / ".git").mkdir(parents=True)
    with pytest.raises(EvalConfigError, match="git work tree"):
        run_stage(_stage(EmbedRunner()), [_arm("a")], tmp_path / "repo" / "out")


def test_core_summary_latency_counts_completed_outcomes_only() -> None:
    calls = [
        {"outcome": OUTCOME_OK, "latency_s": 1.0, "prompt_tokens": 2},
        {"outcome": "failed", "latency_s": 9.0},
    ]
    summary = core_summary(_arm("a"), calls, completed_outcomes=frozenset({"ok"}))
    assert summary["mean_latency_s"] == 1.0
    assert summary["outcomes"] == {"failed": 1, "ok": 1}
    assert summary["calls_reporting_usage"] == 1


class ScriptedRunner(EmbedRunner):
    """Runs a per-case script: ``boom`` raises, ``wait`` holds until ``boom`` has.

    ``ran`` records every call that started; ``returned`` every call that
    returned a result.
    """

    def __init__(self, script: dict[str, str]) -> None:
        super().__init__()
        self.script = script
        self.boomed = threading.Event()
        self.returned: list[tuple[str, str]] = []

    def run(
        self,
        arm: EmbedArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        step = self.script.get(case.case_id)
        if step == "boom":
            with self._lock:
                self.ran.append((case.case_id, arm.name))
            self.boomed.set()
            msg = "provider went away"
            raise RuntimeError(msg)
        if step == "wait":
            assert self.boomed.wait(timeout=10)
            time.sleep(0.05)  # let the failure reach the calling thread first
        result = super().run(arm, case, prepared, client, attempt_id=attempt_id)
        with self._lock:
            self.returned.append((case.case_id, arm.name))
        return result


def _with_texts(ids: Sequence[str]) -> Any:
    TEXTS.update(dict.fromkeys(ids, "word"))
    return ids


def _drop_texts(ids: Sequence[str]) -> None:
    for case_id in ids:
        TEXTS.pop(case_id)


def _pairs(path: Path) -> set[tuple[str, str]]:
    if not path.exists():
        return set()
    return {(row["case_id"], row["arm"]) for row in _rows(path)}


def test_a_failed_call_keeps_every_completed_calls_rows(tmp_path: Path) -> None:
    # The failing call finishes first and the others finish after it, so a
    # loop that re-raised without writing would leave none of them on disk.
    ids = _with_texts([f"f{i}" for i in range(4)])
    try:
        runner = ScriptedRunner({"f0": "wait", "f1": "boom"})
        with pytest.raises(RuntimeError, match="provider went away"):
            run_stage(
                _stage(runner, builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                tmp_path / "out",
            )
    finally:
        _drop_texts(ids)
    out = tmp_path / "out"
    assert ("f0", "a") in runner.returned
    # Every call that returned has its call row and its detail row; the one
    # that raised has neither.
    assert _pairs(out / "calls.jsonl") == set(runner.returned)
    assert _pairs(out / "vectors.jsonl") == set(runner.returned)
    assert ("f1", "a") not in _pairs(out / "calls.jsonl")


def test_an_interrupt_during_submission_keeps_the_finished_calls(
    tmp_path: Path,
) -> None:
    # The interrupt arrives while a later case is being prepared, after two
    # calls have finished on the worker threads.
    ids = _with_texts([f"i{i}" for i in range(4)])

    class Interrupted(ScriptedRunner):
        def prepare(self, case: EvalCase) -> str:
            if case.case_id == "i2":
                deadline = time.monotonic() + 10
                while len(self.returned) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                raise KeyboardInterrupt
            return super().prepare(case)

    try:
        runner = Interrupted({})
        with pytest.raises(KeyboardInterrupt):
            run_stage(
                _stage(runner, builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                tmp_path / "out",
            )
    finally:
        _drop_texts(ids)
    assert set(runner.returned) == {("i0", "a"), ("i1", "a")}
    assert _pairs(tmp_path / "out" / "calls.jsonl") == set(runner.returned)
    # A re-run resumes after them.
    again = EmbedRunner()
    _with_texts(ids)
    try:
        run_stage(
            _stage(again, builder=Samples(ids)),
            [_arm("a", concurrency=2)],
            tmp_path / "out",
        )
    finally:
        _drop_texts(ids)
    assert sorted(again.ran) == [("i2", "a"), ("i3", "a")]


def test_rows_are_written_while_later_cases_are_still_being_prepared(
    tmp_path: Path,
) -> None:
    ids = _with_texts([f"s{i}" for i in range(4)])
    out = tmp_path / "out"
    seen_while_preparing: dict[str, set[tuple[str, str]]] = {}

    class Watching(ScriptedRunner):
        def prepare(self, case: EvalCase) -> str:
            if case.case_id == "s2":
                deadline = time.monotonic() + 10
                while not self.returned and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
            if case.case_id == "s3":
                seen_while_preparing["s3"] = _pairs(out / "calls.jsonl")
            return super().prepare(case)

    try:
        runner = Watching({})
        run_stage(
            _stage(runner, builder=Samples(ids)),
            [_arm("a", concurrency=2)],
            out,
        )
    finally:
        _drop_texts(ids)
    # Whichever of the first two calls finished first was written between
    # submissions, before the last case was prepared.
    assert seen_while_preparing["s3"] & {("s0", "a"), ("s1", "a")}
    assert len(_rows(out / "calls.jsonl")) == 4


def _call_row_write_fails(monkeypatch: pytest.MonkeyPatch, case_id: str) -> None:
    """Make writing *case_id*'s call row fail, after its detail row has landed."""

    def flaky(path: Path, rows: Any) -> None:
        rows = list(rows)
        if path.name == "calls.jsonl" and rows and rows[0]["case_id"] == case_id:
            msg = "disk full"
            raise OSError(msg)
        append_jsonl(path, rows)

    monkeypatch.setattr(runner_module, "append_jsonl", flaky)


def _detail_rows(out: Path, case_id: str) -> list[dict[str, Any]]:
    return [row for row in _rows(out / "vectors.jsonl") if row["case_id"] == case_id]


def test_a_cleanup_write_that_fails_neither_masks_the_error_nor_is_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # w0 finishes after w1 raised, so it is written during cleanup, and that
    # write fails part-way. The run's own error must surface, and w0's detail
    # row must not be appended again by the second cleanup pass.
    ids = _with_texts([f"w{i}" for i in range(4)])
    out = tmp_path / "out"
    _call_row_write_fails(monkeypatch, "w0")
    try:
        runner = ScriptedRunner({"w0": "wait", "w1": "boom"})
        with pytest.raises(RuntimeError, match="provider went away"):
            run_stage(
                _stage(runner, builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                out,
            )
    finally:
        _drop_texts(ids)
    assert ("w0", "a") in runner.returned
    assert len(_detail_rows(out, "w0")) == 1
    assert ("w0", "a") not in _pairs(out / "calls.jsonl")


def test_a_streamed_write_that_fails_is_not_retried_in_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = _with_texts([f"x{i}" for i in range(4)])
    out = tmp_path / "out"
    _call_row_write_fails(monkeypatch, "x0")
    try:
        with pytest.raises(OSError, match="disk full"):
            run_stage(
                _stage(ScriptedRunner({}), builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                out,
            )
    finally:
        _drop_texts(ids)
    assert len(_detail_rows(out, "x0")) == 1


def test_a_cleanup_write_after_an_interrupt_is_not_retried(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Both calls finish while the third case is being prepared, so both are
    # written by the cleanup, and p0's write fails part-way.
    ids = _with_texts([f"p{i}" for i in range(4)])
    out = tmp_path / "out"
    _call_row_write_fails(monkeypatch, "p0")

    class Interrupted(ScriptedRunner):
        def prepare(self, case: EvalCase) -> str:
            if case.case_id == "p2":
                deadline = time.monotonic() + 10
                while len(self.returned) < 2 and time.monotonic() < deadline:
                    time.sleep(0.01)
                time.sleep(0.05)
                raise KeyboardInterrupt
            return super().prepare(case)

        def run(
            self,
            arm: EmbedArm,
            case: EvalCase,
            prepared: Any,
            client: Any,
            *,
            attempt_id: str,
        ) -> CallResult:
            time.sleep(0.1)  # nothing finishes before p2 is being prepared
            return super().run(arm, case, prepared, client, attempt_id=attempt_id)

    try:
        runner = Interrupted({})
        with pytest.raises(KeyboardInterrupt):
            run_stage(
                _stage(runner, builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                out,
            )
    finally:
        _drop_texts(ids)
    assert len(_detail_rows(out, "p0")) == 1
    assert _pairs(out / "calls.jsonl") == {("p1", "a")}


def test_queued_calls_are_cancelled_when_a_call_fails(tmp_path: Path) -> None:
    # q0 fails only after its sibling worker has run a few short calls, while
    # most cases are still queued; those must never start.
    ids = _with_texts([f"q{i}" for i in range(12)])

    class Slow(ScriptedRunner):
        def run(
            self,
            arm: EmbedArm,
            case: EvalCase,
            prepared: Any,
            client: Any,
            *,
            attempt_id: str,
        ) -> CallResult:
            time.sleep(0.3 if case.case_id in self.script else 0.05)
            return super().run(arm, case, prepared, client, attempt_id=attempt_id)

    try:
        runner = Slow({"q0": "boom"})
        with pytest.raises(RuntimeError, match="provider went away"):
            run_stage(
                _stage(runner, builder=Samples(ids)),
                [_arm("a", concurrency=2)],
                tmp_path / "out",
            )
    finally:
        _drop_texts(ids)
    assert len(runner.ran) < len(ids)
    assert _pairs(tmp_path / "out" / "calls.jsonl") == set(runner.returned)
