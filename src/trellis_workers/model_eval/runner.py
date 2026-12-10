"""The shared loop: every arm on every case, resumable, rows on disk.

:func:`run_stage` drives an :class:`~.contract.EvalStage`:

1. prepares the output directory (0700, refused inside a git work tree);
2. reads the calls file, and the corpus step's if any, and refuses to resume
   onto rows recorded under a different arm fingerprint or run setting;
3. for each case with an arm still pending, prepares it once, then for each
   pending arm builds a client (per call or per arm, as the stage says) and
   runs it, after first running every arm's pending corpus batches the
   same way when the stage has a corpus step (an arm whose corpus is not
   complete runs no case);
4. appends the stage's detail rows first and the call row last, because the
   call row is what marks the ``(case, arm)`` pair done: a re-run skips every
   pair that has one, failures included (delete the row to retry it);
5. hands the output directory to the stage's scorer.

With every arm at ``concurrency: 1`` the loop is serial and writes rows in
case order. When any arm has a higher limit, every arm gets its own thread
pool of its own size and calls are handed to the pools without waiting, so
an arm whose pool is full never holds up another arm. Rows then land in
completion order, written between submissions as calls complete (a slow
``prepare`` delays them; nothing finished is lost on a crash), and only the
calling thread writes them. If the run fails or is
interrupted, queued calls are cancelled, and every call that completed, or
was in flight and then completed, is written before the error re-raises:
those calls were paid for. Each arm's first client is built on the calling
thread, so an arm that cannot build one fails the run before any of its own
calls is made (another arm's may already have been); under ``per_call`` the
later clients are built on the arm's worker thread, one per call.
"""

from __future__ import annotations

import queue
import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from trellis_workers.model_eval.contract import (
    CORE_CALL_COLUMNS,
    COST_COLUMN,
    CallResult,
    CorpusStep,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
    StageRunner,
)
from trellis_workers.model_eval.files import (
    append_jsonl,
    prepare_output_dir,
    read_jsonl,
)

logger = structlog.get_logger(__name__)


def refuse_changed_arms(
    recorded: Iterable[Mapping[str, Any]], arms: list[EvalArm], *, hint: str = ""
) -> None:
    """Refuse to resume onto call rows made under a different arm config."""
    current = {arm.name: arm.fingerprint() for arm in arms}
    changed = sorted(
        {
            str(row.get("arm"))
            for row in recorded
            if str(row.get("arm")) in current
            and row.get("arm_fingerprint") != current[str(row.get("arm"))]
        }
    )
    if changed:
        names = ", ".join(repr(name) for name in changed)
        msg = (
            f"arm {names} was recorded in this output directory with a different "
            f"config{hint}; use a new arm name or a new output directory"
        )
        raise EvalConfigError(msg)


def refuse_changed_settings(
    recorded: Iterable[Mapping[str, Any]], settings: Mapping[str, Any]
) -> None:
    """Refuse to resume onto call rows made under different run settings.

    A row that does not record a setting (written before it was recorded)
    neither matches nor conflicts.
    """
    for name, current in settings.items():
        seen = {row.get(name) for row in recorded if row.get(name) is not None}
        if seen - {current}:
            prior = ", ".join(sorted(repr(value) for value in seen))
            msg = (
                f"run setting {name!r} is {current!r}, but this output directory "
                f"holds rows recorded with {prior}; use the same setting or a new "
                "output directory"
            )
            raise EvalConfigError(msg)


@dataclass(frozen=True)
class _Loop:
    """What one pass of the loop needs: the stage's cases, or its corpus step."""

    name: str
    runner: StageRunner[Any]
    case_key: str
    calls_file: str
    rows_file: str | None
    client_scope: str

    @classmethod
    def of_stage(cls, stage: EvalStage) -> _Loop:
        return cls(
            stage.name,
            stage.runner,
            stage.case_key,
            stage.calls_file,
            stage.rows_file,
            stage.client_scope,
        )

    @classmethod
    def of_corpus(cls, stage: EvalStage, corpus: CorpusStep) -> _Loop:
        return cls(
            f"{stage.name}.corpus",
            corpus.runner,
            corpus.case_key,
            corpus.calls_file,
            corpus.rows_file,
            stage.client_scope,
        )


def build_call_row(
    stage: EvalStage | _Loop,
    arm: EvalArm,
    case: EvalCase,
    attempt_id: str,
    result: CallResult,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    """The call row: core columns, the stage's columns, then run settings."""
    reserved = {stage.case_key, COST_COLUMN, *CORE_CALL_COLUMNS, *settings}
    clash = sorted(reserved & set(result.columns))
    if clash:
        msg = f"stage {stage.name!r} returned reserved call columns: {clash}"
        raise ValueError(msg)
    usage = result.usage
    row: dict[str, Any] = {
        stage.case_key: case.case_id,
        "arm": arm.name,
        "attempt_id": attempt_id,
        "arm_fingerprint": arm.fingerprint(),
        "outcome": result.outcome,
        "latency_s": usage.latency_s,
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "reasoning_tokens": usage.reasoning_tokens,
    }
    if usage.cost_usd is not None:
        row[COST_COLUMN] = usage.cost_usd
    row.update(result.columns)
    row.update(settings)
    return row


class _Writer:
    """Appends a call's rows, detail rows before the call row.

    Only the thread that runs :func:`run_stage` writes; worker threads return
    their rows to it.
    """

    def __init__(self, loop: _Loop, out_dir: Path) -> None:
        self.name = loop.name
        self._calls = out_dir / loop.calls_file
        self._rows = None if loop.rows_file is None else out_dir / loop.rows_file

    def write(self, call: dict[str, Any], rows: list[dict[str, Any]] | None) -> None:
        if rows is not None and self._rows is not None:
            append_jsonl(self._rows, rows)
        append_jsonl(self._calls, [call])
        logger.info(
            "model_eval_call",
            stage=self.name,
            arm=call["arm"],
            outcome=call["outcome"],
        )


_Rows = tuple[dict[str, Any], list[dict[str, Any]] | None]


def _one_call(
    loop: _Loop,
    arm: EvalArm,
    case: EvalCase,
    prepared: Any,
    client: Any,
    attempt_id: str,
    settings: Mapping[str, Any],
    build: Callable[[], Any] | None = None,
) -> _Rows:
    """One arm on one case; *build*, when given, makes the client here."""
    if build is not None:
        client = build()
    result = loop.runner.run(arm, case, prepared, client, attempt_id=attempt_id)
    call = build_call_row(loop, arm, case, attempt_id, result, settings)
    return call, result.rows


_Pending = Iterable[tuple[EvalArm, EvalCase, Any]]


def _write_finished(writer: _Writer, unwritten: dict[Future[_Rows], None]) -> None:
    """On the way out of a failed run, write every call that completed.

    A call that raised, was cancelled or is still running is left. A write
    that fails is logged and the rest are still tried, so the error that
    stopped the run is the one that surfaces.
    """
    for future in list(unwritten):
        if not future.done() or future.cancelled() or future.exception() is not None:
            continue
        del unwritten[future]
        try:
            writer.write(*future.result())
        except Exception as exc:  # the run's own error re-raises below
            logger.warning(
                "model_eval_unwritten_call",
                stage=writer.name,
                error=type(exc).__name__,
            )


def _drive(
    loop: _Loop,
    arms: list[EvalArm],
    pending_calls: _Pending,
    out_dir: Path,
    settings: Mapping[str, Any],
) -> None:
    """Run every pending call of one pass, serially or on per-arm pools."""
    writer = _Writer(loop, out_dir)
    runner = loop.runner
    per_arm_clients: dict[str, Any] = {}
    built_once: set[str] = set()

    def client_for(arm: EvalArm, prepared: Any) -> Any:
        if not runner.needs_client(prepared):
            return None
        if loop.client_scope == "per_arm":
            if arm.name not in per_arm_clients:
                per_arm_clients[arm.name] = runner.build_client(arm)
            return per_arm_clients[arm.name]
        return runner.build_client(arm)

    if not any(arm.concurrency > 1 for arm in arms):
        for arm, case, prepared in pending_calls:
            serial_client = client_for(arm, prepared)
            attempt_id = uuid.uuid4().hex
            writer.write(
                *_one_call(
                    loop, arm, case, prepared, serial_client, attempt_id, settings
                )
            )
        return

    pools = {
        arm.name: ThreadPoolExecutor(
            max_workers=arm.concurrency, thread_name_prefix=f"eval-{arm.name}"
        )
        for arm in arms
    }
    # Submission order, so a drain writes in a stable order. A future leaves
    # this map before its rows are written, so a write that fails part-way is
    # never retried (its detail rows would be appended twice).
    unwritten: dict[Future[_Rows], None] = {}
    finished: queue.SimpleQueue[Future[_Rows]] = queue.SimpleQueue()

    def write(future: Future[_Rows]) -> None:
        if future in unwritten:
            del unwritten[future]
            writer.write(*future.result())

    try:
        for arm, case, prepared in pending_calls:
            build: Callable[[], Any] | None = None
            client: Any = None
            needs = runner.needs_client(prepared)
            if needs and loop.client_scope == "per_call" and arm.name in built_once:
                build = partial(runner.build_client, arm)
            else:
                client = client_for(arm, prepared)
                if needs:
                    built_once.add(arm.name)
            attempt_id = uuid.uuid4().hex
            submitted = pools[arm.name].submit(
                _one_call,
                loop,
                arm,
                case,
                prepared,
                client,
                attempt_id,
                settings,
                build,
            )
            unwritten[submitted] = None
            submitted.add_done_callback(finished.put)
            # Write whatever finished, between submissions.
            while not finished.empty():
                write(finished.get())
        while unwritten:
            write(finished.get())
    except BaseException:
        # Queued calls are cancelled; calls that finished, and calls already
        # in flight once they finish, were paid for, so their rows are kept.
        for pool in pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
        _write_finished(writer, unwritten)
        for pool in pools.values():
            pool.shutdown(wait=True)
        _write_finished(writer, unwritten)
        raise
    for pool in pools.values():
        pool.shutdown(wait=True)


def _done(recorded: Iterable[Mapping[str, Any]], case_key: str) -> set[tuple[str, str]]:
    return {(str(row.get(case_key)), str(row.get("arm"))) for row in recorded}


def _corpus_ready_arms(
    corpus: CorpusStep, arms: list[EvalArm], out_dir: Path
) -> list[EvalArm]:
    """The arms each of whose corpus batches has a row with a ready outcome."""
    rows = read_jsonl(out_dir / corpus.calls_file)
    outcomes = {
        (str(row.get(corpus.case_key)), str(row.get("arm"))): str(row.get("outcome"))
        for row in rows
    }
    ready: list[EvalArm] = []
    for arm in arms:
        blocked = [
            batch.case_id
            for batch in corpus.builder.batches(arm)
            if outcomes.get((batch.case_id, arm.name)) not in corpus.ready_outcomes
        ]
        if blocked:
            logger.warning(
                "model_eval_corpus_incomplete", arm=arm.name, batches=len(blocked)
            )
            continue
        if corpus.check_ready is not None:
            problem = corpus.check_ready(
                arm, [row for row in rows if row.get("arm") == arm.name]
            )
            if problem is not None:
                logger.warning(
                    "model_eval_corpus_unusable", arm=arm.name, problem=problem
                )
                continue
        ready.append(arm)
    return ready


def run_stage(
    stage: EvalStage,
    arms: list[EvalArm],
    out_dir: Path,
    *,
    settings: Mapping[str, Any] | None = None,
    labels: Any = None,
) -> dict[str, Any]:
    """Run every arm of *stage* on every case, then score what is on disk.

    *settings* are run-wide values recorded on every call row (on corpus batch
    rows, the ones :attr:`~.contract.CorpusStep.settings` names); a resume
    under a different value is refused. *labels* is
    passed to the scorer as is. With a :attr:`~.contract.EvalStage.corpus`
    step, every arm's pending batches run first, and an arm's cases run only
    once its corpus is complete.

    Raises:
        EvalConfigError: the output directory is unusable, an arm's recorded
            fingerprint or a run setting changed, or a client cannot be built.
    """
    run_settings = dict(settings or {})
    prepare_output_dir(out_dir, private_data=stage.private_data)
    loop = _Loop.of_stage(stage)
    corpus_loop = None if stage.corpus is None else _Loop.of_corpus(stage, stage.corpus)
    corpus_settings = run_settings
    if stage.corpus is not None and stage.corpus.settings is not None:
        kept = stage.corpus.settings
        corpus_settings = {k: v for k, v in run_settings.items() if k in kept}
    # Every refusal comes before any call, the corpus file's included.
    recorded: dict[str, list[dict[str, Any]]] = {}
    for each, each_settings in ((loop, run_settings), (corpus_loop, corpus_settings)):
        if each is None:
            continue
        rows = read_jsonl(out_dir / each.calls_file)
        refuse_changed_arms(rows, arms, hint=stage.fingerprint_hint)
        refuse_changed_settings(rows, each_settings)
        recorded[each.calls_file] = rows

    ready_arms = arms
    if stage.corpus is not None and corpus_loop is not None:
        corpus = stage.corpus
        corpus_done = _done(recorded[corpus_loop.calls_file], corpus_loop.case_key)

        def pending_batches() -> _Pending:
            for arm in arms:
                for batch in corpus.builder.batches(arm):
                    if (batch.case_id, arm.name) in corpus_done:
                        continue
                    yield arm, batch, corpus.runner.prepare(batch)

        _drive(corpus_loop, arms, pending_batches(), out_dir, corpus_settings)
        ready_arms = _corpus_ready_arms(corpus, arms, out_dir)

    done = _done(recorded[loop.calls_file], stage.case_key)

    def pending_cases() -> _Pending:
        for case in stage.builder.cases():
            pending = [
                arm for arm in ready_arms if (case.case_id, arm.name) not in done
            ]
            if not pending:
                continue
            prepared = stage.runner.prepare(case)
            for arm in pending:
                yield arm, case, prepared

    _drive(loop, ready_arms, pending_cases(), out_dir, run_settings)
    return stage.scorer.score(out_dir, arms, labels)
