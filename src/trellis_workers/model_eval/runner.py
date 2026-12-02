"""The shared loop: every arm on every case, resumable, rows on disk.

:func:`run_stage` drives an :class:`~.contract.EvalStage`:

1. prepares the output directory (0700, refused inside a git work tree);
2. reads the calls file and refuses to resume onto rows recorded under a
   different arm fingerprint or a different run setting;
3. for each case with an arm still pending, prepares it once, then for each
   pending arm builds a client (per call or per arm, as the stage says) and
   runs it;
4. appends the stage's detail rows first and the call row last, because the
   call row is what marks the ``(case, arm)`` pair done: a re-run skips every
   pair that has one, failures included (delete the row to retry it);
5. hands the output directory to the stage's scorer.

With every arm at ``concurrency: 1`` the loop is serial and writes rows in
case order. When any arm has a higher limit, every arm gets its own thread
pool of its own size and calls are handed to the pools without waiting, so
an arm whose pool is full never holds up another arm. Rows then land in
completion order, and only the calling thread writes them. Each arm's first
client is built on the calling thread, so an arm that cannot build one fails
the run before any of its calls is made; under ``per_call`` the later
clients are built on the arm's worker thread, one per call.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
from typing import Any

import structlog

from trellis_workers.model_eval.contract import (
    CORE_CALL_COLUMNS,
    COST_COLUMN,
    CallResult,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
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


def build_call_row(
    stage: EvalStage,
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

    def __init__(self, stage: EvalStage, out_dir: Path) -> None:
        self._stage = stage
        self._calls = out_dir / stage.calls_file
        self._rows = None if stage.rows_file is None else out_dir / stage.rows_file

    def write(self, call: dict[str, Any], rows: list[dict[str, Any]] | None) -> None:
        if rows is not None and self._rows is not None:
            append_jsonl(self._rows, rows)
        append_jsonl(self._calls, [call])
        logger.info(
            "model_eval_call",
            stage=self._stage.name,
            arm=call["arm"],
            outcome=call["outcome"],
        )


_Rows = tuple[dict[str, Any], list[dict[str, Any]] | None]


def _one_call(
    stage: EvalStage,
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
    result = stage.runner.run(arm, case, prepared, client, attempt_id=attempt_id)
    call = build_call_row(stage, arm, case, attempt_id, result, settings)
    return call, result.rows


def run_stage(
    stage: EvalStage,
    arms: list[EvalArm],
    out_dir: Path,
    *,
    settings: Mapping[str, Any] | None = None,
    labels: Any = None,
) -> dict[str, Any]:
    """Run every arm of *stage* on every case, then score what is on disk.

    *settings* are run-wide values recorded on every call row; a resume under
    a different value is refused. *labels* is passed to the scorer as is.

    Raises:
        EvalConfigError: the output directory is unusable, an arm's recorded
            fingerprint or a run setting changed, or a client cannot be built.
    """
    run_settings = dict(settings or {})
    prepare_output_dir(out_dir, private_data=stage.private_data)
    recorded = read_jsonl(out_dir / stage.calls_file)
    refuse_changed_arms(recorded, arms, hint=stage.fingerprint_hint)
    refuse_changed_settings(recorded, run_settings)
    done = {(str(row.get(stage.case_key)), str(row.get("arm"))) for row in recorded}
    writer = _Writer(stage, out_dir)
    per_arm_clients: dict[str, Any] = {}
    built_once: set[str] = set()

    def client_for(arm: EvalArm, prepared: Any) -> Any:
        if not stage.runner.needs_client(prepared):
            return None
        if stage.client_scope == "per_arm":
            if arm.name not in per_arm_clients:
                per_arm_clients[arm.name] = stage.runner.build_client(arm)
            return per_arm_clients[arm.name]
        return stage.runner.build_client(arm)

    def pending_calls() -> Iterable[tuple[EvalArm, EvalCase, Any]]:
        for case in stage.builder.cases():
            pending = [arm for arm in arms if (case.case_id, arm.name) not in done]
            if not pending:
                continue
            prepared = stage.runner.prepare(case)
            for arm in pending:
                yield arm, case, prepared

    if not any(arm.concurrency > 1 for arm in arms):
        for arm, case, prepared in pending_calls():
            serial_client = client_for(arm, prepared)
            attempt_id = uuid.uuid4().hex
            writer.write(
                *_one_call(
                    stage, arm, case, prepared, serial_client, attempt_id, run_settings
                )
            )
        return stage.scorer.score(out_dir, arms, labels)

    pools = {
        arm.name: ThreadPoolExecutor(
            max_workers=arm.concurrency, thread_name_prefix=f"eval-{arm.name}"
        )
        for arm in arms
    }
    futures: list[Future[_Rows]] = []
    try:
        for arm, case, prepared in pending_calls():
            build: Callable[[], Any] | None = None
            client: Any = None
            needs = stage.runner.needs_client(prepared)
            if needs and stage.client_scope == "per_call" and arm.name in built_once:
                build = partial(stage.runner.build_client, arm)
            else:
                client = client_for(arm, prepared)
                if needs:
                    built_once.add(arm.name)
            attempt_id = uuid.uuid4().hex
            futures.append(
                pools[arm.name].submit(
                    _one_call,
                    stage,
                    arm,
                    case,
                    prepared,
                    client,
                    attempt_id,
                    run_settings,
                    build,
                )
            )
        for future in as_completed(futures):
            writer.write(*future.result())
    except BaseException:
        for pool in pools.values():
            pool.shutdown(wait=True, cancel_futures=True)
        raise
    for pool in pools.values():
        pool.shutdown(wait=True)
    return stage.scorer.score(out_dir, arms, labels)
