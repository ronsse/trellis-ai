"""Offline eval of local precedent distillation: does a trace teach a lesson?

``trellis-session-capture eval-precedent`` evaluates the one precedent call
production makes to a model per trace,
:func:`~trellis.learning.precedent_local.distill_trace_local` (the
``precedent_distill`` consumer behind ``trellis worker
distill-precedents-local``). It takes two private files the operator supplies
(none ships in the repo):

* a **sample** JSONL, one row per trace:
  ``{"id", "trace", "expected"}`` where ``trace`` is a whole
  :class:`~trellis.schemas.trace.Trace` as ``trellis ingest trace`` takes it,
  and ``expected`` is ``{"verdict": "lesson" | "no_lesson", "lessons": [...]}``.
  ``lessons`` is optional, and allowed only with ``lesson``: each entry is
  ``{"kind": "do" | "avoid", "terms": [...]}``, the direction of one lesson a
  human expects and words its text must carry. Optional: ``"sensitivity"``
  (``public``, ``internal``, ``confidential`` or ``restricted``), the label of
  the trace; and ``"metadata"`` (kept on the row, read by nothing). A bad row
  is refused by line and field, never by quoting it;
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), each arm ``kind: llm``,
  as the extraction stage takes it. Each arm runs production's
  ``distill_trace_local`` through a
  :class:`~trellis.learning.precedent_local.LocalModelRunner` built for the
  ``precedent_distill`` consumer from the arm's own ``llm:`` block, with an
  ``LLMClient`` built by the registry's provider code. The prompt, the strict
  parser, the restated-intent drop and the confidence cap are production's,
  unchanged. No store is opened and no event is written: the runner has no
  event log, so the ``MEMORY_OP_JUDGED`` production emits per call is not.

**What is scored, and why.** The call decides whether one run teaches a lesson
a later agent could reuse (its prompt: "most runs do not"), and in which
direction. A wrong ``lesson`` becomes a noise candidate in the governed
``precedent.candidate`` path; a wrong ``no_lesson`` loses the run. So the
primary figure is **verdict agreement as production records it**: a row reads
``lesson`` when the call left at least one record after production's own drops,
``no_lesson`` otherwise, against ``expected.verdict``; with ``accuracy`` (a
bootstrap 95% interval as the embeddings stage computes it), the 2x2
``confusion[expected][predicted]`` and the two costly errors, ``false_lesson``
and ``missed_lesson``, each a count, a ``rate`` over scored rows and a
``false_positive_rate`` over the scored rows that did not expect that verdict.
``model_verdict_accuracy`` scores the model's own reply before the drops.
Where ``expected.lessons`` is given, ``lessons`` matches records to expected
lessons one to one: a record matches when its kind is the lesson's and every
term appears, case-folded, in its action, trigger or because text;
``precision`` is matched records over records, ``recall`` matched lessons over
expected lessons, both over the rows that list lessons. Text overlap is a
floor, not a judge of wording: it asks that the lesson is about the right
thing in the right direction.

A reply the strict parser refuses is ``failed`` (``unparsed``) and not scored,
like a call that raised (``error``, or ``timeout``). Production records
nothing for either, so ``accuracy_as_served`` reads every failed row as
``no_lesson``. A trace production would not send (the deterministic tier
already covers it, or it says nothing beyond its intent) is ``skipped``, with
the reason, and never reaches a model.

**Egress.** A row reaches an arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, the route local only when the arm says ``local: true``, read through
:meth:`~trellis.llm.egress.EgressGate.for_route`. A row with no label is judged
``restricted``. Production then refuses any route not declared local for this
consumer, whatever the label (``RouteNotLocalError``), before any call, and
its worker stops on that refusal. So does this stage: an arm not declared
``local: true`` is refused before any row runs, since it would withhold every
row and leave none common to every arm. The ``RouteNotLocalError`` catch stays
as a second line (a row would read ``withheld``, ``route_not_local``).

Output, in a directory refused inside a git work tree: ``calls.jsonl`` (one
row per arm and sample row, with the records' text) and ``summary-<arm>.json``.
A resume refuses a changed sample file or a changed arm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import structlog
from pydantic import Field, model_validator

from trellis.core.base import TrellisModel
from trellis.learning.precedent_local import (
    LocalModelRunner,
    RouteNotLocalError,
    distill_trace_local,
)
from trellis.llm.egress import may_reach_route
from trellis.llm.routing import LLMConsumer
from trellis.schemas.classification import Sensitivity
from trellis.schemas.precedent_record import ActionKind
from trellis.schemas.trace import Trace
from trellis_workers.model_eval.contract import (
    OUTCOME_FAILED,
    OUTCOME_OK,
    OUTCOME_SKIPPED,
    OUTCOME_WITHHELD,
    CallResult,
    EvalCase,
    EvalConfigError,
    EvalStage,
    describe_unusable_file,
)
from trellis_workers.model_eval.embeddings import bootstrap_ci, file_sha256
from trellis_workers.model_eval.extraction import (
    EGRESS_REASON_LABEL,
    FAILURE_ERROR,
    UNLABELLED_AS,
    GuardedClient,
    LLMExtractionArm,
    _arm_registry,
    _usage,
    build_client_for,
    load_arms,
    refuse_arm_max_tokens,
    route_is_local,
)
from trellis_workers.model_eval.files import read_jsonl, write_private
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import core_summary, mean, outcome_counts, rate

if TYPE_CHECKING:
    from trellis.llm import LLMClient

logger = structlog.get_logger(__name__)

DEFAULT_TIMEOUT_S = 60.0
CALLS_FILE = "calls.jsonl"

LESSON = "lesson"
NO_LESSON = "no_lesson"
#: The verdicts, in the order every matrix and table lists them.
VERDICTS: tuple[str, ...] = (LESSON, NO_LESSON)

#: Production's own outcome for a reply its strict parser refused.
FAILURE_UNPARSED = "unparsed"
FAILURE_TIMEOUT = "timeout"
#: Production refuses a route not declared local for this consumer.
EGRESS_REASON_ROUTE = "route_not_local"

#: Outcomes whose rows are scored: the model replied in the documented shape.
SCORED_OUTCOMES = frozenset({OUTCOME_OK})

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class ExpectedLesson(TrellisModel):
    """One lesson a human expects: its direction and words its text must carry."""

    kind: ActionKind
    terms: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _no_blank_term(self) -> ExpectedLesson:
        if any(not term.strip() for term in self.terms):
            msg = "a term is blank"
            raise ValueError(msg)
        return self


class ExpectedDistill(TrellisModel):
    """Whether the trace teaches a lesson, and optionally which."""

    verdict: Literal["lesson", "no_lesson"]
    lessons: list[ExpectedLesson] = Field(default_factory=list)

    @model_validator(mode="after")
    def _lessons_only_with_lesson(self) -> ExpectedDistill:
        if self.lessons and self.verdict != LESSON:
            msg = "lessons are allowed only with verdict lesson"
            raise ValueError(msg)
        return self


class PrecedentSample(TrellisModel):
    """One trace and the verdict a human expects the distiller to give it."""

    id: str = Field(min_length=1)
    trace: Trace
    expected: ExpectedDistill
    sensitivity: Sensitivity | None = None
    #: Kept on the row; the distiller reads only ``trace``.
    metadata: dict[str, Any] = Field(default_factory=dict)


#: The arm is the extraction stage's: one LLM, built as the registry builds it,
#: read by the extraction stage's ``load_arms``.
LLMPrecedentArm = LLMExtractionArm

__all__ = ["LLMPrecedentArm", "eval_precedent_main", "load_arms", "run_eval"]

_FINGERPRINT_HINT = " (kind, model, base_url, provider, local or reasoning_effort)"


def load_sample(path: Path) -> list[PrecedentSample]:
    """Read the sample JSONL; a duplicate id is refused.

    A refusal names the line and the field, never a value: the rows are
    private text.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"sample file {path} is not readable: {describe_unusable_file(exc)}"
        raise EvalConfigError(msg) from None
    rows: list[PrecedentSample] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = PrecedentSample.model_validate(json.loads(line))
        except ValueError as exc:
            msg = (
                f"sample file {path} line {number} is not a sample row: "
                f"{describe_unusable_file(exc, model=PrecedentSample)}"
            )
            raise EvalConfigError(msg) from None
        if row.id in seen:
            msg = f"sample file {path} line {number}: duplicate id"
            raise EvalConfigError(msg)
        seen.add(row.id)
        rows.append(row)
    if not rows:
        msg = f"sample file {path} has no rows"
        raise EvalConfigError(msg)
    return rows


# ---------------------------------------------------------------------------
# Routes and clients: the extraction stage's, on the precedent_distill consumer
# ---------------------------------------------------------------------------


def arm_route_is_local(arm: LLMPrecedentArm) -> bool:
    """Whether the arm's ``precedent_distill`` route is declared local."""
    return route_is_local(arm, LLMConsumer.PRECEDENT_DISTILL)


def build_arm_client(arm: LLMPrecedentArm) -> LLMClient:
    """The arm's ``LLMClient`` for the ``precedent_distill`` consumer.

    An unset ``api_key_env`` variable is refused before the registry runs.
    """
    return build_client_for(arm, LLMConsumer.PRECEDENT_DISTILL)


# ---------------------------------------------------------------------------
# Running one arm on one row
# ---------------------------------------------------------------------------


def _record_view(record: Any) -> dict[str, Any]:
    return {
        "kind": record.action.kind,
        "action": record.action.text,
        "trigger": record.situation.trigger,
        "because": record.because,
        "confidence": record.confidence,
    }


def distill_with_llm(
    row: PrecedentSample,
    client: LLMClient,
    *,
    arm: LLMPrecedentArm,
    local: bool,
    timeout: float,
) -> CallResult:
    """Production's local distiller on one trace, once its label admits the route."""
    # The predicate itself, so the egress rule sees it in this module.
    if not may_reach_route(row.sensitivity or UNLABELLED_AS, local=local):
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_LABEL}
        )
    guarded = GuardedClient(client, timeout=timeout)
    runner = LocalModelRunner.for_consumer(
        _arm_registry(arm),
        LLMConsumer.PRECEDENT_DISTILL,
        client=guarded,
        model=arm.model,
        document_store=None,
        event_log=None,
    )
    try:
        result = asyncio.run(distill_trace_local(runner, row.trace))
    except RouteNotLocalError:
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_ROUTE}
        )
    except Exception as exc:
        # GRACEFUL-DEGRADATION: production counts a raised call as an error and
        # records nothing; here it is this row's outcome, by class name only.
        error = guarded.error_class or type(exc).__name__
        kind = FAILURE_TIMEOUT if error == "TimeoutError" else FAILURE_ERROR
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={"failure_kind": kind, "error": error},
        )
    if result.outcome == "skipped":
        return CallResult(OUTCOME_SKIPPED, columns={"skips": list(result.skips)})
    reported = guarded.last.model if guarded.last is not None else None
    if result.outcome == FAILURE_UNPARSED:
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={"failure_kind": FAILURE_UNPARSED, "model_id": reported},
        )
    return CallResult(
        OUTCOME_OK,
        _usage(guarded),
        columns={
            "verdict": result.outcome,
            "kept": len(result.records),
            "records": [_record_view(r) for r in result.records],
            "skips": list(result.skips),
            "model_id": reported,
        },
    )


class PrecedentSamples:
    """The sample rows, in file order; ``id`` is the resume key."""

    def __init__(self, rows: Sequence[PrecedentSample]) -> None:
        self._rows = list(rows)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(row.id, row) for row in self._rows]


ClientBuilder = Callable[[LLMPrecedentArm], "LLMClient"]


class PrecedentRunner:
    """Runs one arm on one sample row."""

    def __init__(
        self,
        locality: Mapping[str, bool],
        build: ClientBuilder,
        *,
        timeout: float,
    ) -> None:
        self._locality = locality
        self._build = build
        self._timeout = timeout

    def prepare(self, case: EvalCase) -> PrecedentSample:
        source: PrecedentSample = case.source
        return source

    def needs_client(self, prepared: Any) -> bool:
        del prepared
        return True

    def build_client(self, arm: LLMPrecedentArm) -> Any:
        return self._build(arm)

    def run(
        self,
        arm: LLMPrecedentArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del case, attempt_id
        return distill_with_llm(
            prepared,
            client,
            arm=arm,
            local=self._locality[arm.name],
            timeout=self._timeout,
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _costly_error(pairs: Sequence[tuple[str, str]], verdict: str) -> dict[str, Any]:
    """A wrong *verdict*: predicted it, expected the other."""
    wrong = sum(1 for want, got in pairs if got == verdict and want != verdict)
    other = sum(1 for want, _got in pairs if want != verdict)
    return {
        "count": wrong,
        "rate": rate(wrong, len(pairs)),
        "false_positive_rate": rate(wrong, other),
    }


def _matches(record: Mapping[str, Any], lesson: ExpectedLesson) -> bool:
    if record.get("kind") != lesson.kind:
        return False
    text = " ".join(
        str(record.get(part) or "") for part in ("action", "trigger", "because")
    ).casefold()
    return all(term.strip().casefold() in text for term in lesson.terms)


def match_lessons(
    records: Sequence[Mapping[str, Any]], lessons: Sequence[ExpectedLesson]
) -> int:
    """The most expected lessons distinct records can match, one record to one lesson.

    A maximum bipartite matching (augmenting paths), so the count does not
    depend on the order of the records or the lessons: a record that fits two
    lessons is given to the one no other record can take.
    """
    edges = [
        [index for index, record in enumerate(records) if _matches(record, lesson)]
        for lesson in lessons
    ]
    owner: dict[int, int] = {}  # record index -> lesson index

    def assign(lesson: int, seen: set[int]) -> bool:
        for index in edges[lesson]:
            if index in seen:
                continue
            seen.add(index)
            if index not in owner or assign(owner[index], seen):
                owner[index] = lesson
                return True
        return False

    return sum(1 for lesson in range(len(lessons)) if assign(lesson, set()))


#: One scored row: (expected, recorded verdict, model verdict, records, lessons).
ScoredRow = tuple[str, str, str, Sequence[Mapping[str, Any]], Sequence[ExpectedLesson]]


def precedent_metrics(rows: Sequence[ScoredRow]) -> dict[str, Any]:
    """Verdict agreement, the costly errors and lesson matching over scored rows."""
    pairs = [(want, got) for want, got, _m, _r, _l in rows]
    hits = [1.0 if want == got else 0.0 for want, got in pairs]
    model_hits = [1.0 if want == said else 0.0 for want, _g, said, _r, _l in rows]
    confusion = {want: dict.fromkeys(VERDICTS, 0) for want in VERDICTS}
    for want, got in pairs:
        confusion[want][got] += 1
    listed = [(records, lessons) for _w, _g, _m, records, lessons in rows if lessons]
    matched = sum(match_lessons(records, lessons) for records, lessons in listed)
    predicted = sum(len(records) for records, _lessons in listed)
    expected = sum(len(lessons) for _records, lessons in listed)
    return {
        "rows": len(rows),
        "correct": int(sum(hits)),
        "accuracy": {"mean": mean(hits), "ci95": bootstrap_ci(hits)},
        "model_verdict_accuracy": mean(model_hits),
        "confusion": confusion,
        "false_lesson": _costly_error(pairs, LESSON),
        "missed_lesson": _costly_error(pairs, NO_LESSON),
        "lessons": {
            "rows": len(listed),
            "expected": expected,
            "predicted": predicted,
            "matched": matched,
            "precision": rate(matched, predicted),
            "recall": rate(matched, expected),
        },
    }


def _recorded(call: Mapping[str, Any]) -> str:
    """The verdict as production records it: a kept record is a lesson."""
    return LESSON if int(call.get("kept") or 0) > 0 else NO_LESSON


def _as_served(
    sample: Mapping[str, PrecedentSample],
    scored: Sequence[Mapping[str, Any]],
    failed: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Accuracy with every failed call read as the nothing production records."""
    hits: list[float] = []
    for call in scored:
        want = sample[str(call["case_id"])].expected.verdict
        hits.append(1.0 if _recorded(call) == want else 0.0)
    for call in failed:
        want = sample[str(call["case_id"])].expected.verdict
        hits.append(1.0 if want == NO_LESSON else 0.0)
    return {"mean": mean(hits), "ci95": bootstrap_ci(hits), "rows": len(hits)}


class PrecedentScorer:
    """Per-arm verdict agreement, lesson matching and failures, with core figures."""

    def __init__(self, sample: Sequence[PrecedentSample]) -> None:
        self._sample = {row.id: row for row in sample}

    def _sample_block(self) -> dict[str, Any]:
        rows = list(self._sample.values())
        return {
            "rows": len(rows),
            "unlabelled": sum(1 for row in rows if row.sensitivity is None),
            "expected": {
                verdict: sum(1 for row in rows if row.expected.verdict == verdict)
                for verdict in VERDICTS
            },
            "with_lessons": sum(1 for row in rows if row.expected.lessons),
        }

    def _metrics(self, scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        rows: list[ScoredRow] = []
        for call in scored:
            want = self._sample[str(call["case_id"])].expected
            rows.append(
                (
                    want.verdict,
                    _recorded(call),
                    str(call.get("verdict")),
                    list(call.get("records") or []),
                    want.lessons,
                )
            )
        return precedent_metrics(rows)

    def score(
        self,
        out_dir: Path,
        arms: Sequence[LLMPrecedentArm],
        labels: Any = None,
    ) -> dict[str, Any]:
        del labels
        calls = [
            c
            for c in read_jsonl(out_dir / CALLS_FILE)
            if str(c.get("case_id")) in self._sample
        ]
        summaries: dict[str, Any] = {}
        scored_by_arm: dict[str, list[dict[str, Any]]] = {}
        for arm in arms:
            mine = [c for c in calls if c.get("arm") == arm.name]
            scored = [
                c
                for c in mine
                if c.get("outcome") in SCORED_OUTCOMES and c.get("verdict") in VERDICTS
            ]
            scored_by_arm[arm.name] = scored
            failed = [c for c in mine if c.get("outcome") == OUTCOME_FAILED]
            withheld = [c for c in mine if c.get("outcome") == OUTCOME_WITHHELD]
            skipped = [c for c in mine if c.get("outcome") == OUTCOME_SKIPPED]
            summaries[arm.name] = {
                **core_summary(arm, mine, completed_outcomes=SCORED_OUTCOMES),
                "kind": arm.kind,
                "model": arm.model,
                "local": arm.local,
                "rows_scored": len(scored),
                "failure_kinds": outcome_counts(
                    failed, lambda c: str(c.get("failure_kind"))
                ),
                "egress_reasons": outcome_counts(
                    withheld, lambda c: str(c.get("egress_reason"))
                ),
                "skip_reasons": outcome_counts(
                    [
                        {"reason": reason}
                        for c in skipped
                        for reason in c.get("skips") or []
                    ],
                    lambda c: str(c["reason"]),
                ),
                "dropped": outcome_counts(
                    [
                        {"reason": reason}
                        for c in scored
                        for reason in c.get("skips") or []
                    ],
                    lambda c: str(c["reason"]),
                ),
                "accuracy_as_served": _as_served(self._sample, scored, failed),
                **self._metrics(scored),
            }
        common = _common_ids(scored_by_arm)
        for name, summary in summaries.items():
            summary["common"] = self._metrics(
                [c for c in scored_by_arm[name] if c.get("case_id") in common]
            )
            write_private(
                out_dir / f"summary-{name}.json",
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
            )
        return {
            "output_dir": str(out_dir),
            "sample": self._sample_block(),
            "common_rows": len(common),
            "arms": summaries,
        }


def _common_ids(scored_by_arm: Mapping[str, Sequence[Mapping[str, Any]]]) -> set[str]:
    """The row ids every arm scored: the one set arms compare on."""
    shared: set[str] | None = None
    for scored in scored_by_arm.values():
        ids = {str(c.get("case_id")) for c in scored}
        shared = ids if shared is None else shared & ids
    return shared or set()


def run_eval(
    sample_path: Path,
    arms: Sequence[LLMPrecedentArm],
    out_dir: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the sample; return the report.

    *build_client* replaces the registry-built ``LLMClient`` (tests pass a
    fake); the guard, the runner, the distiller, its prompt and its parser are
    unchanged.
    """
    refuse_arm_max_tokens(arms, "eval-precedent")
    sample = load_sample(sample_path)
    locality = {arm.name: arm_route_is_local(arm) for arm in arms}
    hosted = [name for name, local in locality.items() if not local]
    if hosted:
        # Production stops the same way (the worker's EXIT_POLICY): a hosted
        # arm would withhold every row and leave no row common to every arm.
        msg = (
            f"arm {hosted[0]!r} is not declared local: the precedent_distill "
            "consumer refuses non-local routes, so this stage runs local arms only"
        )
        raise EvalConfigError(msg)
    stage = EvalStage(
        name="precedent",
        builder=PrecedentSamples(sample),
        runner=PrecedentRunner(
            locality,
            build_arm_client if build_client is None else build_client,
            timeout=timeout,
        ),
        scorer=PrecedentScorer(sample),
        case_key="case_id",
        calls_file=CALLS_FILE,
        # distill_trace_local is async and each call runs its own event loop
        # (asyncio.run), so a client is built per call, as the extraction eval does.
        client_scope="per_call",
        private_data="the sample traces and each arm's lessons",
        fingerprint_hint=_FINGERPRINT_HINT,
    )
    settings = {"sample_sha256": file_sha256(sample_path)}
    return run_stage(stage, list(arms), out_dir, settings=settings)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        msg = f"must be a positive number, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return number


def _metrics_line(label: str, view: Mapping[str, Any]) -> str:
    lessons = view["lessons"]
    return (
        f"  {label} ({view['rows']}): accuracy={view['accuracy']['mean']} "
        f"ci95={view['accuracy']['ci95']} "
        f"false_lesson={view['false_lesson']['count']} "
        f"missed_lesson={view['missed_lesson']['count']} "
        f"lesson_precision={lessons['precision']} lesson_recall={lessons['recall']}"
    )


def _text_report(report: Mapping[str, Any]) -> str:
    sample = report["sample"]
    expected = " ".join(f"{k}={v}" for k, v in sample["expected"].items())
    lines = [
        (
            f"sample: {sample['rows']} rows ({sample['unlabelled']} unlabelled); "
            f"expected {expected}; {sample['with_lessons']} list lessons"
        ),
        f"common rows (scored by every arm): {report['common_rows']}",
    ]
    for name, arm in sorted(report["arms"].items()):
        outcomes = " ".join(f"{k}={v}" for k, v in arm["outcomes"].items())
        failures = " ".join(f"{k}={v}" for k, v in arm["failure_kinds"].items())
        lines.append(
            f"{name} ({arm['kind']}): {outcomes} failures: {failures or 'none'} "
            f"accuracy_as_served={arm['accuracy_as_served']['mean']} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
        lines.append(_metrics_line("own", arm))
        lines.append(_metrics_line("common", arm["common"]))
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_precedent_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-precedent``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-precedent",
        description=(
            "Run production's local precedent distiller once per arm on each "
            "sample trace and score its lesson/no_lesson verdict and lessons "
            "against the expected ones; write rows and summaries, never to a store."
        ),
    )
    parser.add_argument("--sample", type=Path, required=True, help="sample JSONL")
    parser.add_argument(
        "--arms", type=Path, required=True, help="YAML or JSON arm file"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output directory; refused inside a git work tree",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        help="per model call, seconds",
    )
    parser.add_argument("--format", dest="output_format", choices=("json", "text"))
    args = parser.parse_args(argv)
    output_format = args.output_format or "json"
    report: dict[str, Any] | None = None
    error: str | None = None
    try:
        arms = load_arms(args.arms)
        report = run_eval(args.sample, arms, args.output, timeout=args.timeout)
    except EvalConfigError as exc:
        error = str(exc)
    exit_code = EXIT_CONFIG if error is not None else EXIT_OK
    if error is not None:
        sys.stderr.write(f"eval-precedent: {error}\n")
        if output_format == "json":
            payload = {"status": "error", "error": error}
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    elif report is not None:
        if output_format == "json":
            payload = {"status": "ok", **report}
            sys.stdout.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        else:
            sys.stdout.write(_text_report(report))
    return exit_code
