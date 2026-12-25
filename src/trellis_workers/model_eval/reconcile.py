"""Offline eval of reconcile: does each arm give the verdict a human expected?

``trellis-session-capture eval-reconcile`` takes two private files the
operator supplies (none ships in the repo):

* a **sample** JSONL, one row per pair of memories:
  ``{"id", "new", "candidate", "expected"}`` where ``new`` is the incoming
  memory's text, ``candidate`` the stored near-duplicate's text and
  ``expected`` one of ``ADD``, ``UPDATE``, ``SUPERSEDE`` or ``NOOP`` in any
  case. Optional: ``"sensitivity"`` (``public``, ``internal``,
  ``confidential`` or ``restricted``), the label of the *pair* (production
  asks the predicate of both texts, so give the higher of the two);
  ``"similarity"`` (0 to 1, default :data:`DEFAULT_SIMILARITY`, the MinHash
  index's default threshold and so the lowest score production hands the
  judge), which the production prompt prints; and ``"metadata"`` (kept on
  the row, read by nothing). An unknown label is refused by line and field,
  never by quoting the row;
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), each arm ``kind: llm``,
  as the extraction stage takes it: production's reconcile judge,
  :func:`~trellis.mcp.reconcile.judge_reconcile`, called as ``save_memory``
  calls it (``_compute_reconcile_outcome``: the new text, a
  :class:`~trellis.mcp.reconcile.ReconcileCandidate`, a timeout and a model
  id), with an ``LLMClient`` built for the arm by the registry's own provider
  code. The prompt (:func:`~trellis.mcp.reconcile.build_reconcile_messages`)
  and the parser (:func:`~trellis.mcp.reconcile.parse_verdict`) are
  production's, unchanged.

``judge_reconcile`` itself reads no store and emits no event: the
``MEMORY_OP_JUDGED`` and ``RECONCILE_DEGRADED`` events are the caller's, and
this stage makes neither. It logs, so the arm's client is wrapped in the
extraction stage's :class:`~trellis_workers.model_eval.extraction.GuardedClient`
with no timeout of its own: an error reaches ``judge_reconcile`` as its class
name only, and ``judge_reconcile``'s own timeout still tells a timeout from a
model error.

**What is scored.** A call whose judge returned a model verdict is ``ok`` and
scored. A call that fell back (``judge_reconcile``'s ``fallback=True``:
``timeout``, ``model_error`` for a call that raised, ``malformed_response``
for a reply the parser refused) is ``failed`` and counted by
``fallback_reason``, not scored, because production stores a fallback as a
plain ADD the model did not choose. ``accuracy_as_served`` counts those rows
as ADD, as production serves them. A ``withheld`` row is counted and not
scored.

Per arm: ``accuracy`` (the mean of per-row 0/1, with a bootstrap 95% interval
computed as the embeddings stage computes it); the 4x4 ``confusion`` matrix,
``confusion[expected][predicted]``; ``precision`` and ``recall`` per verdict;
the two costly errors, ``wrong_supersede`` (predicted SUPERSEDE, expected
anything else: it would hide a current fact) and ``wrong_noop`` (predicted
NOOP, expected anything else: it would drop a new fact), each as a count, a
``rate`` over the scored rows and a ``false_positive_rate`` over the scored
rows that did not expect that verdict; and the mean model ``confidence`` of
correct and of incorrect verdicts. An empty denominator is ``null``. A
``common`` block repeats the verdict figures over the rows every arm scored.

**Egress.** A row reaches an arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, and the route is local only when the arm says ``local: true``, read
through :meth:`~trellis.llm.egress.EgressGate.for_route` as production reads
``llm.local`` for the reconcile consumer. A row with no label is judged
``restricted``, so an unlabelled row reaches only a local route.

Output, in a directory refused inside a git work tree: ``calls.jsonl`` (one
row per arm and sample row, with the verdict) and ``summary-<arm>.json``. A
resume refuses a changed sample file or a changed arm.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import Field, field_validator

from trellis.core.base import TrellisModel
from trellis.core.write_config import DEFAULT_RECONCILE_COMPLETION_TOKENS
from trellis.llm.egress import may_reach_route
from trellis.llm.routing import LLMConsumer
from trellis.mcp.reconcile import (
    ReconcileCandidate,
    ReconcileDecision,
    ReconcileOutcome,
    judge_reconcile,
)
from trellis.schemas.classification import Sensitivity
from trellis_workers.model_eval.contract import (
    OUTCOME_FAILED,
    OUTCOME_OK,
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
    _usage,
    build_client_for,
    load_arms,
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

#: The similarity a row without one is shown at: ``MinHashIndex``'s default
#: threshold, the lowest score production's near-duplicate scan hands on.
DEFAULT_SIMILARITY = 0.85

#: The verdicts, in the order every matrix and table lists them.
VERDICTS: tuple[str, ...] = tuple(d.value for d in ReconcileDecision)

#: Outcomes whose rows are scored: the judge returned a model verdict.
SCORED_OUTCOMES = frozenset({OUTCOME_OK})

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class ReconcileSample(TrellisModel):
    """One pair of memories and the verdict a human expects for it."""

    id: str = Field(min_length=1)
    #: The incoming memory's text.
    new: str = Field(min_length=1)
    #: The stored near-duplicate's text.
    candidate: str = Field(min_length=1)
    expected: ReconcileDecision
    similarity: float = Field(default=DEFAULT_SIMILARITY, ge=0.0, le=1.0)
    sensitivity: Sensitivity | None = None
    #: Kept on the row; the judge reads only ``new`` and ``candidate``.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("expected", mode="before")
    @classmethod
    def _label_in_any_case(cls, value: Any) -> Any:
        # The enum's own refusal lists the allowed values and, with
        # include_input=False, never the row's.
        return value.strip().lower() if isinstance(value, str) else value


#: The arm is the extraction stage's: one LLM, built as the registry builds it,
#: read by the extraction stage's ``load_arms``.
LLMReconcileArm = LLMExtractionArm

__all__ = ["LLMReconcileArm", "eval_reconcile_main", "load_arms", "run_eval"]

_FINGERPRINT_HINT = (
    " (kind, model, base_url, provider, local, reasoning_effort or max_tokens)"
)


def load_sample(path: Path) -> list[ReconcileSample]:
    """Read the sample JSONL; a duplicate id is refused.

    A refusal names the line and the field, never a value: the rows are
    private text.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"sample file {path} is not readable: {describe_unusable_file(exc)}"
        raise EvalConfigError(msg) from None
    rows: list[ReconcileSample] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = ReconcileSample.model_validate(json.loads(line))
        except ValueError as exc:
            msg = (
                f"sample file {path} line {number} is not a sample row: "
                f"{describe_unusable_file(exc, model=ReconcileSample)}"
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
# Routes and clients: the extraction stage's, on the reconcile consumer
# ---------------------------------------------------------------------------


def arm_route_is_local(arm: LLMReconcileArm) -> bool:
    """Whether the arm's reconcile route is declared local, as production reads it."""
    return route_is_local(arm, LLMConsumer.RECONCILE)


def build_arm_client(arm: LLMReconcileArm) -> LLMClient:
    """The arm's ``LLMClient`` for the reconcile consumer, built by the registry.

    An unset ``api_key_env`` variable is refused before the registry runs.
    """
    return build_client_for(arm, LLMConsumer.RECONCILE)


# ---------------------------------------------------------------------------
# Running one arm on one row
# ---------------------------------------------------------------------------


def judge_with_llm(
    row: ReconcileSample,
    client: LLMClient,
    *,
    model_id: str,
    local: bool,
    timeout: float,
    max_tokens: int = DEFAULT_RECONCILE_COMPLETION_TOKENS,
) -> CallResult:
    """Production's reconcile judge on one pair, once its label admits the route.

    ``max_tokens`` is the completion budget sent; the default is production's.
    """
    # The predicate itself, not the extraction module's ``may_send`` wrapper,
    # so the egress rule sees it in this module.
    if not may_reach_route(row.sensitivity or UNLABELLED_AS, local=local):
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_LABEL}
        )
    guarded = GuardedClient(client, timeout=None)
    candidate = ReconcileCandidate(
        doc_id=row.id, content=row.candidate, similarity=row.similarity
    )
    try:
        outcome: ReconcileOutcome = judge_reconcile(
            guarded,
            new_content=row.new,
            candidate=candidate,
            timeout=timeout,
            model_id=model_id,
            max_tokens=max_tokens,
        )
    except Exception as exc:
        # GRACEFUL-DEGRADATION: judge_reconcile catches every model problem
        # itself; anything past it is this row's outcome, by class name only.
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={"failure_kind": FAILURE_ERROR, "error": type(exc).__name__},
        )
    if outcome.fallback:
        reason = outcome.fallback_reason.value if outcome.fallback_reason else None
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={
                "failure_kind": reason,
                "fallback_reason": reason,
                "error": guarded.error_class,
            },
        )
    return CallResult(
        OUTCOME_OK,
        _usage(guarded),
        columns={
            "predicted": outcome.decision.value,
            "confidence": outcome.confidence,
            "model_id": outcome.model_id,
        },
    )


class ReconcileSamples:
    """The sample rows, in file order; ``id`` is the resume key."""

    def __init__(self, rows: Sequence[ReconcileSample]) -> None:
        self._rows = list(rows)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(row.id, row) for row in self._rows]


ClientBuilder = Callable[[LLMReconcileArm], "LLMClient"]


class ReconcileRunner:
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

    def prepare(self, case: EvalCase) -> ReconcileSample:
        source: ReconcileSample = case.source
        return source

    def needs_client(self, prepared: Any) -> bool:
        del prepared
        return True

    def build_client(self, arm: LLMReconcileArm) -> Any:
        return self._build(arm)

    def run(
        self,
        arm: LLMReconcileArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del case, attempt_id
        return judge_with_llm(
            prepared,
            client,
            model_id=arm.model,
            local=self._locality[arm.name],
            timeout=self._timeout,
            max_tokens=arm.completion_tokens(DEFAULT_RECONCILE_COMPLETION_TOKENS),
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _costly_error(pairs: Sequence[tuple[str, str]], verdict: str) -> dict[str, Any]:
    """A wrong *verdict*: predicted it, expected anything else."""
    wrong = sum(1 for want, got in pairs if got == verdict and want != verdict)
    other = sum(1 for want, _got in pairs if want != verdict)
    return {
        "count": wrong,
        "rate": rate(wrong, len(pairs)),
        "false_positive_rate": rate(wrong, other),
    }


def reconcile_metrics(
    rows: Sequence[tuple[str, str, float | None]],
) -> dict[str, Any]:
    """Verdict agreement over ``(expected, predicted, confidence)`` of scored rows."""
    pairs = [(want, got) for want, got, _c in rows]
    hits = [1.0 if want == got else 0.0 for want, got in pairs]
    confusion = {want: dict.fromkeys(VERDICTS, 0) for want in VERDICTS}
    for want, got in pairs:
        confusion[want][got] += 1
    per_verdict = {
        verdict: {
            "expected": sum(confusion[verdict].values()),
            "predicted": sum(confusion[want][verdict] for want in VERDICTS),
            "precision": rate(
                confusion[verdict][verdict],
                sum(confusion[want][verdict] for want in VERDICTS),
            ),
            "recall": rate(
                confusion[verdict][verdict], sum(confusion[verdict].values())
            ),
        }
        for verdict in VERDICTS
    }
    right = [c for (want, got, c) in rows if want == got and c is not None]
    wrong = [c for (want, got, c) in rows if want != got and c is not None]
    return {
        "rows": len(rows),
        "correct": int(sum(hits)),
        "accuracy": {"mean": mean(hits), "ci95": bootstrap_ci(hits)},
        "confusion": confusion,
        "per_verdict": per_verdict,
        "wrong_supersede": _costly_error(pairs, ReconcileDecision.SUPERSEDE.value),
        "wrong_noop": _costly_error(pairs, ReconcileDecision.NOOP.value),
        "confidence": {"correct": mean(right), "incorrect": mean(wrong)},
    }


def _as_served(
    sample: Mapping[str, ReconcileSample],
    scored: Sequence[Mapping[str, Any]],
    fallbacks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Accuracy with every fallback read as the ADD production stores it as."""
    hits: list[float] = []
    for call in scored:
        want = sample[str(call["case_id"])].expected.value
        hits.append(1.0 if call.get("predicted") == want else 0.0)
    for call in fallbacks:
        want = sample[str(call["case_id"])].expected.value
        hits.append(1.0 if want == ReconcileDecision.ADD.value else 0.0)
    return {"mean": mean(hits), "ci95": bootstrap_ci(hits), "rows": len(hits)}


class ReconcileScorer:
    """Per-arm verdict agreement, the costly errors and fallbacks, with core figures."""

    def __init__(self, sample: Sequence[ReconcileSample]) -> None:
        self._sample = {row.id: row for row in sample}

    def _sample_block(self) -> dict[str, Any]:
        rows = list(self._sample.values())
        return {
            "rows": len(rows),
            "unlabelled": sum(1 for row in rows if row.sensitivity is None),
            "expected": {
                verdict: sum(1 for row in rows if row.expected.value == verdict)
                for verdict in VERDICTS
            },
        }

    def _metrics(self, scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return reconcile_metrics(
            [
                (
                    self._sample[str(call["case_id"])].expected.value,
                    str(call.get("predicted")),
                    call.get("confidence"),
                )
                for call in scored
            ]
        )

    def score(
        self,
        out_dir: Path,
        arms: Sequence[LLMReconcileArm],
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
                if c.get("outcome") in SCORED_OUTCOMES
                and c.get("predicted") in VERDICTS
            ]
            scored_by_arm[arm.name] = scored
            failed = [c for c in mine if c.get("outcome") == OUTCOME_FAILED]
            fallbacks = [c for c in failed if c.get("fallback_reason")]
            summaries[arm.name] = {
                **core_summary(arm, mine, completed_outcomes=SCORED_OUTCOMES),
                "kind": arm.kind,
                "model": arm.model,
                "local": arm.local,
                "rows_scored": len(scored),
                "fallbacks": outcome_counts(
                    fallbacks, lambda c: str(c.get("fallback_reason"))
                ),
                "failure_kinds": outcome_counts(
                    failed, lambda c: str(c.get("failure_kind"))
                ),
                "accuracy_as_served": _as_served(self._sample, scored, fallbacks),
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
    arms: Sequence[LLMReconcileArm],
    out_dir: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the sample; return the report.

    *build_client* replaces the registry-built ``LLMClient`` (tests pass a
    fake); the guard, the judge, its prompt and its parser are unchanged.
    """
    sample = load_sample(sample_path)
    locality = {arm.name: arm_route_is_local(arm) for arm in arms}
    stage = EvalStage(
        name="reconcile",
        builder=ReconcileSamples(sample),
        runner=ReconcileRunner(
            locality,
            build_arm_client if build_client is None else build_client,
            timeout=timeout,
        ),
        scorer=ReconcileScorer(sample),
        case_key="case_id",
        calls_file=CALLS_FILE,
        # judge_reconcile runs its own event loop (asyncio.run) per call, so
        # a client is built per call, as the extraction eval does.
        client_scope="per_call",
        private_data="the sample pairs and each arm's verdict",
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
    recall = " ".join(
        f"{verdict}={view['per_verdict'][verdict]['recall']}" for verdict in VERDICTS
    )
    return (
        f"  {label} ({view['rows']}): accuracy={view['accuracy']['mean']} "
        f"ci95={view['accuracy']['ci95']} "
        f"wrong_supersede={view['wrong_supersede']['count']} "
        f"wrong_noop={view['wrong_noop']['count']} recall: {recall}"
    )


def _text_report(report: Mapping[str, Any]) -> str:
    sample = report["sample"]
    expected = " ".join(f"{k}={v}" for k, v in sample["expected"].items())
    lines = [
        (
            f"sample: {sample['rows']} rows ({sample['unlabelled']} unlabelled); "
            f"expected {expected}"
        ),
        f"common rows (scored by every arm): {report['common_rows']}",
    ]
    for name, arm in sorted(report["arms"].items()):
        outcomes = " ".join(f"{k}={v}" for k, v in arm["outcomes"].items())
        fallbacks = " ".join(f"{k}={v}" for k, v in arm["fallbacks"].items())
        lines.append(
            f"{name} ({arm['kind']}): {outcomes} fallbacks: {fallbacks or 'none'} "
            f"accuracy_as_served={arm['accuracy_as_served']['mean']} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
        lines.append(_metrics_line("own", arm))
        lines.append(_metrics_line("common", arm["common"]))
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_reconcile_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-reconcile``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-reconcile",
        description=(
            "Run production's reconcile judge once per arm on each sample pair "
            "and score its ADD/UPDATE/SUPERSEDE/NOOP verdict against the "
            "expected one; write rows and summaries, never to a store."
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
        sys.stderr.write(f"eval-reconcile: {error}\n")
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
