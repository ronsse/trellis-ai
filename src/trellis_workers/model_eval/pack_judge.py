"""Offline eval of the shadow pack judge: does each arm give the label a human expected?

``trellis-session-capture eval-pack-judge`` takes two private files the
operator supplies (none ships in the repo):

* a **sample** JSONL, one row per judged item:
  ``{"id", "intent", "item_text", "expected"}`` where ``intent`` is a pack's
  task intent, ``item_text`` the text of one item it served and ``expected``
  the :class:`~trellis.learning.pack_judge.JudgeLabel` a human gives it:
  ``helpful``, ``unhelpful`` or ``unsure`` in any case (``unparsed`` and
  ``unjudgeable`` are not answers and are refused). Optional:
  ``"sensitivity"`` (``public``, ``internal``, ``confidential`` or
  ``restricted``), the label of the *pair* (production keeps a whole pack off
  a route when any item in it is withheld, because the intent names what the
  pack served, so give the higher of the two); and ``"metadata"`` (kept on
  the row, read by nothing). An unknown label is refused by line and field,
  never by quoting the row;
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), each arm ``kind: llm``,
  as the extraction stage takes it, built by the registry's own provider code
  for the ``pack_judge`` consumer.

**What an arm runs.** Production's one question,
:func:`~trellis.learning.pack_judge._ask_judge`, called as
:func:`~trellis.learning.pack_judge.judge_window` calls it (the intent and the
item text, nothing else): the system prompt, the user template, the elision
limits, the temperature, the answer cap and the strict parser
(:func:`~trellis.learning.pack_judge.parse_label`) are production's,
unchanged and imported, not copied.
:func:`~trellis.learning.pack_judge.prompt_fingerprint` and
``PROMPT_VERSION`` are run settings: every call row records them, the
report prints them, and a resume under a changed prompt is refused. Nothing
in :mod:`trellis.learning.pack_judge` changed for this stage.

The arm's client is wrapped in the extraction stage's
:class:`~trellis_workers.model_eval.extraction.GuardedClient` with the run's
timeout (``_ask_judge`` sets none of its own), so an error is recorded as its
class name only and the reply's usage is kept.

**What is scored.** A reply ``parse_label`` reads as one of the three answers
is ``ok`` and scored. A reply it reads as ``unparsed`` is ``failed`` with
``failure_kind: unparsed`` and counted as a parse failure, not scored, as
production keeps such a row out of calibration; ``agreement_as_served``
counts it as a disagreement. A call that raised is ``failed`` with
``failure_kind`` ``timeout`` or ``error``. A ``withheld`` row is counted and
not scored.

Per arm: ``agreement`` (the mean of per-row 0/1, with a bootstrap 95%
interval computed as the embeddings stage computes it); the 3x3
``confusion`` table, ``confusion[expected][predicted]``; ``precision`` and
``recall`` per label (``unhelpful`` recall is the share of human-unhelpful
items the judge also called unhelpful, production's "harder target");
``kappa``, production's :func:`~trellis.learning.pack_judge.cohens_kappa`
over the rows where both sides committed to helpful or unhelpful; and
``parse_failures``. An empty denominator is ``null``. A ``common`` block
repeats the label figures over the rows every arm scored.

**Egress.** A row reaches an arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, and the route is local only when the arm says ``local: true``, read
through :meth:`~trellis.llm.egress.EgressGate.for_route` as production reads
``llm.local`` for the ``pack_judge`` consumer. A row with no label is judged
``restricted``, so an unlabelled row reaches only a local route.

Output, in a directory refused inside a git work tree: ``calls.jsonl`` (one
row per arm and sample row, with the label) and ``summary-<arm>.json``. A
resume refuses a changed sample file, a changed arm or a changed prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import Field, field_validator

from trellis.core.base import TrellisModel
from trellis.learning.pack_judge import (
    ANSWER_LABELS,
    PROMPT_VERSION,
    JudgeLabel,
    _ask_judge,
    cohens_kappa,
    prompt_fingerprint,
)
from trellis.llm.egress import may_reach_route
from trellis.llm.routing import LLMConsumer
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

#: The answer labels, in the order every table lists them.
LABELS: tuple[str, ...] = (
    JudgeLabel.HELPFUL.value,
    JudgeLabel.UNHELPFUL.value,
    JudgeLabel.UNSURE.value,
)

#: A reply ``parse_label`` refused.
FAILURE_UNPARSED = JudgeLabel.UNPARSED.value
#: The guarded client's own timeout fired.
FAILURE_TIMEOUT = "timeout"

#: Outcomes whose rows are scored: the judge returned one of the three answers.
SCORED_OUTCOMES = frozenset({OUTCOME_OK})

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class PackJudgeSample(TrellisModel):
    """One (intent, item text) pair and the label a human gives it."""

    id: str = Field(min_length=1)
    #: The pack's task intent, as ``PACK_ASSEMBLED`` records it.
    intent: str = Field(min_length=1)
    #: The served item's text, as the document store holds it.
    item_text: str = Field(min_length=1)
    expected: JudgeLabel
    sensitivity: Sensitivity | None = None
    #: Kept on the row; the judge reads only ``intent`` and ``item_text``.
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("expected", mode="before")
    @classmethod
    def _label_in_any_case(cls, value: Any) -> Any:
        # The enum's own refusal lists the allowed values and, with
        # include_input=False, never the row's.
        return value.strip().lower() if isinstance(value, str) else value

    @field_validator("expected")
    @classmethod
    def _an_answer(cls, value: JudgeLabel) -> JudgeLabel:
        if value not in ANSWER_LABELS:
            msg = "must be helpful, unhelpful or unsure"
            raise ValueError(msg)
        return value


#: The arm is the extraction stage's: one LLM, built as the registry builds it,
#: read by the extraction stage's ``load_arms``.
LLMPackJudgeArm = LLMExtractionArm

__all__ = ["LLMPackJudgeArm", "eval_pack_judge_main", "load_arms", "run_eval"]

_FINGERPRINT_HINT = " (kind, model, base_url, provider, local or reasoning_effort)"


def load_sample(path: Path) -> list[PackJudgeSample]:
    """Read the sample JSONL; a duplicate id is refused.

    A refusal names the line and the field, never a value: the rows are
    private text.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"sample file {path} is not readable: {describe_unusable_file(exc)}"
        raise EvalConfigError(msg) from None
    rows: list[PackJudgeSample] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = PackJudgeSample.model_validate(json.loads(line))
        except ValueError as exc:
            msg = (
                f"sample file {path} line {number} is not a sample row: "
                f"{describe_unusable_file(exc, model=PackJudgeSample)}"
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
# Routes and clients: the extraction stage's, on the pack_judge consumer
# ---------------------------------------------------------------------------


def arm_route_is_local(arm: LLMPackJudgeArm) -> bool:
    """Whether the arm's pack_judge route is declared local, as production reads it."""
    return route_is_local(arm, LLMConsumer.PACK_JUDGE)


def build_arm_client(arm: LLMPackJudgeArm) -> LLMClient:
    """The arm's ``LLMClient`` for the pack_judge consumer, built by the registry.

    An unset ``api_key_env`` variable is refused before the registry runs.
    """
    return build_client_for(arm, LLMConsumer.PACK_JUDGE)


# ---------------------------------------------------------------------------
# Running one arm on one row
# ---------------------------------------------------------------------------


def judge_with_llm(
    row: PackJudgeSample,
    client: LLMClient,
    *,
    local: bool,
    timeout: float,
) -> CallResult:
    """Production's pack-judge question on one row, once its label admits the route."""
    # The predicate itself, not the extraction module's ``may_send`` wrapper,
    # so the egress rule sees it in this module.
    if not may_reach_route(row.sensitivity or UNLABELLED_AS, local=local):
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_LABEL}
        )
    guarded = GuardedClient(client, timeout=timeout)
    try:
        label, reported = asyncio.run(
            _ask_judge(guarded, intent=row.intent, item_text=row.item_text)
        )
    except Exception as exc:
        # GRACEFUL-DEGRADATION: a failed call is this row's outcome, by class
        # name only, since a provider's message can quote the prompt.
        error = guarded.error_class or type(exc).__name__
        kind = FAILURE_TIMEOUT if error == "TimeoutError" else FAILURE_ERROR
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={"failure_kind": kind, "error": error},
        )
    if label not in ANSWER_LABELS:
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={
                "failure_kind": FAILURE_UNPARSED,
                "predicted": label.value,
                "reported_model": reported,
            },
        )
    return CallResult(
        OUTCOME_OK,
        _usage(guarded),
        columns={"predicted": label.value, "reported_model": reported},
    )


class PackJudgeSamples:
    """The sample rows, in file order; ``id`` is the resume key."""

    def __init__(self, rows: Sequence[PackJudgeSample]) -> None:
        self._rows = list(rows)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(row.id, row) for row in self._rows]


ClientBuilder = Callable[[LLMPackJudgeArm], "LLMClient"]


class PackJudgeRunner:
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

    def prepare(self, case: EvalCase) -> PackJudgeSample:
        source: PackJudgeSample = case.source
        return source

    def needs_client(self, prepared: Any) -> bool:
        del prepared
        return True

    def build_client(self, arm: LLMPackJudgeArm) -> Any:
        return self._build(arm)

    def run(
        self,
        arm: LLMPackJudgeArm,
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
            local=self._locality[arm.name],
            timeout=self._timeout,
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def label_metrics(pairs: Sequence[tuple[str, str]]) -> dict[str, Any]:
    """Label agreement over ``(expected, predicted)`` of scored rows."""
    hits = [1.0 if want == got else 0.0 for want, got in pairs]
    confusion = {want: dict.fromkeys(LABELS, 0) for want in LABELS}
    for want, got in pairs:
        confusion[want][got] += 1
    per_label = {
        label: {
            "expected": sum(confusion[label].values()),
            "predicted": sum(confusion[want][label] for want in LABELS),
            "precision": rate(
                confusion[label][label],
                sum(confusion[want][label] for want in LABELS),
            ),
            "recall": rate(confusion[label][label], sum(confusion[label].values())),
        }
        for label in LABELS
    }
    helpful, unhelpful = JudgeLabel.HELPFUL.value, JudgeLabel.UNHELPFUL.value
    kappa, unavailable = cohens_kappa(
        confusion[helpful][helpful],
        confusion[helpful][unhelpful],
        confusion[unhelpful][helpful],
        confusion[unhelpful][unhelpful],
    )
    return {
        "rows": len(pairs),
        "correct": int(sum(hits)),
        "agreement": {"mean": mean(hits), "ci95": bootstrap_ci(hits)},
        "confusion": confusion,
        "per_label": per_label,
        "kappa": None if kappa is None else round(kappa, 4),
        "kappa_n": (
            confusion[helpful][helpful]
            + confusion[helpful][unhelpful]
            + confusion[unhelpful][helpful]
            + confusion[unhelpful][unhelpful]
        ),
        "kappa_unavailable": unavailable,
    }


class PackJudgeScorer:
    """Per-arm label agreement and parse failures, with core figures."""

    def __init__(self, sample: Sequence[PackJudgeSample]) -> None:
        self._sample = {row.id: row for row in sample}

    def _sample_block(self) -> dict[str, Any]:
        rows = list(self._sample.values())
        return {
            "rows": len(rows),
            "unlabelled": sum(1 for row in rows if row.sensitivity is None),
            "expected": {
                label: sum(1 for row in rows if row.expected.value == label)
                for label in LABELS
            },
        }

    def _expected(self, call: Mapping[str, Any]) -> str:
        return self._sample[str(call["case_id"])].expected.value

    def _metrics(self, scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        return label_metrics(
            [(self._expected(call), str(call.get("predicted"))) for call in scored]
        )

    def score(
        self,
        out_dir: Path,
        arms: Sequence[LLMPackJudgeArm],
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
                if c.get("outcome") in SCORED_OUTCOMES and c.get("predicted") in LABELS
            ]
            scored_by_arm[arm.name] = scored
            failed = [c for c in mine if c.get("outcome") == OUTCOME_FAILED]
            unparsed = [c for c in failed if c.get("failure_kind") == FAILURE_UNPARSED]
            # An unparsed reply is a disagreement as served: production keeps
            # no label for it.
            as_served = [
                1.0 if c.get("predicted") == self._expected(c) else 0.0
                for c in [*scored, *unparsed]
            ]
            summaries[arm.name] = {
                **core_summary(arm, mine, completed_outcomes=SCORED_OUTCOMES),
                "kind": arm.kind,
                "model": arm.model,
                "local": arm.local,
                "rows_scored": len(scored),
                "parse_failures": len(unparsed),
                "failure_kinds": outcome_counts(
                    failed, lambda c: str(c.get("failure_kind"))
                ),
                "agreement_as_served": {
                    "mean": mean(as_served),
                    "ci95": bootstrap_ci(as_served),
                    "rows": len(as_served),
                },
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
            "prompt_version": PROMPT_VERSION,
            "prompt_fingerprint": prompt_fingerprint(),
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
    arms: Sequence[LLMPackJudgeArm],
    out_dir: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the sample; return the report.

    *build_client* replaces the registry-built ``LLMClient`` (tests pass a
    fake); the guard, the question, its prompt and its parser are unchanged.
    """
    refuse_arm_max_tokens(arms, "eval-pack-judge")
    sample = load_sample(sample_path)
    locality = {arm.name: arm_route_is_local(arm) for arm in arms}
    stage = EvalStage(
        name="pack_judge",
        builder=PackJudgeSamples(sample),
        runner=PackJudgeRunner(
            locality,
            build_arm_client if build_client is None else build_client,
            timeout=timeout,
        ),
        scorer=PackJudgeScorer(sample),
        case_key="case_id",
        calls_file=CALLS_FILE,
        # Each call runs its own event loop (asyncio.run), so a client is
        # built per call, as the extraction eval does.
        client_scope="per_call",
        private_data="the sample intents and item texts and each arm's label",
        fingerprint_hint=_FINGERPRINT_HINT,
    )
    settings = {
        "sample_sha256": file_sha256(sample_path),
        "prompt_version": PROMPT_VERSION,
        "prompt_fingerprint": prompt_fingerprint(),
    }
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
    recall = " ".join(f"{name}={view['per_label'][name]['recall']}" for name in LABELS)
    return (
        f"  {label} ({view['rows']}): agreement={view['agreement']['mean']} "
        f"ci95={view['agreement']['ci95']} kappa={view['kappa']} recall: {recall}"
    )


def _text_report(report: Mapping[str, Any]) -> str:
    sample = report["sample"]
    expected = " ".join(f"{k}={v}" for k, v in sample["expected"].items())
    lines = [
        (
            f"prompt: {report['prompt_version']} "
            f"fingerprint={report['prompt_fingerprint'][:16]}"
        ),
        (
            f"sample: {sample['rows']} rows ({sample['unlabelled']} unlabelled); "
            f"expected {expected}"
        ),
        f"common rows (scored by every arm): {report['common_rows']}",
    ]
    for name, arm in sorted(report["arms"].items()):
        outcomes = " ".join(f"{k}={v}" for k, v in arm["outcomes"].items())
        lines.append(
            f"{name} ({arm['kind']}): {outcomes} "
            f"parse_failures={arm['parse_failures']} "
            f"agreement_as_served={arm['agreement_as_served']['mean']} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
        lines.append(_metrics_line("own", arm))
        lines.append(_metrics_line("common", arm["common"]))
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_pack_judge_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-pack-judge``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-pack-judge",
        description=(
            "Ask production's shadow pack judge once per arm about each sample "
            "(intent, item text) pair and score its helpful/unhelpful/unsure "
            "label against the expected one; write rows and summaries, never "
            "to a store."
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
        sys.stderr.write(f"eval-pack-judge: {error}\n")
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
