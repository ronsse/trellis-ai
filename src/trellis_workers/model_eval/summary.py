"""Per-arm summary pieces every stage shares: outcomes, tokens, latency, cost."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from trellis_workers.model_eval.contract import COST_COLUMN, EvalArm
from trellis_workers.model_eval.files import read_jsonl, write_private


def rate(numerator: int, denominator: int) -> float | None:
    """``numerator / denominator`` to four places; ``None`` over zero."""
    return None if denominator == 0 else round(numerator / denominator, 4)


def mean(values: Sequence[float]) -> float | None:
    """The mean to four places; ``None`` for no values."""
    return round(sum(values) / len(values), 4) if values else None


def outcome_counts(
    calls: Sequence[Mapping[str, Any]],
    label: Callable[[Mapping[str, Any]], str] | None = None,
) -> dict[str, int]:
    """Calls per outcome name (or per *label* of a call), sorted by name."""
    name = label or (lambda call: str(call.get("outcome")))
    counts: dict[str, int] = {}
    for call in calls:
        key = name(call)
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items()))


def usage_totals(calls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Token totals over the calls that reported usage.

    ``reasoning_tokens`` is ``None`` when no call reported it, never zero.
    """
    usage = [c for c in calls if c.get("prompt_tokens") is not None]
    reasoning = [c for c in calls if c.get("reasoning_tokens") is not None]
    return {
        "calls_reporting_usage": len(usage),
        "prompt_tokens": sum(int(c["prompt_tokens"]) for c in usage),
        "completion_tokens": sum(int(c.get("completion_tokens") or 0) for c in usage),
        "reasoning_tokens": (
            sum(int(c["reasoning_tokens"]) for c in reasoning) if reasoning else None
        ),
        "calls_reporting_reasoning_tokens": len(reasoning),
    }


def estimated_cost_usd(
    arm: EvalArm, prompt_tokens: int, completion_tokens: int
) -> float | None:
    """The arm's token totals at its stated prices; ``None`` unless both are set.

    Prompt and completion tokens only: a provider's cache discounts are not
    modelled, and reasoning tokens are already inside ``completion_tokens``.
    An embeddings arm states an output price of ``0``.
    """
    if arm.input_usd_per_mtok is None or arm.output_usd_per_mtok is None:
        return None
    cost = (
        prompt_tokens * arm.input_usd_per_mtok
        + completion_tokens * arm.output_usd_per_mtok
    ) / 1_000_000
    return round(cost, 6)


def core_summary(
    arm: EvalArm,
    calls: Sequence[Mapping[str, Any]],
    *,
    completed_outcomes: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """The per-arm row every stage can report: cases, outcomes, tokens, cost.

    *completed_outcomes* names the outcomes whose latency counts toward
    ``mean_latency_s`` (a timeout's latency is the timeout, not the model);
    empty means every call that recorded a latency.
    """
    totals = usage_totals(calls)
    timed = [c for c in calls if c.get("latency_s") is not None]
    if completed_outcomes:
        timed = [c for c in timed if str(c.get("outcome")) in completed_outcomes]
    reported = [c for c in calls if c.get(COST_COLUMN) is not None]
    return {
        "arm": arm.name,
        "cases": len(calls),
        "outcomes": outcome_counts(calls),
        **totals,
        "mean_latency_s": mean([float(c["latency_s"]) for c in timed]),
        "reported_cost_usd": (
            round(sum(float(c[COST_COLUMN]) for c in reported), 6) if reported else None
        ),
        "calls_reporting_cost": len(reported),
        "estimated_cost_usd": estimated_cost_usd(
            arm, totals["prompt_tokens"], totals["completion_tokens"]
        ),
    }


class CoreScorer:
    """A scorer that writes :func:`core_summary` as ``summary-<arm>.json``.

    A stage with no metrics of its own yet starts here; a stage with metrics
    calls :func:`core_summary` and adds to it.
    """

    def __init__(
        self,
        *,
        case_key: str = "case_id",
        calls_file: str = "calls.jsonl",
        completed_outcomes: frozenset[str] = frozenset(),
    ) -> None:
        self._case_key = case_key
        self._calls_file = calls_file
        self._completed = completed_outcomes

    def score(
        self, out_dir: Path, arms: Sequence[EvalArm], labels: Any = None
    ) -> dict[str, Any]:
        del labels
        calls = read_jsonl(out_dir / self._calls_file)
        summaries: dict[str, Any] = {}
        for arm in arms:
            mine = [c for c in calls if c.get("arm") == arm.name]
            summary = core_summary(arm, mine, completed_outcomes=self._completed)
            write_private(
                out_dir / f"summary-{arm.name}.json",
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
            )
            summaries[arm.name] = summary
        return {"output_dir": str(out_dir), "arms": summaries}
