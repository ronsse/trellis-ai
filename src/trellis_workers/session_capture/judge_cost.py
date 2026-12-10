"""Estimated cost of a capture sweep's distillation judge calls (#1329).

The sweep already sums the token usage the judge endpoint reported. This
prices those sums with per-million-token prices an operator configures:

* ``TRELLIS_CAPTURE_JUDGE_INPUT_USD_PER_MTOK`` — USD per million input tokens.
* ``TRELLIS_CAPTURE_JUDGE_OUTPUT_USD_PER_MTOK`` — USD per million output tokens.

No price is built in. A model's price changes, differs by provider and is
zero on a local endpoint, so a hard-coded table would be wrong somewhere and
silently so. With either knob unset, or set to something that is not a
non-negative number, the estimate is ``None`` with basis ``unpriced`` and a
note naming the knob, rather than a guessed figure.

Reasoning (thinking) tokens are **not** priced separately: both provider
adapters report them as an inclusive share of the completion tokens
(:class:`trellis.llm.types.TokenUsage`), which is what
``judge_output_tokens`` sums, so pricing them again would double count.

The estimate is neither a floor nor a ceiling. Calls that reported no usage
add nothing, which pulls it below the real cost. Input tokens are all priced
at the configured full input rate, which can push it above: the judge does
not request prompt caching, but OpenAI- and litellm-routed providers cache
long prompts on their own, and their ``prompt_tokens`` (which is what
``judge_input_tokens`` sums) *includes* those cached tokens, billed at a
discount (:class:`trellis.llm.types.TokenUsage`). Anthropic's
``prompt_tokens`` excludes its cache counters, and the judge requests no
cache there, so on that route the input sum is the standard-rate share.

A reporting knob, not a write-behaviour one, so it lives with the capture
worker's other ``TRELLIS_CAPTURE_*`` settings rather than in
:mod:`trellis.core.write_config`. A bad value never fails the sweep: the
estimate is advisory and the sweep's real output does not depend on it.
"""

from __future__ import annotations

import math
import os
from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from trellis_workers.session_capture.models import CaptureReport

logger = structlog.get_logger(__name__)

ENV_INPUT_PRICE = "TRELLIS_CAPTURE_JUDGE_INPUT_USD_PER_MTOK"
ENV_OUTPUT_PRICE = "TRELLIS_CAPTURE_JUDGE_OUTPUT_USD_PER_MTOK"

#: ``judge_cost_basis`` values.
BASIS_CONFIGURED = "configured_prices"
BASIS_UNPRICED = "unpriced"

_PER_MILLION = 1_000_000


def _read_price(var: str) -> tuple[float | None, str | None]:
    """One price knob: ``(value, None)``, or ``(None, why it is unusable)``."""
    raw = os.environ.get(var)
    if raw is None or not raw.strip():
        return None, f"{var} is not set"
    try:
        value = float(raw)
    except ValueError:
        return None, f"{var} is not a number"
    # ``copysign`` rejects ``-0`` too, which ``value < 0`` lets through and
    # which would make a zero-token estimate print as ``-0.0``.
    if not math.isfinite(value) or math.copysign(1.0, value) < 0:
        return None, f"{var} must be a non-negative number"
    return value, None


def apply_judge_cost(report: CaptureReport) -> None:
    """Set the report's cost estimate, basis and note from the price knobs."""
    input_price, input_problem = _read_price(ENV_INPUT_PRICE)
    output_price, output_problem = _read_price(ENV_OUTPUT_PRICE)
    if input_price is None or output_price is None:
        problems = [p for p in (input_problem, output_problem) if p]
        if any("not set" not in p for p in problems):
            # Set but unusable is an operator mistake worth a log line; unset
            # is the default and is said once, in the note.
            logger.warning("capture_judge_price_invalid", problems=problems)
        report.judge_cost_estimate_usd = None
        report.judge_cost_basis = BASIS_UNPRICED
        report.judge_cost_note = (
            "no cost estimate: " + "; ".join(problems) + " (prices are never assumed)"
        )
        return
    cost = (
        report.judge_input_tokens * input_price
        + report.judge_output_tokens * output_price
    ) / _PER_MILLION
    report.judge_cost_estimate_usd = round(cost, 6)
    report.judge_cost_basis = BASIS_CONFIGURED
    report.judge_cost_note = (
        f"estimate from {report.judge_calls_with_usage} call(s) that reported "
        "usage; reasoning tokens are inside output tokens and not priced twice"
    )


__all__ = [
    "BASIS_CONFIGURED",
    "BASIS_UNPRICED",
    "ENV_INPUT_PRICE",
    "ENV_OUTPUT_PRICE",
    "apply_judge_cost",
]
