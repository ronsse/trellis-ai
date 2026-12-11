"""Offline eval of the session-capture judge: several arms, same transcripts.

``trellis-session-capture eval-judge`` runs each transcript in a directory
through the production capture path, up to and including the candidate gates
(secret scan, injection guard, worthiness), once per **arm**: a judge model,
its endpoint, its key's environment variable, a salient-window size, a
declared context window and a prompt variant. It stops before any store
write: no ``MutationExecutor``, no document, no event, no vector, no
watermark. What it writes is JSONL rows and per-arm summaries in an output
directory the caller names, which must not sit inside a git work tree,
because transcripts and the memories distilled from them are private.

The production functions are reused, not copied:
:func:`~trellis_workers.session_capture.transcripts.parse_session`,
:func:`~trellis_workers.session_capture.distill.distill_session` (which builds
the prompt with
:func:`~trellis_workers.session_capture.distill.build_distill_messages` and
applies the context-window pre-flight) and
:func:`~trellis_workers.session_capture.capture.gate_candidate`, the function
the sweep's own ``_gate_candidates`` calls.

**Two places this differs from the sweep, on purpose.** Every non-empty
transcript is judged: the sweep's clean-session sampling is a cost decision,
not a quality one, and an eval that sampled would compare arms on different
transcripts. And by default (the ``strict`` egress rule) no store is opened, so
a transcript that names any pack is treated as having been served
``restricted`` content and is kept off an arm whose route is not declared
``local: true`` (recorded as ``egress_withheld``, never sent). With
``--egress-labels`` (the ``labels`` rule) the sweep's own check,
:func:`~trellis_workers.session_capture.capture._session_egress_verdict`, reads
the labels of the documents each pack served, through a registry opened for
reads only. That rule is stricter than the sweep's: a named pack the opened
event log has no ``PACK_ASSEMBLED`` event for, or a pack line that did not
parse, withholds the transcript, because the opened stores may not be the ones
that served it.

The sweep's skip of transcripts from throwaway project directories
(:func:`~trellis_workers.session_capture.transcripts.is_ephemeral_project`)
applies here too, unless ``--include-ephemeral`` is passed.

The deterministic checks it writes are measurements, not verdicts. In
particular ``evidence_grounded`` says the candidate's ``evidence`` string
appears verbatim (whitespace-normalised) in the parsed conversation; it is a
fabrication detector, not a usefulness score. A grounded memory can be
useless, and a paraphrased evidence line from a good memory reads as
ungrounded. Evidence shorter than :data:`MIN_EVIDENCE_CHARS` is reported as
``evidence_too_short``, neither grounded nor ungrounded.

It is the first stage of :mod:`trellis_workers.model_eval`: the transcript
directory is its sample builder, :func:`judge_transcript` its runner and
:func:`write_summaries` its scorer, driven by the shared loop
(:func:`~trellis_workers.model_eval.runner.run_stage`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import structlog
import yaml
from pydantic import Field, ValidationError, field_validator, model_validator

from trellis.core.base import TrellisModel
from trellis.core.path_presence import path_is_present
from trellis.errors import BackendNotInstalledError
from trellis.llm.egress import EgressGate, EgressVerdict, may_reach_route
from trellis.llm.routing import LLMConsumer, LLMRoutingError
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_workers.model_eval import files as eval_files
from trellis_workers.model_eval.assignment import Weight, max_weight_assignment
from trellis_workers.model_eval.contract import (
    CORE_CALL_COLUMNS,
    CallResult,
    CallUsage,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
    describe_unusable_file,
)
from trellis_workers.model_eval.files import read_jsonl, write_private
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import (
    estimated_cost_usd,
    mean,
    outcome_counts,
    rate,
    usage_totals,
)
from trellis_workers.session_capture import distill, incremental
from trellis_workers.session_capture.capture import (
    GATE_SECRET_SCAN,
    _session_egress_verdict,
    gate_candidate,
)
from trellis_workers.session_capture.secret_scan import scan as scan_for_leak_classes
from trellis_workers.session_capture.transcripts import (
    discover_sessions,
    is_ephemeral_project,
    parse_session,
)
from trellis_workers.session_capture.watermark import JudgeProgress

if TYPE_CHECKING:
    from trellis.llm import LLMClient
    from trellis.schemas.classification import Sensitivity
    from trellis_workers.session_capture.models import SessionDigest

logger = structlog.get_logger(__name__)

#: Output file names inside the caller's output directory.
CALLS_FILE = "calls.jsonl"
CANDIDATES_FILE = "candidates.jsonl"

#: Normalised-token Jaccard at or above which a candidate matches a gold row
#: when evidence quotes do not settle it.
JACCARD_THRESHOLD = 0.5

#: Shortest whitespace-normalised evidence, in characters, that can read as
#: grounded or settle a gold match by containment. A quote of a word or two
#: appears in almost any conversation and in almost any gold evidence line.
MIN_EVIDENCE_CHARS = 20

#: Prompt variants that ask for ``evidence`` as a verbatim quote. Under any
#: other variant (the production ``default`` asks for "a path, a command, a
#: date"), ``evidence_check`` and ``grounded_rate`` measure nothing.
QUOTE_EVIDENCE_VARIANTS: frozenset[str] = frozenset(
    {distill.VERBATIM_EVIDENCE_PROMPT_VARIANT}
)

#: Values of a candidate row's ``evidence_check``.
EVIDENCE_GROUNDED = "grounded"
EVIDENCE_UNGROUNDED = "ungrounded"
EVIDENCE_TOO_SHORT = "evidence_too_short"
EVIDENCE_NONE = "no_evidence"

#: Call outcomes beyond :class:`~.distill.DistillOutcome`.
OUTCOME_SKIPPED_EMPTY = "skipped_empty"
OUTCOME_SKIPPED_EPHEMERAL = "skipped_ephemeral"
OUTCOME_EGRESS_WITHHELD = "egress_withheld"
#: An incremental case of a transcript with fewer than two turns: there is no
#: turn boundary to split at.
OUTCOME_SKIPPED_TOO_FEW_TURNS = "skipped_too_few_turns"

#: ``unavailable_reason`` of a call whose prompt does not fit the arm's
#: declared ``context_tokens`` (the production pre-flight; nothing is sent).
#: The summary counts these as ``skipped_exceeds_context``.
UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE

#: Case kinds. A ``full`` case is the whole transcript, judged as a session
#: never judged before. An ``incremental`` case splits the transcript at a turn
#: boundary (:func:`split_turn`) and judges the second part with the first as
#: the sweep's read-only ``<already_captured>`` block, built by the sweep's own
#: :func:`~trellis_workers.session_capture.incremental.plan_judge`.
CASE_KIND_FULL = "full"
CASE_KIND_INCREMENTAL = "incremental"
CASE_KINDS: tuple[str, ...] = (CASE_KIND_FULL, CASE_KIND_INCREMENTAL)

#: Appended to a transcript id to make its incremental case id (the resume
#: key); the transcript id itself stays the gold key.
INCREMENTAL_CASE_SUFFIX = "::incremental"

#: Default share of a transcript's turns that goes into the prior part.
DEFAULT_SPLIT_FRACTION = 0.5

#: Repeat measure (incremental cases): a word token counts only at this many
#: characters or more, a crude stopword cut ("the", "and", "was" never count).
REPEAT_MIN_TOKEN_CHARS = 4
#: A candidate with fewer such distinct tokens in its title and memory is not
#: measured (``repeat_basis: too_few_tokens``, ``repeat: null``).
REPEAT_MIN_TOKENS = 3
#: A candidate is a repeat when at least this share of its distinct tokens
#: appear in the prior-context block and nowhere in the new part.
REPEAT_PRIOR_ONLY_SHARE = 0.5

#: ``repeat_basis`` values on a candidate row of an incremental case.
REPEAT_BASIS_EVIDENCE_NEW = "evidence_in_new"
REPEAT_BASIS_EVIDENCE_PRIOR_ONLY = "evidence_in_prior_only"
REPEAT_BASIS_LEXICAL = "lexical"
REPEAT_BASIS_TOO_FEW_TOKENS = "too_few_tokens"

#: The outcomes that mean the judge replied. Every other call (withheld,
#: skipped, timed out, failed, too large) judged nothing, so a gold row of its
#: transcript is not a miss.
_COMPLETED_OUTCOMES = frozenset(
    {
        distill.DistillOutcome.CANDIDATES.value,
        distill.DistillOutcome.EMPTY.value,
        distill.DistillOutcome.MALFORMED.value,
    }
)

#: ``egress_rule`` values on a call row.
EGRESS_RULE_STRICT = "strict"
EGRESS_RULE_LABELS = "labels"

#: ``egress_reason`` values on a withheld call row.
EGRESS_REASON_PACK_NAMED = "pack_named"
EGRESS_REASON_LABEL = "label_withheld"
EGRESS_REASON_UNREADABLE = "unreadable"
#: ``labels`` rule only: a named pack has no ``PACK_ASSEMBLED`` event in the
#: opened event log (stricter than the sweep, which skips such a pack), or a
#: pack line did not parse (which the sweep withholds too).
EGRESS_REASON_PACK_UNRECORDED = "pack_unrecorded"
EGRESS_REASON_PACK_UNPARSED = "pack_unparsed"

#: The arm fields that decide what a call asks and of whom; the key never is.
_FINGERPRINT_FIELDS = (
    "model",
    "base_url",
    "local",
    "salient_chars",
    "context_tokens",
    "prompt_variant",
)

#: Arm fields fingerprinted only when they differ from their default, so an
#: output directory recorded before the field existed still resumes.
_FINGERPRINT_FIELDS_IF_SET: dict[str, object] = {
    "max_tokens": distill.DEFAULT_COMPLETION_TOKENS,
    "provider": "openai",
    "reasoning_effort": None,
}

#: ``parse_error`` of a call whose reply had no content (empty or whitespace).
#: Production parses such a reply as ``malformed`` like any other; the eval
#: names it, because a reasoning model that spends the whole completion cap
#: thinking returns exactly this, and that is a cap problem, not a bad reply.
PARSE_ERROR_EMPTY_CONTENT = "empty_content: the reply had no content"

#: The label assumed for what a transcript's packs served, which this command
#: cannot read without a store: the strictest, so nothing unread is sent off
#: a route that is not local.
_UNREAD_SERVED_LABEL: Sensitivity = "restricted"

_NON_WORD_RE = re.compile(r"[^\w]+")

#: Whether a path is in a git work tree; kept here for existing callers.
inside_git_work_tree = eval_files.inside_git_work_tree


class JudgeArm(EvalArm):
    """One judge configuration to evaluate.

    ``name``, ``concurrency`` and the optional prices
    (``input_usd_per_mtok``, ``output_usd_per_mtok``) come from
    :class:`~trellis_workers.model_eval.contract.EvalArm`.
    """

    model: str
    base_url: str
    #: Name of the environment variable holding the endpoint's key. The key
    #: itself is read from the environment by the client builder only.
    api_key_env: str
    salient_chars: int = Field(default=distill.DEFAULT_MAX_SALIENT_CHARS, gt=0)
    context_tokens: int = Field(default=distill.DEFAULT_JUDGE_CONTEXT_TOKENS, gt=0)
    prompt_variant: str = distill.DEFAULT_PROMPT_VARIANT
    #: The judge call's completion cap, also reserved out of ``context_tokens``
    #: by the window pre-flight. A reasoning model may need more than the
    #: sweep's default to finish thinking and still answer.
    max_tokens: int = Field(default=distill.DEFAULT_COMPLETION_TOKENS, gt=0)
    #: The operator's declaration that this endpoint keeps data on the host,
    #: exactly as ``llm.local`` in ``config.yaml``; never inferred.
    local: bool = False
    #: The registry's ``llm.provider`` for this arm. ``anthropic`` needs the
    #: ``[llm-anthropic]`` extra and a ``base_url`` of the Messages endpoint.
    provider: Literal["openai", "anthropic"] = "openai"
    #: The registry's ``llm.reasoning_effort``: sent as ``reasoning_effort``
    #: on OpenAI, as adaptive thinking plus ``output_config.effort`` on
    #: Anthropic (see each provider's client docstring). Unset sends neither.
    reasoning_effort: str | None = Field(default=None, min_length=1)

    def fingerprint_fields(self) -> dict[str, Any]:
        """:data:`_FINGERPRINT_FIELDS`, plus the newer fields when not default.

        Never the key's variable name, the prices or the concurrency limit.
        """
        fields = {name: getattr(self, name) for name in _FINGERPRINT_FIELDS}
        for name, default in _FINGERPRINT_FIELDS_IF_SET.items():
            if getattr(self, name) != default:
                fields[name] = getattr(self, name)
        return fields

    @field_validator("prompt_variant")
    @classmethod
    def _variant_exists(cls, value: str) -> str:
        if value not in distill.PROMPT_VARIANTS:
            known = ", ".join(sorted(distill.PROMPT_VARIANTS))
            msg = f"unknown prompt_variant {value!r}; known: {known}"
            raise ValueError(msg)
        return value


class ArmFile(TrellisModel):
    """The arm file: ``{"arms": [...]}`` in YAML or JSON."""

    arms: list[JudgeArm] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_unique(self) -> ArmFile:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            msg = "arm names must be unique"
            raise ValueError(msg)
        return self


class GoldMemory(TrellisModel):
    """One reference memory a human expects for a transcript."""

    transcript_id: str
    text: str
    evidence: str = ""


# ---------------------------------------------------------------------------
# Loading and refusing
# ---------------------------------------------------------------------------


def load_arms(path: Path) -> list[JudgeArm]:
    """Read and validate an arm file (``.yaml``/``.yml`` or JSON)."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw = (
            yaml.safe_load(raw_text)
            if path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw_text)
        )
        return ArmFile.model_validate(raw).arms
    except (OSError, ValueError, yaml.YAMLError) as exc:
        # ValidationError and JSONDecodeError are ValueErrors. Never the
        # error's own text: it can quote a key typed into the file.
        msg = (
            f"arm file {path} is not usable: "
            f"{describe_unusable_file(exc, model=ArmFile)}"
        )
        raise EvalConfigError(msg) from None


def load_gold(path: Path) -> dict[str, list[GoldMemory]]:
    """Read a gold JSONL file into reference memories per transcript id."""
    gold: dict[str, list[GoldMemory]] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"gold file {path} is not readable: {exc}"
        raise EvalConfigError(msg) from exc
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = GoldMemory.model_validate(json.loads(line))
        except (ValueError, ValidationError) as exc:
            msg = f"gold file {path} line {number} is not a gold row: {exc}"
            raise EvalConfigError(msg) from exc
        gold.setdefault(row.transcript_id, []).append(row)
    return gold


# ---------------------------------------------------------------------------
# Deterministic text checks
# ---------------------------------------------------------------------------


def normalise_whitespace(text: str) -> str:
    """Collapse every whitespace run to one space."""
    return " ".join(text.split())


def normalise_text(text: str) -> str:
    """Casefold and reduce to word tokens separated by single spaces."""
    return " ".join(_NON_WORD_RE.sub(" ", text.casefold()).split())


def token_jaccard(a: str, b: str) -> float:
    """Jaccard similarity of the normalised token sets of *a* and *b*."""
    left = set(normalise_text(a).split())
    right = set(normalise_text(b).split())
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def evidence_check(quote: str, text: str) -> str:
    """Whether *quote* appears in *text*, whitespace-normalised.

    One of :data:`EVIDENCE_GROUNDED`, :data:`EVIDENCE_UNGROUNDED`,
    :data:`EVIDENCE_TOO_SHORT` (under :data:`MIN_EVIDENCE_CHARS`, which says
    nothing either way) or :data:`EVIDENCE_NONE`.
    """
    needle = normalise_whitespace(quote)
    if not needle:
        return EVIDENCE_NONE
    if len(needle) < MIN_EVIDENCE_CHARS:
        return EVIDENCE_TOO_SHORT
    if needle in normalise_whitespace(text):
        return EVIDENCE_GROUNDED
    return EVIDENCE_UNGROUNDED


def quote_in(quote: str, text: str) -> bool | None:
    """:func:`evidence_check` as a boolean; ``None`` for empty or too-short evidence."""
    check = evidence_check(quote, text)
    if check == EVIDENCE_GROUNDED:
        return True
    if check == EVIDENCE_UNGROUNDED:
        return False
    return None


#: A split leaves at least one turn on each side.
_MIN_SPLIT_TURNS = 2


def split_turn(turns_total: int, fraction: float) -> int | None:
    """The turn an incremental case's new part starts at, or ``None``.

    ``floor(turns_total * fraction)``, clamped so both parts keep at least one
    turn. ``None`` when the transcript has fewer than two turns. A split is
    always on a turn boundary because it counts turns, never characters.
    """
    if turns_total < _MIN_SPLIT_TURNS:
        return None
    return min(turns_total - 1, max(1, math.floor(turns_total * fraction)))


def _strip_elision_marker(prior_context: str) -> str:
    """*prior_context* without the marker :func:`incremental._tail` opens it with."""
    if prior_context.startswith("<elided ") and "\n" in prior_context:
        first, rest = prior_context.split("\n", 1)
        if first.endswith("/>"):
            return rest
    return prior_context


def _repeat_tokens(text: str) -> set[str]:
    return {
        token
        for token in normalise_text(text).split()
        if len(token) >= REPEAT_MIN_TOKEN_CHARS
    }


@dataclass(frozen=True)
class RepeatCheck:
    """Whether a candidate restates what only the prior-context block holds."""

    #: ``None`` when it could not be measured (:data:`REPEAT_MIN_TOKENS`).
    repeat: bool | None
    basis: str
    #: Share of the candidate's distinct tokens in the prior block and not in
    #: the new part; ``None`` when the evidence quote decided.
    prior_only_share: float | None = None


def repeat_check(
    *, title: str, memory: str, evidence: str, prior: str, new: str
) -> RepeatCheck:
    """Measure, without a model, whether a candidate repeats the prior block.

    The evidence quote decides first, when it is long enough to say anything
    (:func:`evidence_check`): found in the new part, not a repeat; found in
    the prior block and not in the new part, a repeat. Otherwise the title
    and memory are compared lexically: of their distinct word tokens of at
    least :data:`REPEAT_MIN_TOKEN_CHARS` characters, the share that appears in
    *prior* and not in *new*. At or above :data:`REPEAT_PRIOR_ONLY_SHARE` it
    is a repeat. Fewer than :data:`REPEAT_MIN_TOKENS` such tokens is not
    measured. A judge that paraphrases a prior fact in words of its own
    lowers the share, so the lexical rule under-counts repeats rather than
    over-counting them.

    *prior* is the block as the judge was shown it (the sweep's tail of the
    prior part, marker dropped), not the whole prior part that gold
    placement reads (:func:`incremental_gold`): a judge can only restate
    what it was shown.
    """
    in_new = evidence_check(evidence, new)
    if in_new == EVIDENCE_GROUNDED:
        return RepeatCheck(repeat=False, basis=REPEAT_BASIS_EVIDENCE_NEW)
    if evidence_check(evidence, prior) == EVIDENCE_GROUNDED:
        return RepeatCheck(repeat=True, basis=REPEAT_BASIS_EVIDENCE_PRIOR_ONLY)
    tokens = _repeat_tokens(f"{title} {memory}")
    if len(tokens) < REPEAT_MIN_TOKENS:
        return RepeatCheck(repeat=None, basis=REPEAT_BASIS_TOO_FEW_TOKENS)
    prior_only = _repeat_tokens(prior) - _repeat_tokens(new)
    share = len(tokens & prior_only) / len(tokens)
    return RepeatCheck(
        repeat=share >= REPEAT_PRIOR_ONLY_SHARE,
        basis=REPEAT_BASIS_LEXICAL,
        prior_only_share=round(share, 4),
    )


def arm_fingerprint(arm: JudgeArm) -> str:
    """A digest of the arm fields a call depends on, never its key's variable."""
    return arm.fingerprint()


# ---------------------------------------------------------------------------
# Clients and routes, built the way the sweep builds them
# ---------------------------------------------------------------------------


def _arm_registry(arm: JudgeArm) -> StoreRegistry:
    """A store-less registry whose ``llm:`` block is this arm."""
    llm_config: dict[str, Any] = {
        "provider": arm.provider,
        "model": arm.model,
        "base_url": arm.base_url,
        "api_key_env": arm.api_key_env,
        "local": arm.local,
    }
    if arm.reasoning_effort is not None:
        llm_config["reasoning_effort"] = arm.reasoning_effort
    return StoreRegistry(llm_config=llm_config)


def build_arm_client(arm: JudgeArm) -> LLMClient | None:
    """The arm's judge client, built by the registry's own provider code.

    ``None`` when it cannot be built, typically because ``api_key_env`` is
    unset. An OpenAI-compatible endpoint that needs no key still needs the
    variable set to some value.
    """
    return _arm_registry(arm).build_llm_client(consumer=LLMConsumer.SESSION_CAPTURE)


def arm_route_is_local(arm: JudgeArm) -> bool:
    """Whether the arm's route is declared local, read by :class:`EgressGate`.

    An unresolvable route reads as not local (``EgressGate.for_route``).
    """
    return EgressGate.for_route(
        _arm_registry(arm), LLMConsumer.SESSION_CAPTURE, None
    ).local


def _eval_egress_permits(
    digest: SessionDigest,
    arm: JudgeArm,
    *,
    local: bool,
    stores: StoreRegistry | None,
) -> str | None:
    """``None`` if this transcript may go to the arm's route, else the reason.

    With no *stores* (the ``strict`` rule): a transcript that named no pack
    carries no served label, which is how the sweep reads it too. One that
    named a pack (or a pack line that did not parse) was served documents
    whose labels only a store can answer, so it is judged as if they were the
    strictest label.

    With *stores* (the ``labels`` rule): the sweep's own
    :func:`_session_egress_verdict` over a gate built the way the sweep builds
    it, from the arm's route and the stores' document store. It fails closed:
    anything but ``PERMITTED`` keeps the transcript off the route.
    """
    if stores is None:
        if not digest.pack_ids and not digest.pack_ids_unparsed:
            return None
        if may_reach_route(_UNREAD_SERVED_LABEL, local=local):
            return None
        return EGRESS_REASON_PACK_NAMED
    return _labels_withholding_reason(digest, arm, stores)


def _labels_withholding_reason(
    digest: SessionDigest, arm: JudgeArm, stores: StoreRegistry
) -> str | None:
    """The ``labels`` rule: the sweep's own check, failing closed.

    Stricter than the sweep in one place: the sweep skips a named pack whose
    ``PACK_ASSEMBLED`` event the log does not hold, which then reads as
    permission. Here the opened stores may not be the deployment that served
    the transcript's packs (an unconfigured registry opens empty stores), so a
    pack the log does not know withholds the transcript (``pack_unrecorded``)
    on every arm. An unparsed pack line (``pack_unparsed``) withholds it here
    as it does in the sweep; it is named before any store is read.
    """
    if digest.pack_ids_unparsed:
        return EGRESS_REASON_PACK_UNPARSED
    try:
        event_log = stores.operational.event_log
        for pack_id in digest.pack_ids:
            recorded = event_log.get_events(
                event_type=EventType.PACK_ASSEMBLED, entity_id=pack_id, limit=1
            )
            if not recorded:
                return EGRESS_REASON_PACK_UNRECORDED
        gate = EgressGate.for_route(
            _arm_registry(arm),
            LLMConsumer.SESSION_CAPTURE,
            stores.knowledge.document_store,
        )
        verdict = _session_egress_verdict(stores, digest, gate).verdict
    except Exception as exc:
        # GRACEFUL-DEGRADATION: fail closed, as the sweep does. A store that
        # could not even be opened is no permission to send the transcript.
        # The class name only: a store message can quote stored content.
        logger.warning(
            "judge_eval_egress_read_failed", arm=arm.name, error=type(exc).__name__
        )
        return EGRESS_REASON_UNREADABLE
    if verdict is EgressVerdict.PERMITTED:
        return None
    if verdict is EgressVerdict.WITHHELD:
        return EGRESS_REASON_LABEL
    return EGRESS_REASON_UNREADABLE


def _eval_field_scan(candidate: Any) -> list[str]:
    """Secret classes in the model-authored fields the production scan omits.

    Eval only: production scans the rendered memory alone, which carries
    ``signal`` but not ``memory_type``. ``memory_type`` is constrained to
    :data:`~trellis_workers.session_capture.distill.MEMORY_TYPES` at parse
    time, so it cannot carry model text; it is scanned here only as a
    backstop. ``signal`` is the field this scan exists for.
    """
    hits: set[str] = set()
    for value in (candidate.memory_type, candidate.signal):
        hits.update(scan_for_leak_classes(str(value)))
    return sorted(hits)


# ---------------------------------------------------------------------------
# One transcript, one arm
# ---------------------------------------------------------------------------


def judge_transcript(
    digest: SessionDigest,
    transcript_id: str,
    arm: JudgeArm,
    client: LLMClient | None,
    *,
    local: bool,
    timeout: float,
    stores: StoreRegistry | None = None,
    attempt_id: str | None = None,
    store_lock: AbstractContextManager[Any] | None = None,
    prior_context: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one arm's judge and the production gates on one transcript.

    Returns the call row and the candidate rows, which share one
    ``attempt_id``. Nothing is written anywhere. *stores* selects the
    ``labels`` egress rule; ``None`` is the ``strict`` rule. *attempt_id*
    is the shared loop's; a fresh one is drawn when it is not given.
    *store_lock*, when given, is held while *stores* are read, so arms run
    on several threads read them one at a time.

    *prior_context* makes it an incremental judgement, as the sweep makes
    one: *digest* then holds only the new turns, the prompt carries the
    block read-only ahead of them, and each candidate row gets a
    :func:`repeat_check` against that block.
    """
    call = _call_row(transcript_id, arm, attempt_id)
    call["egress_rule"] = EGRESS_RULE_STRICT if stores is None else EGRESS_RULE_LABELS
    if digest.is_empty:
        call["outcome"] = OUTCOME_SKIPPED_EMPTY
        return call, []
    with store_lock or nullcontext():
        withheld = _eval_egress_permits(digest, arm, local=local, stores=stores)
    if withheld is not None:
        call["outcome"] = OUTCOME_EGRESS_WITHHELD
        call["egress_reason"] = withheld
        return call, []

    system_prompt = distill.PROMPT_VARIANTS[arm.prompt_variant]
    started = time.perf_counter()
    result = distill.distill_session(
        client,
        digest,
        timeout=timeout,
        salient_chars=arm.salient_chars,
        context_tokens=arm.context_tokens,
        system_prompt=system_prompt,
        max_tokens=arm.max_tokens,
        prior_context=prior_context,
    )
    elapsed = time.perf_counter() - started
    call["outcome"] = result.outcome.value
    call["unavailable_reason"] = result.unavailable_reason
    call["parse_error"] = result.parse_error
    if result.content_empty is not None:
        call["empty_content"] = result.content_empty
        if result.content_empty and result.outcome is distill.DistillOutcome.MALFORMED:
            call["parse_error"] = PARSE_ERROR_EMPTY_CONTENT
    if result.unavailable_reason != UNAVAILABLE_PROMPT_TOO_LARGE:
        call["latency_s"] = round(elapsed, 4)
    if result.usage is not None:
        call["prompt_tokens"] = result.usage.prompt_tokens
        call["completion_tokens"] = result.usage.completion_tokens
        call["reasoning_tokens"] = result.usage.reasoning_tokens

    # The window the judge was shown: the user message of the same prompt.
    shown = distill.build_distill_messages(
        digest,
        salient_chars=arm.salient_chars,
        system_prompt=system_prompt,
        prior_context=prior_context,
    )[-1].content
    conversation = digest.salient_text
    prior_text = None if prior_context is None else _strip_elision_marker(prior_context)
    seen: set[str] = set()
    rows: list[dict[str, Any]] = []
    for index, candidate in enumerate(result.candidates):
        decision = gate_candidate(candidate)
        fingerprint = normalise_text(f"{candidate.title} {candidate.memory}")
        duplicate = fingerprint in seen
        seen.add(fingerprint)
        # The production gate scans the rendered memory; the eval also scans
        # the two model-authored fields that render leaves out.
        field_classes = _eval_field_scan(candidate)
        redacted = decision.gate == GATE_SECRET_SCAN or bool(field_classes)
        check = evidence_check(candidate.evidence, conversation)
        repeat = (
            None
            if prior_text is None
            else repeat_check(
                title=candidate.title,
                memory=candidate.memory,
                evidence=candidate.evidence,
                prior=prior_text,
                new=conversation,
            )
        )
        rows.append(
            {
                "transcript_id": transcript_id,
                "arm": arm.name,
                "attempt_id": call["attempt_id"],
                "candidate_index": index,
                # A candidate a secret scan blocked is never written out:
                # production never stores it, and neither does this file.
                # Every model-authored string is nulled, not just the rendered
                # ones.
                "redacted": redacted,
                "title": None if redacted else candidate.title,
                "memory": None if redacted else candidate.memory,
                "evidence": None if redacted else candidate.evidence,
                "memory_type": None if redacted else candidate.memory_type,
                "signal": None if redacted else candidate.signal,
                "non_derivable": candidate.non_derivable,
                "durable": candidate.durable,
                "actionable": candidate.actionable,
                "confidence": candidate.confidence,
                "gate": decision.gate,
                "accepted": decision.accepted,
                "worthiness": (
                    None if decision.worthiness is None else decision.worthiness.value
                ),
                "matched_classes": list(decision.matched_classes),
                "eval_field_scan_classes": field_classes,
                "evidence_check": check,
                "evidence_grounded": quote_in(candidate.evidence, conversation),
                "evidence_in_window": quote_in(candidate.evidence, shown),
                "within_arm_duplicate": duplicate,
                # Incremental cases only; booleans and a ratio, never text.
                "repeat": None if repeat is None else repeat.repeat,
                "repeat_basis": None if repeat is None else repeat.basis,
                "prior_only_share": (
                    None if repeat is None else repeat.prior_only_share
                ),
            }
        )
    call["candidates"] = len(rows)
    return call, rows


def _call_row(
    transcript_id: str, arm: JudgeArm, attempt_id: str | None = None
) -> dict[str, Any]:
    """A call row with every field present; a fresh ``attempt_id`` if none given."""
    return {
        "transcript_id": transcript_id,
        "arm": arm.name,
        "attempt_id": uuid.uuid4().hex if attempt_id is None else attempt_id,
        "arm_fingerprint": arm_fingerprint(arm),
        "model": arm.model,
        "outcome": None,
        "unavailable_reason": None,
        "parse_error": None,
        "empty_content": None,
        "egress_rule": None,
        "include_ephemeral": None,
        "egress_reason": None,
        "latency_s": None,
        "prompt_tokens": None,
        "completion_tokens": None,
        "reasoning_tokens": None,
        "candidates": 0,
        "case_kind": CASE_KIND_FULL,
        # Incremental cases only: the gold key, where the split fell, and how
        # much of the prior part the read-only block carried.
        "source_transcript_id": None,
        "split_turn": None,
        "turns_total": None,
        "prior_context_chars": None,
    }


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------


def _key(row: Mapping[str, Any]) -> tuple[str, str]:
    return str(row.get("transcript_id")), str(row.get("arm"))


def _build_client(
    build: Callable[[JudgeArm], LLMClient | None], arm: JudgeArm
) -> LLMClient:
    """The arm's client, or an :class:`EvalConfigError` naming what is missing."""
    try:
        client = build(arm)
    except (BackendNotInstalledError, LLMRoutingError) as exc:
        msg = f"arm {arm.name!r}: no judge client could be built: {exc}"
        raise EvalConfigError(msg) from exc
    if client is None:
        msg = (
            # Never the variable's name: a key typed into api_key_env would
            # be printed here.
            f"arm {arm.name!r}: no judge client could be built; is the "
            f"environment variable named by api_key_env of arm {arm.name!r} "
            "set?"
        )
        raise EvalConfigError(msg)
    return client


#: What the changed-arm refusal says the fingerprint covers.
_FINGERPRINT_HINT = (
    " (model, base_url, local, salient_chars, context_tokens, prompt_variant, "
    "max_tokens, provider or reasoning_effort)"
)

#: Call-row keys the shared loop writes itself: the core columns, the case key
#: and the two run settings.
_LOOP_COLUMNS = frozenset(
    {
        *CORE_CALL_COLUMNS,
        "transcript_id",
        "egress_rule",
        "include_ephemeral",
        "split_fraction",
    }
)

#: What :meth:`CaptureJudgeRunner.prepare` returns for a transcript from a
#: throwaway project directory: never parsed, never sent.
_EPHEMERAL = object()


@dataclass(frozen=True)
class TranscriptSource:
    """What a case reads: a transcript, as which case kind."""

    path: Path
    transcript_id: str
    kind: str = CASE_KIND_FULL


def incremental_case_id(transcript_id: str) -> str:
    """The resume key of *transcript_id*'s incremental case."""
    return transcript_id + INCREMENTAL_CASE_SUFFIX


class TranscriptSamples:
    """Sample builder: every session under a directory, ids relative to it.

    One case per transcript and case kind; a full case's id is the
    transcript's relative path, an incremental case's adds
    :data:`INCREMENTAL_CASE_SUFFIX`.
    """

    def __init__(
        self,
        transcripts_dir: Path,
        max_transcripts: int | None,
        case_kinds: Sequence[str] = (CASE_KIND_FULL,),
    ) -> None:
        self.transcripts_dir = transcripts_dir
        self._max = max_transcripts
        self._kinds = [kind for kind in CASE_KINDS if kind in case_kinds]

    def cases(self) -> list[EvalCase]:
        paths = discover_sessions(self.transcripts_dir)
        if self._max is not None:
            paths = paths[: self._max]
        cases: list[EvalCase] = []
        for path in paths:
            transcript_id = path.relative_to(self.transcripts_dir).as_posix()
            for kind in self._kinds:
                case_id = (
                    transcript_id
                    if kind == CASE_KIND_FULL
                    else incremental_case_id(transcript_id)
                )
                cases.append(
                    EvalCase(case_id, TranscriptSource(path, transcript_id, kind))
                )
        return cases


@dataclass(frozen=True)
class IncrementalSplit:
    """An incremental case, prepared: the new turns and the read-only block."""

    #: The transcript's digest from :attr:`split_turn` on, as the sweep
    #: slices it (:func:`~.incremental.slice_digest`).
    digest: SessionDigest
    #: The block the sweep's planner builds from the turns before the split.
    prior_context: str
    split_turn: int
    turns_total: int


@dataclass(frozen=True)
class _TooFewTurns:
    turns_total: int


def plan_incremental_split(
    digest: SessionDigest, fraction: float
) -> IncrementalSplit | None:
    """Split *digest* at :func:`split_turn` and plan it as the sweep would.

    The prior block comes from production's
    :func:`~trellis_workers.session_capture.incremental.plan_judge`, handed a
    progress record that says the first part was judged, with the
    ``min_new_chars`` floor off and the session idle so a short new part is
    still judged: the eval decides the split, the planner builds the prompt
    input. ``None`` when the transcript has fewer than two turns.
    """
    start = split_turn(len(digest.turns), fraction)
    if start is None:
        return None
    progress = JudgeProgress(
        turns=start, fingerprint=incremental.turns_fingerprint(digest.turns[:start])
    )
    plan = incremental.plan_judge(digest, progress, min_new_chars=0, idle=True)
    if plan.mode is not incremental.JudgeMode.INCREMENTAL or plan.prior_context is None:
        msg = f"the sweep's planner did not plan an incremental judge: {plan.mode}"
        raise RuntimeError(msg)
    return IncrementalSplit(
        digest=incremental.slice_digest(digest, plan.start),
        prior_context=plan.prior_context,
        split_turn=plan.start,
        turns_total=len(digest.turns),
    )


class CaptureJudgeRunner:
    """Runner: the production judge and gates on one transcript, one arm."""

    def __init__(
        self,
        transcripts_dir: Path,
        *,
        build: Callable[[JudgeArm], LLMClient | None],
        locality: Mapping[str, bool],
        timeout: float,
        include_ephemeral: bool,
        stores: StoreRegistry | None,
        split_fraction: float = DEFAULT_SPLIT_FRACTION,
    ) -> None:
        self._dir = transcripts_dir
        self._build = build
        self._locality = locality
        self._timeout = timeout
        self._include_ephemeral = include_ephemeral
        self._stores = stores
        self._split_fraction = split_fraction
        # Arms above concurrency 1 run on worker threads; the label stores
        # are read under this lock, one egress check at a time.
        self._store_lock = threading.Lock()

    @staticmethod
    def _source(case: EvalCase) -> TranscriptSource:
        source = case.source
        if isinstance(source, TranscriptSource):
            return source
        path = Path(source)
        return TranscriptSource(path, case.case_id)

    def prepare(self, case: EvalCase) -> Any:
        source = self._source(case)
        if not self._include_ephemeral and is_ephemeral_project(source.path, self._dir):
            # The sweep skips these unread; so does the eval, on the record.
            return _EPHEMERAL
        digest = parse_session(source.path)
        if source.kind != CASE_KIND_INCREMENTAL or digest.is_empty:
            return digest
        split = plan_incremental_split(digest, self._split_fraction)
        return _TooFewTurns(len(digest.turns)) if split is None else split

    def needs_client(self, prepared: Any) -> bool:
        if prepared is _EPHEMERAL or isinstance(prepared, _TooFewTurns):
            return False
        if isinstance(prepared, IncrementalSplit):
            return not prepared.digest.is_empty
        return not prepared.is_empty

    def build_client(self, arm: JudgeArm) -> LLMClient:
        return _build_client(self._build, arm)

    def run(
        self,
        arm: JudgeArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        source = self._source(case)
        rows: list[dict[str, Any]] | None
        if prepared is _EPHEMERAL:
            call = _call_row(case.case_id, arm, attempt_id)
            call["outcome"] = OUTCOME_SKIPPED_EPHEMERAL
            rows = None
        elif isinstance(prepared, _TooFewTurns):
            call = _call_row(case.case_id, arm, attempt_id)
            call["outcome"] = OUTCOME_SKIPPED_TOO_FEW_TURNS
            call["turns_total"] = prepared.turns_total
            rows = None
        else:
            split = prepared if isinstance(prepared, IncrementalSplit) else None
            call, rows = judge_transcript(
                prepared if split is None else split.digest,
                case.case_id,
                arm,
                client,
                local=self._locality[arm.name],
                timeout=self._timeout,
                stores=self._stores,
                attempt_id=attempt_id,
                store_lock=self._store_lock,
                prior_context=None if split is None else split.prior_context,
            )
            if split is not None:
                call["split_turn"] = split.split_turn
                call["turns_total"] = split.turns_total
                call["prior_context_chars"] = len(split.prior_context)
        if source.kind == CASE_KIND_INCREMENTAL:
            call["case_kind"] = CASE_KIND_INCREMENTAL
            call["source_transcript_id"] = source.transcript_id
        return _as_result(call, rows)


def _as_result(
    call: Mapping[str, Any], rows: list[dict[str, Any]] | None
) -> CallResult:
    """A :func:`judge_transcript` call row as the shared loop's result."""
    return CallResult(
        outcome=str(call["outcome"]),
        usage=CallUsage(
            prompt_tokens=call["prompt_tokens"],
            completion_tokens=call["completion_tokens"],
            reasoning_tokens=call["reasoning_tokens"],
            latency_s=call["latency_s"],
        ),
        columns={k: v for k, v in call.items() if k not in _LOOP_COLUMNS},
        rows=rows,
    )


class CaptureJudgeScorer:
    """Scorer: :func:`write_summaries`, with the gold file as labels."""

    def __init__(self, transcripts_dir: Path | None = None) -> None:
        self._dir = transcripts_dir

    def score(
        self,
        out_dir: Path,
        arms: Sequence[JudgeArm],
        labels: Mapping[str, list[GoldMemory]] | None = None,
    ) -> dict[str, Any]:
        return write_summaries(
            out_dir, list(arms), gold=labels, transcripts_dir=self._dir
        )


def run_eval(
    transcripts_dir: Path,
    arms: list[JudgeArm],
    out_dir: Path,
    *,
    timeout: float = distill.DEFAULT_TIMEOUT_S,
    max_transcripts: int | None = None,
    gold: Mapping[str, list[GoldMemory]] | None = None,
    client_factory: Callable[[JudgeArm], LLMClient | None] | None = None,
    local_of: Callable[[JudgeArm], bool] | None = None,
    include_ephemeral: bool = False,
    stores: StoreRegistry | None = None,
    case_kinds: Sequence[str] = (CASE_KIND_FULL,),
    split_fraction: float = DEFAULT_SPLIT_FRACTION,
) -> dict[str, Any]:
    """Judge every transcript with every arm and write rows and summaries.

    *case_kinds* picks the case kinds (:data:`CASE_KINDS`); with
    ``incremental`` among them each transcript also yields an incremental
    case split at *split_fraction* of its turns (:func:`split_turn`), which
    is then a run setting a resume is refused on.

    Resumable: a ``(transcript, arm)`` pair that already has a row in
    ``calls.jsonl`` is skipped, failures included (delete the row to retry
    it). A failed or timed-out judge call is recorded and the run goes on.
    *stores*, opened by the caller for reads only, selects the ``labels``
    egress rule; ``None`` keeps the ``strict`` one.

    A fresh client per call, never one reused across calls: distill_session
    runs each call under its own asyncio.run, which closes its loop, and a
    pooled connection a client kept from the previous call is bound to that
    closed loop, so every second call would fail as model_error. The first
    build of an arm is also its validation: a missing key exits 1 before that
    arm is ever called.

    Raises:
        EvalConfigError: the transcript directory is missing, the output
            directory is inside a git work tree, an arm's client cannot be
            built, a recorded call was made with a different arm config, or
            recorded calls were made under a different egress rule or
            include-ephemeral setting. Also when *out_dir* is present but is
            not a directory (a file, or a dangling link).
    """
    build = build_arm_client if client_factory is None else client_factory
    is_local = arm_route_is_local if local_of is None else local_of
    if not transcripts_dir.is_dir():
        msg = f"transcript directory {transcripts_dir} does not exist"
        raise EvalConfigError(msg)
    unknown = sorted(set(case_kinds) - set(CASE_KINDS))
    if unknown or not case_kinds:
        msg = f"case kinds must be among {', '.join(CASE_KINDS)}; got {unknown}"
        raise EvalConfigError(msg)
    if not 0.0 < split_fraction < 1.0:
        msg = f"split fraction must be between 0 and 1, got {split_fraction}"
        raise EvalConfigError(msg)
    settings: dict[str, Any] = {
        "egress_rule": EGRESS_RULE_STRICT if stores is None else EGRESS_RULE_LABELS,
        "include_ephemeral": include_ephemeral,
    }
    if CASE_KIND_INCREMENTAL in case_kinds:
        settings["split_fraction"] = split_fraction
    stage = EvalStage(
        name="judge_eval",
        builder=TranscriptSamples(transcripts_dir, max_transcripts, case_kinds),
        runner=CaptureJudgeRunner(
            transcripts_dir,
            build=build,
            locality={arm.name: is_local(arm) for arm in arms},
            timeout=timeout,
            include_ephemeral=include_ephemeral,
            stores=stores,
            split_fraction=split_fraction,
        ),
        scorer=CaptureJudgeScorer(transcripts_dir),
        case_key="transcript_id",
        calls_file=CALLS_FILE,
        rows_file=CANDIDATES_FILE,
        client_scope="per_call",
        private_data="transcripts and distilled memories",
        fingerprint_hint=_FINGERPRINT_HINT,
    )
    return run_stage(stage, list(arms), out_dir, settings=settings, labels=gold)


# ---------------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------------


_rate = rate
_mean = mean


def _completed(call: Mapping[str, Any]) -> bool:
    """Whether the judge replied on this call (see :data:`_COMPLETED_OUTCOMES`)."""
    return str(call.get("outcome")) in _COMPLETED_OUTCOMES


def _outcome_label(call: Mapping[str, Any]) -> str:
    label = str(call.get("outcome"))
    reason = call.get("unavailable_reason")
    return f"{label}:{reason}" if reason else label


def _match_score(candidate: Mapping[str, Any], gold: GoldMemory) -> float | None:
    """1.0 on an evidence-quote overlap, else the token Jaccard if it clears.

    The contained side must be at least :data:`MIN_EVIDENCE_CHARS` long: a
    word or two is contained in almost any evidence line.
    """
    cand_evidence = normalise_text(str(candidate.get("evidence") or ""))
    gold_evidence = normalise_text(gold.evidence)
    if (
        len(cand_evidence) >= MIN_EVIDENCE_CHARS and cand_evidence in gold_evidence
    ) or (len(gold_evidence) >= MIN_EVIDENCE_CHARS and gold_evidence in cand_evidence):
        return 1.0
    text = f"{candidate.get('title') or ''} {candidate.get('memory') or ''}"
    score = token_jaccard(text, gold.text)
    return score if score >= JACCARD_THRESHOLD else None


def _canonical(value: Mapping[str, Any]) -> str:
    """A content key that orders rows independently of where they came from."""
    return json.dumps(dict(value), sort_keys=True, default=str)


def match_gold(
    candidates: Sequence[Mapping[str, Any]],
    gold: Sequence[GoldMemory],
    *,
    kept: int | None = None,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal one-to-one match of candidates to gold rows (#1375).

    Of every one-to-one pairing over :func:`_match_score`, the one returned
    has the most pairs, then the highest total score, then the most pairs
    with the first *kept* gold rows (default: all of them; an incremental
    case passes its located rows first and its unlocated rows after, so a
    tie goes to a located row). Ties left after that are broken by content,
    not by position: candidates and gold rows are put in a canonical order
    before the assignment, so neither list's order changes the result.

    Returns ``(pairs, unmatched_candidate_indexes, unmatched_gold_indexes)``,
    each sorted, as :func:`match_gold_greedy` does.
    """
    kept_rows = len(gold) if kept is None else kept
    c_order = sorted(
        range(len(candidates)), key=lambda i: (_canonical(candidates[i]), i)
    )
    g_order = sorted(
        range(len(gold)),
        key=lambda j: (j >= kept_rows, _canonical(gold[j].model_dump()), j),
    )
    weights: list[list[Weight | None]] = []
    for c_index in c_order:
        line: list[Weight | None] = []
        for g_index in g_order:
            score = _match_score(candidates[c_index], gold[g_index])
            line.append(
                None
                if score is None
                else (
                    Fraction(1),
                    Fraction(score),
                    Fraction(1 if g_index < kept_rows else 0),
                )
            )
        weights.append(line)
    pairs = sorted(
        (c_order[row], g_order[col]) for row, col in max_weight_assignment(weights)
    )
    paired_candidates = {c for c, _ in pairs}
    paired_gold = {g for _, g in pairs}
    return (
        pairs,
        [i for i in range(len(candidates)) if i not in paired_candidates],
        [i for i in range(len(gold)) if i not in paired_gold],
    )


def match_gold_greedy(
    candidates: Sequence[Mapping[str, Any]], gold: Sequence[GoldMemory]
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedy one-to-one match, candidates in order, each to its best gold row.

    The matcher before #1375, kept for one release so the summaries can show
    its figures (``greedy_*``) beside :func:`match_gold`'s. It depends on the
    order of both lists: a tie goes to the earlier gold row, and a candidate
    can take a row a later candidate needed.

    Returns ``(pairs, unmatched_candidate_indexes, unmatched_gold_indexes)``.
    """
    taken: set[int] = set()
    pairs: list[tuple[int, int]] = []
    unmatched: list[int] = []
    for c_index, candidate in enumerate(candidates):
        best: tuple[float, int] | None = None
        for g_index, row in enumerate(gold):
            if g_index in taken:
                continue
            score = _match_score(candidate, row)
            if score is not None and (best is None or score > best[0]):
                best = (score, g_index)
        if best is None:
            unmatched.append(c_index)
        else:
            taken.add(best[1])
            pairs.append((c_index, best[1]))
    return pairs, unmatched, [i for i in range(len(gold)) if i not in taken]


def _summarise_arm(
    arm: JudgeArm,
    calls: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    outcomes = outcome_counts(calls, _outcome_label)
    asked = [c for c in calls if c.get("latency_s") is not None]
    latencies = [float(c["latency_s"]) for c in asked if _completed(c)]
    failed_latencies = [float(c["latency_s"]) for c in asked if not _completed(c)]
    totals = usage_totals(calls)
    accepted = [c for c in candidates if c.get("accepted")]
    rejected: dict[str, int] = {}
    for row in candidates:
        if row.get("accepted"):
            continue
        label = str(row.get("gate"))
        if row.get("worthiness"):
            label = f"{label}:{row['worthiness']}"
        rejected[label] = rejected.get(label, 0) + 1
    proposed = len(candidates)
    return {
        "arm": arm.name,
        "model": arm.model,
        "provider": arm.provider,
        "reasoning_effort": arm.reasoning_effort,
        "salient_chars": arm.salient_chars,
        "context_tokens": arm.context_tokens,
        "prompt_variant": arm.prompt_variant,
        "evidence_check_meaningful": arm.prompt_variant in QUOTE_EVIDENCE_VARIANTS,
        "local": arm.local,
        "transcripts": len(calls),
        "outcomes": outcomes,
        # Prompts over the arm's declared context_tokens: never sent, and
        # (like every call the judge did not answer) outside both gold
        # denominators. Counted apart so a small-window arm's low figures
        # are not read as poor judgement.
        "skipped_exceeds_context": sum(
            1
            for c in calls
            if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE
        ),
        "judge_calls": len(asked),
        "failures": sum(
            1 for c in calls if c.get("unavailable_reason") == "model_error"
        ),
        "timeouts": sum(1 for c in calls if c.get("unavailable_reason") == "timeout"),
        # Replies with no content: a reasoning model out of completion cap
        # reads as malformed otherwise (see PARSE_ERROR_EMPTY_CONTENT).
        "empty_content_replies": sum(1 for c in calls if c.get("empty_content")),
        "candidates_proposed": proposed,
        "candidates_accepted": len(accepted),
        "rejected_by_gate": dict(sorted(rejected.items())),
        "grounded_rate": _rate(
            sum(1 for c in candidates if c.get("evidence_grounded")), proposed
        ),
        "accepted_grounded_rate": _rate(
            sum(1 for c in accepted if c.get("evidence_grounded")), len(accepted)
        ),
        "evidence_too_short": sum(
            1 for c in candidates if c.get("evidence_check") == EVIDENCE_TOO_SHORT
        ),
        "evidence_in_window_rate": _rate(
            sum(1 for c in candidates if c.get("evidence_in_window")), proposed
        ),
        "duplicate_rate": _rate(
            sum(1 for c in candidates if c.get("within_arm_duplicate")), proposed
        ),
        # Completed calls only; a timeout's latency is the timeout, not the judge.
        "mean_latency_s": _mean(latencies),
        "failed_calls_mean_latency_s": _mean(failed_latencies),
        # reasoning_tokens is an inclusive share of completion_tokens; null
        # when no call reported it.
        **totals,
        "estimated_cost_usd": estimated_cost_usd(
            arm, totals["prompt_tokens"], totals["completion_tokens"]
        ),
    }


_estimated_cost = estimated_cost_usd


def _repeat_metrics(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Repeat rate over an incremental case kind's candidates (:func:`repeat_check`)."""
    measured = [c for c in candidates if c.get("repeat") is not None]
    accepted = [c for c in measured if c.get("accepted")]
    basis: dict[str, int] = {}
    for row in candidates:
        label = str(row.get("repeat_basis"))
        basis[label] = basis.get(label, 0) + 1
    return {
        "repeat_measure": (
            "evidence quote found in the new part (not a repeat) or only in the "
            "prior-context block (a repeat); else the share of the title and "
            f"memory's distinct tokens of >= {REPEAT_MIN_TOKEN_CHARS} chars found "
            f"in the block and not in the new part, a repeat at >= "
            f"{REPEAT_PRIOR_ONLY_SHARE}; fewer than {REPEAT_MIN_TOKENS} tokens is "
            "not measured"
        ),
        "repeat_measured": len(measured),
        "repeat_by_basis": dict(sorted(basis.items())),
        "repeat_rate": _rate(sum(1 for c in measured if c["repeat"]), len(measured)),
        "accepted_repeat_rate": _rate(
            sum(1 for c in accepted if c["repeat"]), len(accepted)
        ),
    }


def _case_kind(call: Mapping[str, Any]) -> str:
    """A call row's case kind; rows written before kinds existed are full."""
    return str(call.get("case_kind") or CASE_KIND_FULL)


@dataclass
class _CasePlacement:
    """What placement did to one incremental case's gold rows."""

    prior_only_excluded: int = 0
    unplaceable_kept: int = 0
    unavailable: bool = False
    #: Rows salient text did not place that the full text (tool I/O
    #: included) placed in the new part (kept) or the prior part (excluded,
    #: and also counted in ``prior_only_excluded``).
    full_text_kept: int = 0
    full_text_prior_only: int = 0
    #: The full text was needed but did not read back to the digest's turns.
    full_text_unavailable: bool = False
    #: Rows found in neither part. Left out of the gold, but still offered to
    #: the matcher (:func:`_gold_match`), so a candidate that matches one is
    #: left out of precision rather than scored as a miss.
    unlocated: list[GoldMemory] = field(default_factory=list)


@dataclass
class _GoldPlacement:
    """What deriving an incremental case kind's gold did, per case id."""

    cases: dict[str, _CasePlacement] = field(default_factory=dict)

    def over(self, case_ids: Iterable[str]) -> _GoldPlacement:
        """The placement of *case_ids* alone (one arm's completed cases)."""
        wanted = set(case_ids)
        return _GoldPlacement(
            {cid: case for cid, case in self.cases.items() if cid in wanted}
        )

    def unlocated_rows(self) -> dict[str, list[GoldMemory]]:
        """The unlocated rows, keyed by incremental case id."""
        return {cid: case.unlocated for cid, case in self.cases.items()}

    @property
    def prior_only_excluded(self) -> int:
        return sum(case.prior_only_excluded for case in self.cases.values())

    @property
    def unlocated_excluded(self) -> int:
        return sum(len(case.unlocated) for case in self.cases.values())

    @property
    def unplaceable_kept(self) -> int:
        return sum(case.unplaceable_kept for case in self.cases.values())

    @property
    def transcripts_unavailable(self) -> int:
        return sum(1 for case in self.cases.values() if case.unavailable)

    @property
    def full_text_kept(self) -> int:
        return sum(case.full_text_kept for case in self.cases.values())

    @property
    def full_text_prior_only(self) -> int:
        return sum(case.full_text_prior_only for case in self.cases.values())

    @property
    def full_text_unavailable(self) -> int:
        return sum(1 for case in self.cases.values() if case.full_text_unavailable)

    def as_dict(self) -> dict[str, Any]:
        return {
            "rule": (
                "evidence is compared as the gold matcher compares it "
                "(case-folded, punctuation dropped), in the salient text first "
                "and, for a row found in neither salient part, in the full text "
                "with tool input and output (gold_rows_kept_by_full_text, "
                "gold_rows_prior_only_by_full_text); a row whose evidence is "
                "found in the whole prior part and not in the new part is the "
                "prior part's and is left out; a row whose evidence is found in "
                "neither part cannot be located and is left out, and a "
                "candidate the matcher pairs with it leaves both denominators "
                "(candidates_paired_with_unlocated_excluded); a row with no "
                f"evidence or evidence under {MIN_EVIDENCE_CHARS} chars cannot "
                "be placed and is kept"
            ),
            "scope": (
                "the transcripts this arm completed, so gold_rows plus the two "
                "excluded counts is their gold rows before exclusion"
            ),
            "gold_rows_prior_only_excluded": self.prior_only_excluded,
            "gold_rows_unlocated_excluded": self.unlocated_excluded,
            "gold_rows_unplaceable_kept": self.unplaceable_kept,
            "transcripts_placement_unavailable": self.transcripts_unavailable,
            "gold_rows_kept_by_full_text": self.full_text_kept,
            "gold_rows_prior_only_by_full_text": self.full_text_prior_only,
            "transcripts_full_text_unavailable": self.full_text_unavailable,
        }


def _parts_at(
    path: Path, split: int, turns_total: int
) -> tuple[str, str, SessionDigest] | None:
    """The salient text before and from turn *split*; ``None`` if it changed.

    The prior part here is every turn before the split, not the tail the
    judge was shown (:func:`repeat_check` reads that): placement asks whose
    gold row it is, and the whole prior part was judged before. The digest
    rides along for :func:`_full_parts_at`.
    """
    try:
        digest = parse_session(path)
    except Exception:
        # GRACEFUL-DEGRADATION: an unreadable transcript only costs the
        # placement; its gold rows are kept and the transcript is counted.
        return None
    if len(digest.turns) != turns_total:
        return None
    return (
        incremental._salient_before(digest, split),
        incremental.slice_digest(digest, split).salient_text,
        digest,
    )


def _tool_input_text(value: Any) -> list[str]:
    """Every string leaf of a ``tool_use`` input, in order (keys dropped)."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [text for item in value.values() for text in _tool_input_text(item)]
    if isinstance(value, list):
        return [text for item in value for text in _tool_input_text(item)]
    return []


def _tool_result_text(content: Any) -> list[str]:
    """A ``tool_result``'s text: a bare string, or its ``text`` blocks."""
    if isinstance(content, str):
        return [content]
    if isinstance(content, list):
        return [
            block["text"]
            for block in content
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        ]
    return []


def _record_events(record: Any) -> list[tuple[bool, bool, str]]:
    """One transcript record's ``(is_turn, sidechain, text)`` events, in order.

    Turns as :func:`~trellis_workers.session_capture.transcripts.parse_session`
    reads them (non-empty ``text`` blocks, or a non-empty string content, of
    user and assistant records); tool I/O as every string of a ``tool_use``
    input and the text of a ``tool_result``.
    """
    if not isinstance(record, dict) or record.get("type") not in ("user", "assistant"):
        return []
    message = record.get("message")
    if not isinstance(message, dict):
        return []
    sidechain = bool(record.get("isSidechain"))
    content = message.get("content")
    if isinstance(content, str):
        return [(True, sidechain, content.strip())] if content.strip() else []
    events: list[tuple[bool, bool, str]] = []
    for block in content if isinstance(content, list) else []:
        if not isinstance(block, dict):
            continue
        kind = block.get("type")
        if kind == "text":
            text = block.get("text")
            if isinstance(text, str) and text.strip():
                events.append((True, sidechain, text.strip()))
        elif kind == "tool_use":
            events.extend(
                (False, sidechain, text)
                for text in _tool_input_text(block.get("input"))
            )
        elif kind == "tool_result":
            events.extend(
                (False, sidechain, text)
                for text in _tool_result_text(block.get("content"))
            )
    return events


def _full_parts_at(
    path: Path, split: int, digest: SessionDigest
) -> tuple[str, str] | None:
    """The full text before and from turn *split*, tool I/O included.

    Salient text drops every ``tool_use`` input and ``tool_result`` output,
    so a gold row quoting a command or its output is never found there
    (#1375). This reads the transcript again and keeps them, each placed
    where it falls between the natural-language turns: tool I/O before turn
    *split* is the prior part's, from it on the new part's. Turns are read
    as :func:`~trellis_workers.session_capture.transcripts.parse_session`
    reads them (``text`` blocks of user and assistant records, sidechain
    records dropped when the file has a main thread), and the result is
    ``None`` unless those turns are exactly *digest*'s, so a disagreement
    leaves a row unlocated rather than placed on the wrong side.

    Offline and eval-only: the text is only searched for gold evidence, and
    nothing read here is written, logged or sent.
    """
    # (is_turn, sidechain, text) in transcript order.
    events: list[tuple[bool, bool, str]] = []
    try:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line) if line.strip() else None
                except (ValueError, RecursionError):
                    continue
                events.extend(_record_events(record))
    except (OSError, UnicodeDecodeError, RecursionError):
        # RecursionError: a tool input nested past the interpreter's limit.
        # Unreadable as a whole rather than read without that record, so
        # the transcript is counted as unavailable.
        return None
    if any(is_turn and not side for is_turn, side, _ in events):
        events = [event for event in events if not event[1]]
    if [text for is_turn, _, text in events if is_turn] != [
        turn.text for turn in digest.turns
    ]:
        return None
    prior: list[str] = []
    new: list[str] = []
    turns_seen = 0
    for is_turn, _, text in events:
        if is_turn:
            turns_seen += 1
        # A turn's index is turns_seen - 1, and tool I/O goes with the last
        # turn before it: I/O between turn split - 1 and turn split (or
        # before the first turn) is the prior part's.
        (prior if turns_seen - 1 < split else new).append(text)
    return "\n".join(prior), "\n".join(new)


def incremental_gold(  # noqa: PLR0912 - one placement rule, read top to bottom
    gold: Mapping[str, list[GoldMemory]],
    calls: Iterable[Mapping[str, Any]],
    transcripts_dir: Path | None,
    *,
    full_text: bool = True,
) -> tuple[dict[str, list[GoldMemory]], _GoldPlacement]:
    """Gold for incremental cases, keyed by incremental case id.

    Evidence is compared after :func:`normalise_text`, as :func:`_match_score`
    compares it. A row is the new part's when its evidence is found there;
    it is left out when found only in the prior part (the prior part's), and
    left out when found in neither (it cannot be located). An unlocated row
    is kept on the placement record, because the matcher still pairs
    candidates with it: a candidate that restates it is then left out of
    precision and counted, rather than scored as a miss for a fact the gold
    set holds (#1356). Rows that cannot be placed (no or
    too-short evidence) are kept, so a repeat that matches one by wording
    still counts as a hit: give gold rows evidence. The split is read from a
    recorded call row; without *transcripts_dir*, or when the transcript no
    longer parses to the recorded turn count, every row is kept and the
    transcript counted.

    Salient text is searched first. A row found in neither salient part is
    then looked for in the full text, tool input and output included
    (:func:`_full_parts_at`), and placed by the same rule; a row salient text
    places never moves (#1375). *full_text* ``False`` skips that step, to
    measure what it changes.
    """
    splits: dict[str, tuple[int, int]] = {}
    for call in calls:
        if _case_kind(call) != CASE_KIND_INCREMENTAL or call.get("split_turn") is None:
            continue
        splits[str(call.get("source_transcript_id"))] = (
            int(call["split_turn"]),
            int(call["turns_total"]),
        )
    placement = _GoldPlacement()
    derived: dict[str, list[GoldMemory]] = {}
    for transcript_id, rows in gold.items():
        case_id = incremental_case_id(transcript_id)
        kept = list(rows)
        recorded = splits.get(transcript_id)
        if recorded is not None:
            case = placement.cases[case_id] = _CasePlacement()
            path = None if transcripts_dir is None else transcripts_dir / transcript_id
            parts = None if path is None else _parts_at(path, *recorded)
            if path is None or parts is None:
                case.unavailable = True
            else:
                prior, new = (normalise_text(part) for part in parts[:2])
                # Read only when a row needs it: (prior, new) or None.
                full: tuple[str, str] | None = None
                full_read = False
                kept = []
                for row in rows:
                    needle = normalise_text(row.evidence)
                    if len(needle) < MIN_EVIDENCE_CHARS:
                        case.unplaceable_kept += 1
                    elif needle in new:
                        pass
                    elif needle in prior:
                        case.prior_only_excluded += 1
                        continue
                    else:
                        # Salient text first, so a row it places never moves;
                        # only a row it cannot place is looked for in the
                        # full text, tool I/O included (#1375).
                        if full_text and not full_read:
                            full_read = True
                            found = _full_parts_at(path, recorded[0], parts[2])
                            if found is None:
                                case.full_text_unavailable = True
                            else:
                                full = (
                                    normalise_text(found[0]),
                                    normalise_text(found[1]),
                                )
                        if full is not None and needle in full[1]:
                            case.full_text_kept += 1
                        elif full is not None and needle in full[0]:
                            case.prior_only_excluded += 1
                            case.full_text_prior_only += 1
                            continue
                        else:
                            case.unlocated.append(row)
                            continue
                    kept.append(row)
        derived[case_id] = kept
    return derived, placement


class _GoldMatch(NamedTuple):
    """What :func:`_gold_match` found over a set of transcripts."""

    matched: int
    accepted: int
    gold_rows: int
    unmatched_candidates: list[Mapping[str, Any]]
    unmatched_gold: list[dict[str, Any]]
    #: Accepted candidates paired with an excluded (unlocated) row: in
    #: neither denominator, and not in ``accepted``.
    paired_with_excluded: int
    #: Those candidates themselves, for ``excluded-candidates-*.jsonl``.
    excluded_candidates: list[Mapping[str, Any]]
    #: The same three counts under :func:`match_gold_greedy`, the matcher
    #: before #1375, reported as ``greedy_*`` for one release.
    greedy_matched: int
    greedy_accepted: int
    greedy_paired_with_excluded: int


def _gold_match(
    candidates: Sequence[Mapping[str, Any]],
    gold: Mapping[str, list[GoldMemory]],
    transcript_ids: Iterable[str],
    excluded: Mapping[str, list[GoldMemory]] | None = None,
) -> _GoldMatch:
    """Match accepted candidates to gold over *transcript_ids*.

    *excluded* holds rows left out of the gold that the matcher still pairs
    with (an incremental case's unlocated rows, :func:`incremental_gold`).
    They are matched in the same assignment as the kept rows, a tie going to
    a kept row (:func:`match_gold`). A candidate paired with one leaves the
    precision denominator and is counted; an excluded row is never a recall
    miss. The greedy figures are computed beside, over the same rows.
    """
    unmatched_candidates: list[Mapping[str, Any]] = []
    unmatched_gold: list[dict[str, Any]] = []
    excluded_candidates: list[Mapping[str, Any]] = []
    matched = accepted_total = gold_total = paired_excluded = 0
    greedy_matched = greedy_accepted = greedy_excluded = 0
    for transcript_id in sorted(transcript_ids):
        rows = [
            c
            for c in candidates
            if c.get("accepted") and str(c["transcript_id"]) == transcript_id
        ]
        refs = list(gold.get(transcript_id, []))
        extra = list((excluded or {}).get(transcript_id, []))
        pairs, lone_candidates, lone_gold = match_gold(
            rows, refs + extra, kept=len(refs)
        )
        dropped = [c_index for c_index, g_index in pairs if g_index >= len(refs)]
        paired_excluded += len(dropped)
        excluded_candidates.extend(rows[i] for i in dropped)
        matched += len(pairs) - len(dropped)
        accepted_total += len(rows) - len(dropped)
        gold_total += len(refs)
        unmatched_candidates.extend(rows[i] for i in lone_candidates)
        unmatched_gold.extend(refs[i].model_dump() for i in lone_gold if i < len(refs))
        greedy_pairs, _, _ = match_gold_greedy(rows, refs + extra)
        greedy_dropped = sum(1 for _, g in greedy_pairs if g >= len(refs))
        greedy_excluded += greedy_dropped
        greedy_matched += len(greedy_pairs) - greedy_dropped
        greedy_accepted += len(rows) - greedy_dropped
    return _GoldMatch(
        matched,
        accepted_total,
        gold_total,
        unmatched_candidates,
        unmatched_gold,
        paired_excluded,
        excluded_candidates,
        greedy_matched,
        greedy_accepted,
        greedy_excluded,
    )


#: How the ``greedy_*`` figures beside each gold block were matched.
GREEDY_FIGURES_NOTE = (
    "greedy_* figures: the matcher before #1375 (candidates in order, each to "
    "its best remaining gold row, a tie to the earlier row), over the same "
    "rows, kept for one release so the shift to the optimal assignment is "
    "visible; the unprefixed figures are primary"
)


def _figures(found: _GoldMatch, *, incremental: bool) -> dict[str, Any]:
    """The scored figures of one :func:`_gold_match`, optimal and greedy."""
    figures: dict[str, Any] = {
        "matched": found.matched,
        "precision": _rate(found.matched, found.accepted),
        "recall": _rate(found.matched, found.gold_rows),
        "greedy_matched": found.greedy_matched,
        "greedy_precision": _rate(found.greedy_matched, found.greedy_accepted),
        "greedy_recall": _rate(found.greedy_matched, found.gold_rows),
    }
    if incremental:
        figures["candidates_paired_with_unlocated_excluded"] = (
            found.paired_with_excluded
        )
        figures["greedy_candidates_paired_with_unlocated_excluded"] = (
            found.greedy_paired_with_excluded
        )
    return figures


def _gold_block(
    arm: JudgeArm,
    calls: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    gold: Mapping[str, list[GoldMemory]],
    out_dir: Path,
    *,
    file_suffix: str = "",
    placement: _GoldPlacement | None = None,
) -> dict[str, Any]:
    """One arm's gold scores; *placement* marks an incremental case kind."""
    recorded = {str(c["transcript_id"]) for c in calls}
    completed = {str(c["transcript_id"]) for c in calls if _completed(c)}
    # A transcript the judge never answered on is not a miss: its gold rows
    # leave both denominators and are counted here by outcome instead.
    not_judged: dict[str, int] = {}
    not_judged_gold_rows = 0
    for call in calls:
        if _completed(call):
            continue
        label = _outcome_label(call)
        not_judged[label] = not_judged.get(label, 0) + 1
        not_judged_gold_rows += len(gold.get(str(call["transcript_id"]), []))
    found = _gold_match(
        candidates,
        gold,
        completed,
        None if placement is None else placement.unlocated_rows(),
    )
    outputs: list[tuple[str, Sequence[Mapping[str, Any]]]] = [
        (
            f"unmatched-candidates-{arm.name}{file_suffix}.jsonl",
            found.unmatched_candidates,
        ),
        (f"unmatched-gold-{arm.name}{file_suffix}.jsonl", found.unmatched_gold),
    ]
    if placement is not None:
        # The candidates that left precision by pairing with an unlocated
        # row, so candidates_paired_with_unlocated_excluded can be audited.
        outputs.append(
            (
                f"excluded-candidates-{arm.name}{file_suffix}.jsonl",
                found.excluded_candidates,
            )
        )
    for name, payload in outputs:
        write_private(
            out_dir / name,
            "".join(json.dumps(row, sort_keys=True) + "\n" for row in payload),
        )
    block: dict[str, Any] = {
        "matcher": (
            "optimal one-to-one assignment over accepted candidates (most "
            "pairs, then highest total score"
            + (", then most located rows" if placement is not None else "")
            + ", remaining ties by content, not order): evidence-quote "
            f"containment (contained side >= {MIN_EVIDENCE_CHARS} chars) scores "
            f"1.0, else normalised token Jaccard >= {JACCARD_THRESHOLD}; "
            + GREEDY_FIGURES_NOTE
        ),
        "gold_rows": found.gold_rows,
        "gold_transcripts_not_judged": len(set(gold) - recorded),
        "transcripts_not_judged_by_outcome": dict(sorted(not_judged.items())),
        "gold_rows_excluded_not_judged": not_judged_gold_rows,
        **_figures(found, incremental=placement is not None),
    }
    if placement is not None:
        block["placement"] = placement.over(completed).as_dict()
    return block


def _intersection_block(
    arms: list[JudgeArm],
    calls_by_arm: Mapping[str, list[dict[str, Any]]],
    candidates_by_arm: Mapping[str, list[dict[str, Any]]],
    gold: Mapping[str, list[GoldMemory]],
    placement: _GoldPlacement | None = None,
) -> dict[str, Any]:
    """Precision and recall per arm over the transcripts every arm completed.

    *placement* marks an incremental case kind, as in :func:`_gold_block`.
    """
    shared: set[str] | None = None
    idle: list[str] = []
    for arm in arms:
        done = {
            str(c["transcript_id"]) for c in calls_by_arm[arm.name] if _completed(c)
        }
        if not done:
            idle.append(arm.name)
        shared = done if shared is None else shared & done
    common = shared or set()
    per_arm: dict[str, Any] = {}
    for arm in arms:
        found = _gold_match(
            candidates_by_arm[arm.name],
            gold,
            common,
            None if placement is None else placement.unlocated_rows(),
        )
        per_arm[arm.name] = {
            "gold_rows": found.gold_rows,
            **_figures(found, incremental=placement is not None),
        }
    block: dict[str, Any] = {"transcripts": len(common), "arms": per_arm}
    if not common:
        block["reason"] = (
            "arms with zero completed transcripts: " + ", ".join(idle)
            if idle
            else "no transcript was completed by every arm"
        )
    return block


def write_summaries(
    out_dir: Path,
    arms: list[JudgeArm],
    *,
    gold: Mapping[str, list[GoldMemory]] | None = None,
    transcripts_dir: Path | None = None,
) -> dict[str, Any]:
    """Summarise every row on disk, per arm, and write ``summary-<arm>.json``.

    Full and incremental cases are never blended: the top level of each
    arm's summary (and ``intersection``) covers full cases only, as it did
    before case kinds existed, and incremental cases get their own
    ``incremental`` block (and ``incremental_intersection``), with the repeat
    rate and gold placed by :func:`incremental_gold` (which re-reads the
    transcripts under *transcripts_dir*).
    """
    calls_by_key = {_key(row): row for row in read_jsonl(out_dir / CALLS_FILE)}
    # A candidate row counts only if its attempt_id is the one on its pair's
    # call row. Anything else is residue of an interrupted attempt (rows
    # written, call row not), whatever the attempt that replaced it produced.
    latest: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in read_jsonl(out_dir / CANDIDATES_FILE):
        call = calls_by_key.get(_key(row))
        if call is not None and row.get("attempt_id") == call.get("attempt_id"):
            latest[(*_key(row), int(row.get("candidate_index", 0)))] = row
    kind_of = {key: _case_kind(row) for key, row in calls_by_key.items()}
    summaries: dict[str, Any] = {}
    by_kind: dict[str, tuple[dict[str, list[Any]], dict[str, list[Any]]]] = {
        kind: ({}, {}) for kind in CASE_KINDS
    }
    # Placement depends only on the transcript and its recorded split, which
    # every arm shares, so it is derived once over all arms' rows.
    derived: dict[str, list[GoldMemory]] = {}
    placement = _GoldPlacement()
    if gold is not None:
        derived, placement = incremental_gold(
            gold,
            (c for k, c in calls_by_key.items() if kind_of[k] == CASE_KIND_INCREMENTAL),
            transcripts_dir,
        )
    any_incremental = False
    for arm in arms:
        arm_calls = [row for key, row in calls_by_key.items() if key[1] == arm.name]
        arm_candidates = [
            row for key, row in sorted(latest.items()) if key[1] == arm.name
        ]
        for kind, (calls_of, candidates_of) in by_kind.items():
            calls_of[arm.name] = [c for c in arm_calls if _case_kind(c) == kind]
            candidates_of[arm.name] = [
                c
                for c in arm_candidates
                if kind_of.get(_key(c), CASE_KIND_FULL) == kind
            ]
        full_calls, full_candidates = (
            by_kind[CASE_KIND_FULL][0][arm.name],
            by_kind[CASE_KIND_FULL][1][arm.name],
        )
        summary = _summarise_arm(arm, full_calls, full_candidates)
        summary["case_kind"] = CASE_KIND_FULL
        if gold is not None:
            summary["gold"] = _gold_block(
                arm, full_calls, full_candidates, gold, out_dir
            )
        inc_calls, inc_candidates = (
            by_kind[CASE_KIND_INCREMENTAL][0][arm.name],
            by_kind[CASE_KIND_INCREMENTAL][1][arm.name],
        )
        if inc_calls:
            any_incremental = True
            block = _summarise_arm(arm, inc_calls, inc_candidates)
            block["case_kind"] = CASE_KIND_INCREMENTAL
            block["skipped_too_few_turns"] = sum(
                1
                for c in inc_calls
                if c.get("outcome") == OUTCOME_SKIPPED_TOO_FEW_TURNS
            )
            block.update(_repeat_metrics(inc_candidates))
            if gold is not None:
                block["gold"] = _gold_block(
                    arm,
                    inc_calls,
                    inc_candidates,
                    derived,
                    out_dir,
                    file_suffix="-" + CASE_KIND_INCREMENTAL,
                    placement=placement,
                )
            summary[CASE_KIND_INCREMENTAL] = block
        write_private(
            out_dir / f"summary-{arm.name}.json",
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
        )
        summaries[arm.name] = summary
    report: dict[str, Any] = {"output_dir": str(out_dir), "arms": summaries}
    if gold is not None:
        report["intersection"] = _intersection_block(
            arms, *by_kind[CASE_KIND_FULL], gold
        )
        if any_incremental:
            report["incremental_intersection"] = _intersection_block(
                arms, *by_kind[CASE_KIND_INCREMENTAL], derived, placement
            )
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

#: Exit codes: 0 ran; 1 an unusable arm/gold file, transcripts or output
#: directory, an arm with no client (missing key, extra or route), an arm whose
#: config or run settings changed since its recorded rows, or (with
#: ``--egress-labels``) a config directory with no ``config.yaml`` or stores
#: that would not open (argparse itself exits 2 on bad arguments).
EXIT_OK = 0
EXIT_CONFIG = 1


def _positive_int(value: str) -> int:
    number = int(value)
    if number <= 0:
        msg = f"must be a positive integer, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return number


def _positive_float(value: str) -> float:
    number = float(value)
    if number <= 0:
        msg = f"must be a positive number, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return number


def _case_kinds(value: str) -> tuple[str, ...]:
    kinds = tuple(part.strip() for part in value.split(",") if part.strip())
    unknown = sorted(set(kinds) - set(CASE_KINDS))
    if unknown or not kinds:
        msg = f"case kinds must be among {', '.join(CASE_KINDS)}, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return kinds


def _fraction(value: str) -> float:
    number = float(value)
    if not 0.0 < number < 1.0:
        msg = f"must be between 0 and 1 exclusive, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return number


def open_label_stores() -> StoreRegistry:
    """The configured stores, for the ``labels`` egress rule's reads only.

    Resolved as the sweep resolves them (``StoreRegistry.from_config_dir()``),
    except that a config directory with no ``config.yaml`` is refused before
    anything is opened or created: the registry would otherwise open empty
    default stores, which know none of the transcripts' packs. The eval only
    reads: pack events from the event log and served rows from the document
    store. It holds no executor and emits nothing.
    """
    config_dir = Path(
        os.environ.get("TRELLIS_CONFIG_DIR", str(Path.home() / ".trellis"))
    )
    if not path_is_present(config_dir / "config.yaml"):
        msg = (
            f"--egress-labels: no config.yaml in {config_dir}; the stores that "
            "served these transcripts' packs are not configured here "
            "(set TRELLIS_CONFIG_DIR)"
        )
        raise EvalConfigError(msg)
    try:
        return StoreRegistry.from_config_dir(config_dir)
    except Exception as exc:
        msg = f"--egress-labels: the configured stores could not be opened: {exc}"
        raise EvalConfigError(msg) from exc


def eval_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-judge``: print the summaries as JSON."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-judge",
        description=(
            "Run the capture judge and gates offline over a transcript directory, "
            "once per arm; write rows and summaries, never to a store."
        ),
    )
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument(
        "--arms", type=Path, required=True, help="YAML or JSON arm file"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="output directory; refused inside a git work tree",
    )
    parser.add_argument("--gold", type=Path, default=None, help="gold JSONL")
    parser.add_argument("--max-transcripts", type=_positive_int, default=None)
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=distill.DEFAULT_TIMEOUT_S,
        help="per judge call, seconds",
    )
    parser.add_argument(
        "--include-ephemeral",
        action="store_true",
        help="judge transcripts from throwaway project directories the sweep skips",
    )
    parser.add_argument(
        "--egress-labels",
        action="store_true",
        help=(
            "apply the sweep's egress rule (labels of the documents each pack "
            "served), reading the configured stores; default is the strict rule"
        ),
    )
    parser.add_argument(
        "--case-kinds",
        type=_case_kinds,
        default=(CASE_KIND_FULL,),
        help=(
            "comma-separated case kinds: full (the whole session) and/or "
            "incremental (the later turns, the earlier ones as prior context); "
            "default full"
        ),
    )
    parser.add_argument(
        "--split-fraction",
        type=_fraction,
        default=DEFAULT_SPLIT_FRACTION,
        help=(
            "incremental cases: the prior part is the first "
            "floor(turns * fraction) turns, clamped to leave one on each side"
        ),
    )
    args = parser.parse_args(argv)
    try:
        arms = load_arms(args.arms)
        gold = None if args.gold is None else load_gold(args.gold)
        stores = open_label_stores() if args.egress_labels else None
        try:
            report = run_eval(
                args.transcripts,
                arms,
                args.output,
                timeout=args.timeout,
                max_transcripts=args.max_transcripts,
                gold=gold,
                include_ephemeral=args.include_ephemeral,
                stores=stores,
                case_kinds=args.case_kinds,
                split_fraction=args.split_fraction,
            )
        finally:
            if stores is not None:
                stores.close()
    except EvalConfigError as exc:
        sys.stderr.write(f"eval-judge: {exc}\n")
        return EXIT_CONFIG
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")
    return EXIT_OK
