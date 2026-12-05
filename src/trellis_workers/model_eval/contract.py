"""The stage contract: what a pipeline stage supplies to be evaluated offline.

A **stage** is one model-backed step of a pipeline (the session-capture judge
is the first). It plugs into the shared loop of
:mod:`trellis_workers.model_eval.runner` as three parts:

* a :class:`SampleBuilder`, which yields :class:`EvalCase` objects, each with
  a stable ``case_id`` (the resume key, so it must not change between runs);
* a :class:`StageRunner`, which executes one arm on one case and returns a
  :class:`CallResult`: a named outcome, a :class:`CallUsage` and the stage's
  own call-row columns plus optional detail rows;
* a :class:`Scorer`, which turns what is on disk (optionally with a labels
  file the stage defines) into per-arm metrics.

A stage that needs a step shared by every case of an arm (an embeddings stage
embeds its corpus once per arm before any query) adds a :class:`CorpusStep`:
a :class:`CorpusBuilder` that yields one arm's batches and a
:class:`StageRunner` that executes one batch. Its batches are calls like any
other, recorded in their own calls file, resumed and refused the same way, and
an arm's cases run only once each of its batches has a row with a ready
outcome.

An **arm** (:class:`EvalArm`) is a named model configuration. The shared
type carries only what every stage needs (a name usable as a file name, a
concurrency limit and optional prices); a chat stage adds its prompt, its
completion cap and its reasoning effort on a subclass, and an embeddings
stage adds none of them.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import typing
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, TypeVar

from pydantic import BaseModel, Field, Tag, ValidationError, field_validator

from trellis.core.base import TrellisModel

#: Outcome names a new stage should use where they fit, so summaries read
#: alike across stages. A stage may name more (the capture judge keeps its
#: own, which predate this module); a runner never leaves the outcome unset.
OUTCOME_OK = "ok"
#: The model replied with nothing usable (no content, no vector).
OUTCOME_EMPTY = "empty"
#: The call was made and failed (transport error, timeout, refusal).
OUTCOME_FAILED = "failed"
#: The case was kept off the arm's route and never sent.
OUTCOME_WITHHELD = "withheld"
#: The case had nothing to evaluate and no call was made.
OUTCOME_SKIPPED = "skipped"

#: The call-row columns every stage writes, whatever its own columns.
#: ``cost_usd`` is written only when the provider reported a cost, so a stage
#: that never reports one keeps the rows it wrote before this module existed.
CORE_CALL_COLUMNS: tuple[str, ...] = (
    "arm",
    "attempt_id",
    "arm_fingerprint",
    "outcome",
    "latency_s",
    "prompt_tokens",
    "completion_tokens",
    "reasoning_tokens",
)
COST_COLUMN = "cost_usd"

_ARM_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")

#: Arm fields that never change what a call asks, so never fingerprinted.
_UNFINGERPRINTED = frozenset(
    {"name", "concurrency", "input_usd_per_mtok", "output_usd_per_mtok"}
)


class EvalConfigError(ValueError):
    """The arm file, gold file or output directory cannot be used."""


def no_llm_client_message(arm_name: str) -> str:
    """Why an arm's ``LLMClient`` could not be built, without the variable's name.

    Never the variable's name: a key typed into ``api_key_env`` would be
    printed.
    """
    return (
        f"arm {arm_name!r}: no LLM client could be built; is the "
        f"environment variable named by api_key_env of arm {arm_name!r} set?"
    )


def refuse_unset_api_key_env(arm_name: str, api_key_env: str) -> None:
    """Raise :class:`EvalConfigError` when *api_key_env* names an unset variable.

    Call it before the registry builds a client: the registry's
    ``llm_api_key_env_unset`` debug event names the variable, so a key typed
    into ``api_key_env`` would reach the logs at ``TRELLIS_LOG_LEVEL=DEBUG``.
    """
    if not os.environ.get(api_key_env):
        raise EvalConfigError(no_llm_client_message(arm_name))


#: What a ``loc`` segment that is not a schema word is printed as.
LOC_PLACEHOLDER = "<key>"
#: The segment pydantic appends when a dict key itself fails validation.
_DICT_KEY_SEGMENT = "[key]"


def _schema_words(annotation: Any, seen: set[type[BaseModel]], words: set[str]) -> None:
    """Add every name a ``loc`` segment can take from *annotation*'s schema.

    Field names and aliases of every model reachable from it, the tags of a
    discriminated union and the string values of a ``Literal``: words the
    schema declares, so never text a file typed.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        if annotation in seen:
            return
        seen.add(annotation)
        for name, info in annotation.model_fields.items():
            words.add(name)
            for alias in (info.alias, info.validation_alias):
                if isinstance(alias, str):
                    words.add(alias)
            _schema_words(info.annotation, seen, words)
            for meta in info.metadata:
                if isinstance(meta, Tag):
                    words.add(meta.tag)
        return
    if typing.get_origin(annotation) is Literal:
        words.update(arg for arg in typing.get_args(annotation) if isinstance(arg, str))
        return
    for meta in getattr(annotation, "__metadata__", ()):
        if isinstance(meta, Tag):
            words.add(meta.tag)
    for arg in typing.get_args(annotation):
        _schema_words(arg, seen, words)


def loc_schema_words(model: type[BaseModel]) -> frozenset[str]:
    """The ``loc`` segments :func:`describe_unusable_file` prints for *model*."""
    words: set[str] = {_DICT_KEY_SEGMENT}
    _schema_words(model, set(), words)
    return frozenset(words)


def _describe_loc(loc: Sequence[int | str], words: frozenset[str]) -> str:
    parts = [
        str(part) if isinstance(part, int) or part in words else LOC_PLACEHOLDER
        for part in loc
    ]
    return ".".join(parts) or "(top level)"


def describe_unusable_file(
    exc: Exception, *, model: type[BaseModel] | None = None
) -> str:
    """Why a config file failed to load, never quoting a value from it.

    An arm file can hold a key typed where its variable's name belongs, and
    pydantic's and YAML's own messages quote the offending input (a YAML
    error prints the line around it), so this names the field or the position
    and the rule only. A pydantic ``loc`` can itself be typed text (a dict
    key, an unknown field name), so a segment is printed only when it is a
    list index or a word *model*'s schema declares (:func:`loc_schema_words`),
    and as ``<key>`` otherwise; without *model* every name segment is
    ``<key>``.
    """
    if isinstance(exc, ValidationError):
        words = loc_schema_words(model) if model is not None else frozenset()
        problems = [
            f"{_describe_loc(error['loc'], words)}: {error['msg']}"
            for error in exc.errors(include_input=False, include_url=False)
        ]
        return f"{len(problems)} invalid field(s): " + "; ".join(problems)
    mark = getattr(exc, "problem_mark", None)
    if mark is not None:
        # Position only: YAML's own problem text can quote a token (an alias,
        # a tag), and a token can be a key.
        return (
            f"YAML error at line {mark.line + 1}, column {mark.column + 1}: "
            "not valid YAML"
        )
    if isinstance(exc, json.JSONDecodeError):
        return f"JSON error at line {exc.lineno}, column {exc.colno}: {exc.msg}"
    if isinstance(exc, OSError):
        return f"{type(exc).__name__}: {exc.strerror or 'cannot be read'}"
    return type(exc).__name__


class EvalArm(TrellisModel):
    """One named model configuration, the part every stage shares.

    Subclass it for a stage's own fields. Override :meth:`fingerprint_fields`
    when some fields must stay out of the fingerprint (a key's variable name)
    or when an older output directory must keep resuming.
    """

    name: str
    #: Calls of this arm in flight at once. ``1`` (the default for every arm)
    #: runs the whole eval serially, in case order. Never fingerprinted.
    concurrency: int = Field(default=1, gt=0)
    #: Optional prices in USD per million prompt / completion tokens. Never
    #: fingerprinted: they change only a summary's ``estimated_cost_usd``.
    input_usd_per_mtok: float | None = Field(default=None, ge=0)
    output_usd_per_mtok: float | None = Field(default=None, ge=0)

    @field_validator("name")
    @classmethod
    def _name_is_a_file_name(cls, value: str) -> str:
        if not _ARM_NAME_RE.match(value):
            msg = "arm name must be 1-64 chars of letters, digits, '.', '_', '-'"
            raise ValueError(msg)
        return value

    def fingerprint_fields(self) -> dict[str, Any]:
        """The fields a call depends on; by default all but name, limit, prices."""
        return {
            key: value
            for key, value in self.model_dump(mode="json").items()
            if key not in _UNFINGERPRINTED
        }

    def fingerprint(self) -> str:
        """A digest of :meth:`fingerprint_fields`; a resume refuses a change."""
        blob = json.dumps(self.fingerprint_fields(), sort_keys=True).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()[:16]


ArmT = TypeVar("ArmT", bound=EvalArm)
ArmT_contra = TypeVar("ArmT_contra", bound=EvalArm, contravariant=True)


@dataclass(frozen=True)
class EvalCase:
    """One input to evaluate. ``case_id`` is stable across runs."""

    case_id: str
    #: Whatever the stage's runner needs to prepare the case (a path, a row).
    source: Any = None


@dataclass(frozen=True)
class CallUsage:
    """What one call cost. ``None`` means not reported, never zero."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    #: An inclusive share of ``completion_tokens``.
    reasoning_tokens: int | None = None
    #: Wall time of the call; ``None`` when no call was made.
    latency_s: float | None = None
    #: A provider-reported cost; summaries otherwise estimate from prices.
    cost_usd: float | None = None


@dataclass
class CallResult:
    """One arm on one case: a named outcome, usage and the stage's columns."""

    outcome: str
    usage: CallUsage = field(default_factory=CallUsage)
    #: The stage's own call-row columns. A key of
    #: :data:`CORE_CALL_COLUMNS`, the case key or a run setting is refused.
    columns: dict[str, Any] = field(default_factory=dict)
    #: Detail rows for the stage's ``rows_file`` (candidates, scores). ``None``
    #: writes nothing; an empty list still touches the file.
    rows: list[dict[str, Any]] | None = None


class SampleBuilder(Protocol):
    """Yields the cases to evaluate, in a stable order."""

    def cases(self) -> list[EvalCase]: ...


class StageRunner(Protocol[ArmT_contra]):
    """Executes one arm on one case. Never writes to a store.

    The loop calls :meth:`prepare` once per case (only when some arm still
    needs it), then, per pending arm, :meth:`build_client` when
    :meth:`needs_client` says a call will be made, then :meth:`run`. A failed
    or empty reply is a named outcome, not an exception; an exception is
    reserved for a configuration the whole run cannot go on with, raised as
    :class:`EvalConfigError`.
    """

    def prepare(self, case: EvalCase) -> Any: ...

    def needs_client(self, prepared: Any) -> bool: ...

    def build_client(self, arm: ArmT_contra) -> Any: ...

    def run(
        self,
        arm: ArmT_contra,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult: ...


class CorpusBuilder(Protocol[ArmT_contra]):
    """Yields one arm's corpus batches, in a stable order.

    Per arm, because an arm may batch differently (its own batch size); each
    batch's ``case_id`` is the resume key and must not change between runs.
    """

    def batches(self, arm: ArmT_contra) -> list[EvalCase]: ...


class Scorer(Protocol[ArmT_contra]):
    """Turns the rows on disk, and optional labels, into per-arm metrics."""

    def score(
        self, out_dir: Path, arms: Sequence[ArmT_contra], labels: Any = None
    ) -> dict[str, Any]: ...


#: Corpus batch outcomes that leave an arm's corpus usable: a batch whose rows
#: were all kept off the route, or that had nothing to send, is complete.
CORPUS_READY_OUTCOMES = frozenset({OUTCOME_OK, OUTCOME_WITHHELD, OUTCOME_SKIPPED})


@dataclass
class CorpusStep:
    """A step run per arm before any of its cases, as batches of calls.

    The loop runs every pending batch of every arm first (with the stage's
    client scope and each arm's concurrency), then runs the stage's cases only
    for an arm each of whose batches has a call row with an outcome in
    :attr:`ready_outcomes`. Any other outcome (a failed batch) keeps that arm's
    cases from running, and from being recorded, while the other arms go on;
    delete the failed batch's row to retry it, and the arm's cases follow.
    A :attr:`check_ready` problem (a batch's stored output lost or unreadable)
    holds the arm back the same way.
    """

    builder: CorpusBuilder[Any]
    runner: StageRunner[Any]
    #: The call-row column holding a batch's ``case_id``.
    case_key: str = "batch_id"
    calls_file: str = "corpus_calls.jsonl"
    rows_file: str | None = None
    ready_outcomes: frozenset[str] = CORPUS_READY_OUTCOMES
    #: The run settings a batch row records and is refused on; ``None`` is
    #: every one. A setting only the cases depend on (the queries file) stays
    #: out, so changing it neither refuses a corpus resume nor re-embeds.
    settings: frozenset[str] | None = None
    #: Called with an arm whose batches all have ready rows, and those rows;
    #: returns why the arm's corpus is unusable all the same, or ``None``.
    check_ready: Callable[[Any, list[dict[str, Any]]], str | None] | None = None


@dataclass
class EvalStage:
    """A stage's three parts and the names its files and rows use."""

    #: The stage's name in log events.
    name: str
    builder: SampleBuilder
    runner: StageRunner[Any]
    scorer: Scorer[Any]
    #: The call-row column holding ``case_id`` (``transcript_id`` for capture).
    case_key: str = "case_id"
    calls_file: str = "calls.jsonl"
    #: Where :attr:`CallResult.rows` go; ``None`` when the stage has none.
    rows_file: str | None = None
    #: ``per_call`` builds a client for every call; ``per_arm`` builds one per
    #: arm and reuses it. Pick ``per_call`` when a client holds state bound to
    #: one event loop and each call runs its own ``asyncio.run``.
    client_scope: Literal["per_call", "per_arm"] = "per_call"
    #: What the outputs hold, for the refusal of a git work tree.
    private_data: str = "eval inputs and outputs"
    #: Appended to the changed-arm refusal: which fields the fingerprint covers.
    fingerprint_hint: str = ""
    #: A step run once per arm before its cases; ``None`` for most stages.
    corpus: CorpusStep | None = None
