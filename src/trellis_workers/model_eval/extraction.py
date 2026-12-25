"""Offline eval of extraction: does each arm find the entities a human expected?

``trellis-session-capture eval-extraction`` takes two private files the
operator supplies (none ships in the repo):

* a **sample** JSONL, one row per source text:
  ``{"id", "text", "expected": {"entities": [...], "edges": [...]}}`` with
  optional ``"sensitivity"`` (``public``, ``internal``, ``confidential`` or
  ``restricted``), optional ``"participant_names"`` (the speaker labels corpus
  sync hands the draft policy for a conversation) and optional ``"metadata"``
  (kept on the row, read by nothing). An expected entity is
  ``{"name", "entity_type"?, "aliases"?}``; an expected edge is
  ``{"source", "target", "edge_kind"?}``, its endpoints naming an expected
  entity by its name or an alias. ``"entities": []`` is scored and means "no
  entity"; an ``expected`` without ``"edges"`` is not scored on edges;
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), each arm
  ``kind: llm``: production's memory extractor,
  :func:`~trellis.extract.save_memory.build_save_memory_extractor`, called as
  :func:`~trellis.extract.memory_ingest_hook.run_memory_extraction` calls it
  (``source_hint="save_memory"``, the same ``ExtractionContext`` budget), with
  an ``LLMClient`` built for the arm by the registry's own provider code. That
  is the path both MCP ``save_memory`` and corpus sync run. Its alias resolver
  answers no match for every mention, because the eval opens no graph, so the
  hybrid's deterministic stage contributes nothing and the LLM stage, its
  prompt (``MEMORY_EXTRACTION_V1``) and its parser produce every draft.

There is no deterministic arm. No shipped deterministic extractor reads
prose: the alias-match stage resolves ``@mentions`` against an existing graph
(empty here), and ``JSONRulesExtractor`` and the trace extractors read
structured input.

**What is scored.** The extractor's result, before
:func:`~trellis.extract.draft_policy.apply_memory_draft_policy` and before
the write path: the ``raw`` figures. The ``policy_kept`` figures score the
subset of the same drafts that policy would keep (it drops a person-typed
draft named as a conversation participant, and every edge naming one); the
eval applies the policy's own predicate rather than the policy, because the
policy logs the names it drops. ``MEMORY_EXTRACTION_V1`` tells the model not
to produce edges, so the edge figures measure output that prompt forbids.

Names are compared after :func:`~trellis.schemas.well_known.normalize_entity_name`
(trim, collapse whitespace, ``casefold``, NFC), on both sides; an expected
entity matches a predicted name equal to its name or any alias. Matching is
one to one in the extractor's order, so a second draft of one entity is an
unsupported extra. Entity types and edge kinds are compared after the
canonicalisers production applies, ignoring case. A predicted edge resolves
each endpoint against the row's expected entities the same way; it is
matched when both endpoints resolve and an unmatched expected edge joins the
same two entities in the same direction; among several such edges, one of the
predicted kind is taken first.

Per arm, for each view: entity ``precision`` (over rows with a predicted
entity), ``recall`` (over rows expecting one) and ``f1`` (over rows with
either), each a mean of per-row values with a bootstrap 95% interval
computed as the embeddings stage computes it, and the same three pooled over
all rows (``micro``); ``type_accuracy`` over matched entities whose expected
row names a type; edge ``precision`` and ``recall`` and ``kind_accuracy``
alike, over rows that expect edges; counts of unsupported entities and
edges and of edges with an endpoint naming no expected entity. An empty
denominator is ``null``. A ``common`` block repeats the figures over the rows
every arm scored. A row is scored when its call is ``ok`` or ``empty``; a
``failed`` call (a transport error, a timeout, a reply the parser could not
read) and a ``withheld`` row are counted and not scored.

**Egress.** A row reaches an arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, and the route is local only when the arm says ``local: true``, read
through :meth:`~trellis.llm.egress.EgressGate.for_route` as production reads
``llm.local``. A row with no label is judged ``restricted``, so an unlabelled
row reaches only a local route.

Output, in a directory refused inside a git work tree: ``calls.jsonl`` (one
row per arm and sample row, with what the arm extracted) and
``summary-<arm>.json``. A resume refuses a changed sample file or a changed arm.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import structlog
import yaml
from pydantic import Field, model_validator

from trellis.core.base import TrellisModel
from trellis.errors import BackendNotInstalledError
from trellis.extract.context import ExtractionContext
from trellis.extract.draft_policy import (
    DEFAULT_PARTICIPANT_LABELS,
    _is_participant_draft,
)
from trellis.extract.llm import _parse_json_with_exception
from trellis.extract.memory_ingest_hook import _MAX_EXTRACT_TOKENS, _MAX_LLM_CALLS
from trellis.extract.save_memory import (
    MEMORY_EXTRACT_MAX_TOKENS,
    build_save_memory_extractor,
)
from trellis.extract.telemetry import ExtractionFailureError
from trellis.llm.egress import EgressGate, may_reach_route
from trellis.llm.routing import LLMConsumer, LLMRoutingError
from trellis.schemas.classification import Sensitivity
from trellis.schemas.well_known import (
    canonicalize_edge_kind,
    canonicalize_entity_type,
    normalize_entity_name,
)
from trellis.stores.registry import StoreRegistry
from trellis_workers.model_eval.contract import (
    OUTCOME_EMPTY,
    OUTCOME_FAILED,
    OUTCOME_OK,
    OUTCOME_WITHHELD,
    CallResult,
    CallUsage,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
    describe_unusable_file,
    no_llm_client_message,
    refuse_unset_api_key_env,
)
from trellis_workers.model_eval.embeddings import bootstrap_ci, file_sha256
from trellis_workers.model_eval.files import read_jsonl, write_private
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import core_summary, mean, outcome_counts, rate

if TYPE_CHECKING:
    from trellis.llm import LLMClient
    from trellis.llm.types import LLMResponse, Message
    from trellis.schemas.extraction import ExtractionResult

logger = structlog.get_logger(__name__)

DEFAULT_TIMEOUT_S = 60.0
CALLS_FILE = "calls.jsonl"

#: The source hint production's memory paths pass the extractor.
SOURCE_HINT = "save_memory"

#: The label a row without one is judged under: the strictest, as the other
#: model-eval stages judge it, so nothing unlabelled leaves the host.
UNLABELLED_AS: Sensitivity = "restricted"

EGRESS_REASON_LABEL = "label_above_route"
#: ``failure_kind`` of a call that raised anything but the extractor's own
#: typed failure (a transport error, a timeout).
FAILURE_ERROR = "error"
#: The extractor's ``failure_kind`` for a reply it could not read.
FAILURE_PARSE = "parse_error"

#: Outcomes whose rows are scored: the extractor answered, with or without drafts.
SCORED_OUTCOMES = frozenset({OUTCOME_OK, OUTCOME_EMPTY})

#: The two views every figure is reported in.
VIEWS: tuple[str, ...] = ("raw", "policy_kept")

#: Printed with every report: production's prompt asks for no edges, so an
#: edge figure measures how often a model ignores that, not its quality.
EDGE_CAVEAT = (
    "edge figures are not a model-quality score: production's prompt tells "
    "the model not to produce edges, and its parser keeps only edges keyed "
    "source_id/target_id, which this stage compares as entity names"
)

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class ExpectedEntity(TrellisModel):
    """An entity a correct extraction names; any alias is also its name."""

    name: str = Field(min_length=1)
    entity_type: str | None = Field(default=None, min_length=1)
    aliases: list[str] = Field(default_factory=list)

    def match_keys(self) -> set[str]:
        """The normalised names a predicted draft matches this entity on."""
        keys = {normalize_entity_name(value) for value in (self.name, *self.aliases)}
        keys.discard("")
        return keys


class ExpectedEdge(TrellisModel):
    """An edge between two expected entities, each named by name or alias."""

    source: str = Field(min_length=1)
    target: str = Field(min_length=1)
    edge_kind: str | None = Field(default=None, min_length=1)


class ExpectedExtraction(TrellisModel):
    """What a correct extraction produces; ``edges=None`` is not scored."""

    entities: list[ExpectedEntity]
    edges: list[ExpectedEdge] | None = None

    @model_validator(mode="after")
    def _names_resolve(self) -> ExpectedExtraction:
        # Fixed messages only: a refusal must not quote a row's text.
        owner: dict[str, int] = {}
        for index, entity in enumerate(self.entities):
            if any(not normalize_entity_name(a) for a in entity.aliases):
                msg = "an expected entity has a blank alias"
                raise ValueError(msg)
            for key in entity.match_keys():
                if owner.setdefault(key, index) != index:
                    msg = "two expected entities share a name or alias"
                    raise ValueError(msg)
        for edge in self.edges or []:
            for end in (edge.source, edge.target):
                if normalize_entity_name(end) not in owner:
                    msg = "an expected edge names no expected entity"
                    raise ValueError(msg)
        return self

    def index(self) -> dict[str, int]:
        """Normalised name or alias -> the expected entity's position."""
        return {
            key: position
            for position, entity in enumerate(self.entities)
            for key in entity.match_keys()
        }


class ExtractionSample(TrellisModel):
    """One source text and the extraction a human expects from it."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    expected: ExpectedExtraction
    sensitivity: Sensitivity | None = None
    #: Extra speaker labels for the draft-policy view, as corpus sync passes
    #: them (``extraction_participant_names``); merged with the policy's
    #: defaults. The extractor itself never reads them.
    participant_names: list[str] = Field(default_factory=list)
    #: Kept on the row; the extractor reads only ``text``.
    metadata: dict[str, Any] = Field(default_factory=dict)


class LLMExtractionArm(EvalArm):
    """Production's memory extractor on one model, built as the registry builds it."""

    kind: Literal["llm"]
    model: str = Field(min_length=1)
    #: The endpoint; ``None`` is the provider's hosted default.
    base_url: str | None = None
    #: Name of the environment variable holding the key, read only when the
    #: client is built. An endpoint that needs no key still needs it set.
    api_key_env: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    provider: Literal["openai", "anthropic"] = "openai"
    #: The operator's declaration that this endpoint keeps data on the host,
    #: as ``llm.local`` in ``config.yaml``; never inferred. Strict: the string
    #: ``"true"`` is refused, not read as a declaration.
    local: bool = Field(default=False, strict=True)
    #: The registry's ``llm.reasoning_effort``; unset sends none.
    reasoning_effort: str | None = Field(default=None, min_length=1)
    #: The completion budget sent with each call. Unset sends the stage's
    #: production default (the extraction or reconcile completion-tokens
    #: knob's default), so an arm without one measures production.
    max_tokens: int | None = Field(default=None, gt=0, strict=True)

    def fingerprint_fields(self) -> dict[str, Any]:
        """Everything a call depends on, never the key's variable.

        An unset ``max_tokens`` is left out, so an arm file written before
        the field existed keeps its fingerprint and its resume.
        """
        fields = super().fingerprint_fields()
        fields.pop("api_key_env", None)
        if fields.get("max_tokens") is None:
            fields.pop("max_tokens", None)
        return fields

    def completion_tokens(self, production_default: int) -> int:
        """The budget this arm sends: its own, else ``production_default``."""
        return production_default if self.max_tokens is None else self.max_tokens


_FINGERPRINT_HINT = (
    " (kind, model, base_url, provider, local, reasoning_effort or max_tokens)"
)


class ExtractionArmFile(TrellisModel):
    """The arm file: ``{"arms": [...]}`` in YAML or JSON."""

    arms: list[LLMExtractionArm] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_unique(self) -> ExtractionArmFile:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            msg = "arm names must be unique"
            raise ValueError(msg)
        return self


def refuse_arm_max_tokens(arms: Sequence[LLMExtractionArm], stage: str) -> None:
    """Refuse an arm that sets ``max_tokens`` on a stage that cannot send it.

    The arm model is shared by every stage, and only the extraction and
    reconcile stages pass the arm's budget to the call; elsewhere a set
    value would be silently ignored and the run would not measure it.
    """
    named = sorted(arm.name for arm in arms if arm.max_tokens is not None)
    if named:
        msg = f"{stage} does not honour an arm's max_tokens; set on: {named}"
        raise EvalConfigError(msg)


def load_arms(path: Path) -> list[LLMExtractionArm]:
    """Read and validate an arm file (``.yaml``/``.yml`` or JSON)."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw = (
            yaml.safe_load(raw_text)
            if path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw_text)
        )
        return ExtractionArmFile.model_validate(raw).arms
    except (OSError, ValueError, yaml.YAMLError) as exc:
        # Never the error's own text: it can quote a key typed into the file.
        msg = (
            f"arm file {path} is not usable: "
            f"{describe_unusable_file(exc, model=ExtractionArmFile)}"
        )
        raise EvalConfigError(msg) from None


def load_sample(path: Path) -> list[ExtractionSample]:
    """Read the sample JSONL; a duplicate id is refused.

    A refusal names the line and the field, never a value: the rows are
    private text.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"sample file {path} is not readable: {describe_unusable_file(exc)}"
        raise EvalConfigError(msg) from None
    rows: list[ExtractionSample] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = ExtractionSample.model_validate(json.loads(line))
        except ValueError as exc:
            msg = (
                f"sample file {path} line {number} is not a sample row: "
                f"{describe_unusable_file(exc, model=ExtractionSample)}"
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
# Routes, clients and egress
# ---------------------------------------------------------------------------


def _arm_registry(arm: LLMExtractionArm) -> StoreRegistry:
    """A store-less registry whose ``llm:`` block is this arm."""
    llm_config: dict[str, Any] = {
        "provider": arm.provider,
        "model": arm.model,
        "api_key_env": arm.api_key_env,
        "local": arm.local,
    }
    if arm.base_url is not None:
        llm_config["base_url"] = arm.base_url
    if arm.reasoning_effort is not None:
        llm_config["reasoning_effort"] = arm.reasoning_effort
    return StoreRegistry(llm_config=llm_config)


def arm_route_is_local(arm: LLMExtractionArm) -> bool:
    """Whether the arm's extraction route is declared local, as production reads it."""
    return route_is_local(arm, LLMConsumer.MEMORY_EXTRACTION)


def route_is_local(arm: LLMExtractionArm, consumer: LLMConsumer) -> bool:
    """Whether the arm's route for *consumer* is declared local, as production reads it.

    A malformed declaration (``local: true`` on a hosted default endpoint) is
    refused here, where production's client build would refuse it, naming the
    arm and never a value.
    """
    registry = _arm_registry(arm)
    try:
        registry.llm_route(consumer)
    except LLMRoutingError as exc:
        msg = (
            f"arm {arm.name!r}: its llm route is not usable "
            f"({type(exc).__name__}); check local, provider and base_url"
        )
        raise EvalConfigError(msg) from None
    return EgressGate.for_route(registry, consumer, None).local


def build_arm_client(arm: LLMExtractionArm) -> LLMClient:
    """The arm's ``LLMClient`` for memory extraction, built by the registry."""
    return build_client_for(arm, LLMConsumer.MEMORY_EXTRACTION)


def build_client_for(arm: LLMExtractionArm, consumer: LLMConsumer) -> LLMClient:
    """The arm's ``LLMClient`` for *consumer*, built by the registry's provider code.

    An unset ``api_key_env`` variable is refused before the registry runs,
    because the registry's debug event names the variable.
    """
    refuse_unset_api_key_env(arm.name, arm.api_key_env)
    try:
        client = _arm_registry(arm).build_llm_client(consumer=consumer)
    except (BackendNotInstalledError, LLMRoutingError) as exc:
        msg = f"arm {arm.name!r}: no LLM client could be built ({type(exc).__name__})"
        raise EvalConfigError(msg) from None
    if client is None:
        raise EvalConfigError(no_llm_client_message(arm.name))
    return client


def may_send(label: Sensitivity | None, *, local: bool) -> bool:
    """Whether a row with *label* (``None``: unlabelled) may reach the route."""
    return may_reach_route(label or UNLABELLED_AS, local=local)


class ArmCallError(Exception):
    """A model call failed; carries the failing exception's class name only."""


class GuardedClient:
    """The arm's client, with a timeout, a clock, a scrubbed error and a record.

    Forwards each call unchanged. An exception is re-raised as
    :class:`ArmCallError` holding only the original's class name, because a
    provider's message can quote the endpoint, where a key may have been
    typed. It keeps the reply's text and usage, which the extractor drops:
    the eval re-derives the parser's salvage verdict and the token split
    from them.

    ``timeout=None`` sets no timeout of its own, for a caller that already
    applies one and must see its own ``TimeoutError`` (the reconcile eval,
    whose :func:`~trellis.mcp.reconcile.judge_reconcile` tells a timeout from
    a model error); the outer cancellation passes through unscrubbed.
    """

    def __init__(self, inner: LLMClient, *, timeout: float | None) -> None:
        self._inner = inner
        self._timeout = timeout
        #: Read by :class:`~trellis.extract.llm.LLMExtractor` for the model's
        #: identity when a reply names none.
        self._default_model = getattr(inner, "_default_model", None)
        self.latency_s: float | None = None
        self.error_class: str | None = None
        self.last: LLMResponse | None = None

    async def generate(
        self,
        *,
        messages: list[Message],
        temperature: float = 0.3,
        max_tokens: int = 500,
        model: str | None = None,
    ) -> LLMResponse:
        started = time.monotonic()
        try:
            response = await asyncio.wait_for(
                self._inner.generate(
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    model=model,
                ),
                timeout=self._timeout,
            )
        except Exception as exc:
            self.error_class = type(exc).__name__
            raise ArmCallError(self.error_class) from None
        finally:
            self.latency_s = round(time.monotonic() - started, 4)
        self.last = response
        return response


# ---------------------------------------------------------------------------
# Running one arm on one row
# ---------------------------------------------------------------------------


def extraction_context() -> ExtractionContext:
    """The context :func:`run_memory_extraction` builds: one call, its token cap."""
    return ExtractionContext(
        allow_llm_fallback=True,
        max_llm_calls=_MAX_LLM_CALLS,
        max_tokens=_MAX_EXTRACT_TOKENS,
    )


def _no_alias(mention: str) -> list[str]:
    """The alias resolver of an empty graph: no mention resolves."""
    del mention
    return []


def policy_marks(
    result: ExtractionResult, participant_names: Sequence[str]
) -> tuple[list[bool], list[bool]]:
    """Which entity and edge drafts the memory draft policy would keep.

    The policy's own participant predicate and edge rule, without calling the
    policy, which logs the names it drops.
    """
    participants = DEFAULT_PARTICIPANT_LABELS | {
        name.strip().lower() for name in participant_names if name and name.strip()
    }
    entity_kept: list[bool] = []
    dropped_keys: set[str] = set()
    for entity in result.entities:
        dropped = _is_participant_draft(entity, participants)
        entity_kept.append(not dropped)
        if dropped:
            dropped_keys.add(entity.name)
            if entity.entity_id is not None:
                dropped_keys.add(entity.entity_id)
    edge_kept = [
        edge.source_id not in dropped_keys and edge.target_id not in dropped_keys
        for edge in result.edges
    ]
    return entity_kept, edge_kept


def predicted_drafts(
    result: ExtractionResult, participant_names: Sequence[str]
) -> dict[str, list[dict[str, Any]]]:
    """The result's drafts as call columns, each marked with the policy's verdict."""
    entity_kept, edge_kept = policy_marks(result, participant_names)
    return {
        "entities": [
            {"name": e.name, "entity_type": e.entity_type, "policy_kept": kept}
            for e, kept in zip(result.entities, entity_kept, strict=True)
        ],
        "edges": [
            {
                "source": e.source_id,
                "target": e.target_id,
                "edge_kind": e.edge_kind,
                "policy_kept": kept,
            }
            for e, kept in zip(result.edges, edge_kept, strict=True)
        ],
    }


def _usage(client: GuardedClient) -> CallUsage:
    response = client.last
    tokens = response.usage if response is not None else None
    if tokens is None:
        return CallUsage(latency_s=client.latency_s)
    return CallUsage(
        prompt_tokens=tokens.prompt_tokens,
        completion_tokens=tokens.completion_tokens,
        reasoning_tokens=tokens.reasoning_tokens,
        latency_s=client.latency_s,
    )


def _salvage_kind(client: GuardedClient) -> str | None:
    """The parser's salvage verdict on the reply, re-derived from its text.

    The extractor reports a salvage only as an event, and the eval has no
    event log; the same parser on the same text gives the same verdict.
    """
    if client.last is None:
        return None
    _parsed, _exc, salvage = _parse_json_with_exception(client.last.content)
    return salvage


def extract_with_llm(
    row: ExtractionSample,
    client: LLMClient,
    *,
    local: bool,
    timeout: float,
    max_tokens: int = MEMORY_EXTRACT_MAX_TOKENS,
) -> CallResult:
    """Production's memory extractor on one row, once the row's label admits the route.

    The extractor is built here, per call, around the arm's client, as the
    MCP wiring builds it, and called as ``run_memory_extraction`` calls it.
    ``max_tokens`` is the completion budget the extractor sends; the default
    is production's.
    """
    if not may_send(row.sensitivity, local=local):
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_LABEL}
        )
    guarded = GuardedClient(client, timeout=timeout)
    # No event_log, unlike production (#1424): an eval arm's failures are
    # this harness's result columns, and rows stamped source_hint="save_memory"
    # would be counted by ``analyze health`` as memories that lost entities.
    extractor = build_save_memory_extractor(
        alias_resolver=_no_alias, llm_client=guarded, max_tokens=max_tokens
    )
    try:
        result = asyncio.run(
            extractor.extract(
                {"doc_id": row.id, "text": row.text},
                source_hint=SOURCE_HINT,
                context=extraction_context(),
            )
        )
    except ExtractionFailureError as exc:
        # The extractor's typed failure: its kind only, never its message.
        return CallResult(
            OUTCOME_FAILED,
            _usage(guarded),
            columns={"failure_kind": exc.failure_kind, "error": type(exc).__name__},
        )
    except Exception as exc:
        # GRACEFUL-DEGRADATION: an error past the extractor is this row's
        # outcome; the class name only, since a message can quote the input.
        columns: dict[str, Any] = {
            "failure_kind": FAILURE_ERROR,
            "error": guarded.error_class or type(exc).__name__,
        }
        return CallResult(OUTCOME_FAILED, _usage(guarded), columns=columns)
    predicted = predicted_drafts(result, row.participant_names)
    answered = bool(predicted["entities"]) or bool(predicted["edges"])
    return CallResult(
        OUTCOME_OK if answered else OUTCOME_EMPTY,
        _usage(guarded),
        columns={
            "predicted": predicted,
            "salvage_kind": _salvage_kind(guarded),
            "llm_calls": result.llm_calls,
        },
    )


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


class ExtractionSamples:
    """The sample rows, in file order; ``id`` is the resume key."""

    def __init__(self, rows: Sequence[ExtractionSample]) -> None:
        self._rows = list(rows)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(row.id, row) for row in self._rows]


ClientBuilder = Callable[[LLMExtractionArm], "LLMClient"]


class ExtractionRunner:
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

    def prepare(self, case: EvalCase) -> ExtractionSample:
        source: ExtractionSample = case.source
        return source

    def needs_client(self, prepared: Any) -> bool:
        del prepared
        return True

    def build_client(self, arm: LLMExtractionArm) -> Any:
        return self._build(arm)

    def run(
        self,
        arm: LLMExtractionArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del case, attempt_id
        return extract_with_llm(
            prepared,
            client,
            local=self._locality[arm.name],
            timeout=self._timeout,
            max_tokens=arm.completion_tokens(MEMORY_EXTRACT_MAX_TOKENS),
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _same_type(want: str, got: str) -> bool:
    return (
        canonicalize_entity_type(want).casefold()
        == canonicalize_entity_type(got).casefold()
    )


def _same_kind(want: str, got: str) -> bool:
    return (
        canonicalize_edge_kind(want).casefold()
        == canonicalize_edge_kind(got).casefold()
    )


def score_row(
    expected: ExpectedExtraction, predicted: Mapping[str, Any]
) -> dict[str, Any]:
    """Counts for one row: matches, extras, type and kind agreement.

    *predicted* is a call's ``predicted`` column (or its policy-kept subset).
    Edge counts are ``None`` when the row expects no edge list.
    """
    index = expected.index()
    entities = predicted.get("entities") or []
    taken: set[int] = set()
    matched = 0
    typed = 0
    typed_right = 0
    for draft in entities:
        position = index.get(normalize_entity_name(str(draft.get("name") or "")))
        if position is None or position in taken:
            continue
        taken.add(position)
        matched += 1
        want = expected.entities[position].entity_type
        if want is not None:
            typed += 1
            typed_right += int(_same_type(want, str(draft.get("entity_type") or "")))
    counts: dict[str, Any] = {
        "entities_expected": len(expected.entities),
        "entities_predicted": len(entities),
        "entities_matched": matched,
        "entities_typed": typed,
        "entities_typed_right": typed_right,
        "edges_expected": None,
        "edges_predicted": None,
        "edges_matched": None,
        "edges_endpoint_unmatched": None,
        "edges_kinded": None,
        "edges_kinded_right": None,
    }
    if expected.edges is None:
        return counts
    open_edges = [
        (
            index[normalize_entity_name(e.source)],
            index[normalize_entity_name(e.target)],
            e,
        )
        for e in expected.edges
    ]
    edges = predicted.get("edges") or []
    edge_matched = 0
    endpoint_unmatched = 0
    kinded = 0
    kinded_right = 0
    for draft in edges:
        source = index.get(normalize_entity_name(str(draft.get("source") or "")))
        target = index.get(normalize_entity_name(str(draft.get("target") or "")))
        if source is None or target is None:
            endpoint_unmatched += 1
            continue
        same_pair = [
            i for i, (s, t, _e) in enumerate(open_edges) if (s, t) == (source, target)
        ]
        if not same_pair:
            continue
        got_kind = str(draft.get("edge_kind") or "")
        # Prefer an open edge of the same kind, so kind agreement does not
        # depend on the order the extractor listed its edges in.
        hit = next(
            (
                i
                for i in same_pair
                if open_edges[i][2].edge_kind is not None
                and _same_kind(open_edges[i][2].edge_kind or "", got_kind)
            ),
            same_pair[0],
        )
        _s, _t, want_edge = open_edges.pop(hit)
        edge_matched += 1
        if want_edge.edge_kind is not None:
            kinded += 1
            kinded_right += int(_same_kind(want_edge.edge_kind, got_kind))
    counts.update(
        edges_expected=len(expected.edges),
        edges_predicted=len(edges),
        edges_matched=edge_matched,
        edges_endpoint_unmatched=endpoint_unmatched,
        edges_kinded=kinded,
        edges_kinded_right=kinded_right,
    )
    return counts


def kept_view(predicted: Mapping[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The drafts the memory draft policy would keep."""
    return {
        part: [d for d in predicted.get(part) or [] if d.get("policy_kept")]
        for part in ("entities", "edges")
    }


def _figure(values: Sequence[float]) -> dict[str, Any]:
    return {"mean": mean(values), "ci95": bootstrap_ci(values), "rows": len(values)}


def _prf(rows: Sequence[Mapping[str, Any]], part: str) -> dict[str, Any]:
    """Macro precision, recall and F1 over *rows*, and their pooled figures."""
    precision: list[float] = []
    recall: list[float] = []
    f1: list[float] = []
    total_tp = total_pred = total_exp = 0
    for counts in rows:
        tp = counts[f"{part}_matched"]
        pred = counts[f"{part}_predicted"]
        exp = counts[f"{part}_expected"]
        total_tp += tp
        total_pred += pred
        total_exp += exp
        if pred:
            precision.append(tp / pred)
        if exp:
            recall.append(tp / exp)
        if pred + exp:
            f1.append(2 * tp / (pred + exp))
    return {
        "precision": _figure(precision),
        "recall": _figure(recall),
        "f1": _figure(f1),
        "micro": {
            "matched": total_tp,
            "predicted": total_pred,
            "expected": total_exp,
            "precision": rate(total_tp, total_pred),
            "recall": rate(total_tp, total_exp),
            "f1": rate(2 * total_tp, total_pred + total_exp),
        },
    }


def extraction_metrics(
    pairs: Sequence[tuple[ExpectedExtraction, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Entity and edge agreement over ``(expected, predicted)`` pairs of scored rows."""
    rows = [score_row(expected, predicted) for expected, predicted in pairs]
    typed = sum(r["entities_typed"] for r in rows)
    entities = {
        **_prf(rows, "entities"),
        "type_accuracy": rate(sum(r["entities_typed_right"] for r in rows), typed),
        "typed": typed,
        "unsupported": sum(
            r["entities_predicted"] - r["entities_matched"] for r in rows
        ),
    }
    edge_rows = [r for r in rows if r["edges_expected"] is not None]
    kinded = sum(r["edges_kinded"] for r in edge_rows)
    edges = {
        **_prf(edge_rows, "edges"),
        "rows": len(edge_rows),
        "kind_accuracy": rate(sum(r["edges_kinded_right"] for r in edge_rows), kinded),
        "kinded": kinded,
        "unsupported": sum(
            r["edges_predicted"] - r["edges_matched"] for r in edge_rows
        ),
        "endpoint_unmatched": sum(r["edges_endpoint_unmatched"] for r in edge_rows),
    }
    return {"rows": len(rows), "entities": entities, "edges": edges}


class ExtractionScorer:
    """Per-arm entity and edge agreement, raw and policy-kept, with core figures."""

    def __init__(self, sample: Sequence[ExtractionSample]) -> None:
        self._sample = {row.id: row for row in sample}

    def _sample_block(self) -> dict[str, Any]:
        rows = list(self._sample.values())
        return {
            "rows": len(rows),
            "unlabelled": sum(1 for row in rows if row.sensitivity is None),
            "expected_entities": sum(len(row.expected.entities) for row in rows),
            "rows_expecting_edges": sum(
                1 for row in rows if row.expected.edges is not None
            ),
            "expected_edges": sum(len(row.expected.edges or []) for row in rows),
        }

    def _views(self, scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        raw: list[tuple[ExpectedExtraction, Mapping[str, Any]]] = [
            (self._sample[str(call["case_id"])].expected, call.get("predicted") or {})
            for call in scored
            if str(call.get("case_id")) in self._sample
        ]
        kept = [(expected, kept_view(predicted)) for expected, predicted in raw]
        return {"raw": extraction_metrics(raw), "policy_kept": extraction_metrics(kept)}

    def score(
        self,
        out_dir: Path,
        arms: Sequence[LLMExtractionArm],
        labels: Any = None,
    ) -> dict[str, Any]:
        del labels
        calls = read_jsonl(out_dir / CALLS_FILE)
        summaries: dict[str, Any] = {}
        scored_by_arm: dict[str, list[dict[str, Any]]] = {}
        for arm in arms:
            mine = [c for c in calls if c.get("arm") == arm.name]
            scored = [c for c in mine if c.get("outcome") in SCORED_OUTCOMES]
            scored_by_arm[arm.name] = scored
            failed = [c for c in mine if c.get("outcome") == OUTCOME_FAILED]
            summary: dict[str, Any] = {
                **core_summary(arm, mine, completed_outcomes=SCORED_OUTCOMES),
                "kind": arm.kind,
                "model": arm.model,
                "local": arm.local,
                "rows_scored": len(scored),
                "llm_calls": sum(int(c.get("llm_calls") or 0) for c in scored),
                "failure_kinds": outcome_counts(
                    failed, lambda c: str(c.get("failure_kind"))
                ),
                "parse_failures": sum(
                    1 for c in failed if c.get("failure_kind") == FAILURE_PARSE
                ),
                "salvaged": outcome_counts(
                    [c for c in scored if c.get("salvage_kind")],
                    lambda c: str(c.get("salvage_kind")),
                ),
                **self._views(scored),
            }
            summaries[arm.name] = summary
        common = _common_ids(scored_by_arm)
        for name, summary in summaries.items():
            summary["common"] = {
                "rows": len(common),
                **self._views(
                    [c for c in scored_by_arm[name] if c.get("case_id") in common]
                ),
            }
            write_private(
                out_dir / f"summary-{name}.json",
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
            )
        return {
            "output_dir": str(out_dir),
            "sample": self._sample_block(),
            "common_rows": len(common),
            "edge_caveat": EDGE_CAVEAT,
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
    arms: Sequence[LLMExtractionArm],
    out_dir: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the sample; return the report.

    *build_client* replaces the registry-built ``LLMClient`` (tests pass a
    fake); the guard, the extractor and the parser around it are unchanged.
    """
    sample = load_sample(sample_path)
    locality = {arm.name: arm_route_is_local(arm) for arm in arms}
    stage = EvalStage(
        name="extraction",
        builder=ExtractionSamples(sample),
        runner=ExtractionRunner(
            locality,
            build_arm_client if build_client is None else build_client,
            timeout=timeout,
        ),
        scorer=ExtractionScorer(sample),
        case_key="case_id",
        calls_file=CALLS_FILE,
        # Each call runs its own event loop (asyncio.run around the
        # extractor), so a client is built per call, as the tag eval does.
        client_scope="per_call",
        private_data="the sample rows and what each arm extracted",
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


def _view_line(label: str, view: Mapping[str, Any]) -> str:
    entities = view["entities"]
    edges = view["edges"]
    return (
        f"  {label} ({view['rows']}): entities p={entities['precision']['mean']} "
        f"r={entities['recall']['mean']} f1={entities['f1']['mean']} "
        f"type_acc={entities['type_accuracy']} "
        f"unsupported={entities['unsupported']}; "
        f"edges ({edges['rows']} rows) p={edges['precision']['mean']} "
        f"r={edges['recall']['mean']} kind_acc={edges['kind_accuracy']} "
        f"endpoint_unmatched={edges['endpoint_unmatched']}"
    )


def _text_report(report: Mapping[str, Any]) -> str:
    sample = report["sample"]
    lines = [
        (
            f"sample: {sample['rows']} rows ({sample['unlabelled']} unlabelled); "
            f"expected entities={sample['expected_entities']} "
            f"edges={sample['expected_edges']} "
            f"(in {sample['rows_expecting_edges']} rows)"
        ),
        f"common rows (scored by every arm): {report['common_rows']}",
        f"note: {report['edge_caveat']}",
    ]
    for name, arm in sorted(report["arms"].items()):
        outcomes = " ".join(f"{k}={v}" for k, v in arm["outcomes"].items())
        salvaged = sum(arm["salvaged"].values())
        lines.append(
            f"{name} ({arm['kind']}): {outcomes} "
            f"parse_failures={arm['parse_failures']} salvaged={salvaged} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
        for view in VIEWS:
            lines.append(_view_line(f"own {view}", arm[view]))
            lines.append(_view_line(f"common {view}", arm["common"][view]))
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_extraction_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-extraction``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-extraction",
        description=(
            "Run production's memory extractor once per arm on each sample row "
            "and score its entities and edges against the expected ones; write "
            "rows and summaries, never to a store."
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
        sys.stderr.write(f"eval-extraction: {error}\n")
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
