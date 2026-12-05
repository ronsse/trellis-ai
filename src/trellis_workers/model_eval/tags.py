"""Offline eval of tagging: does each arm assign the tags a human expected?

``trellis-session-capture eval-tags`` takes two private files the operator
supplies (none ships in the repo):

* a **sample** JSONL, one row per document:
  ``{"id", "text", "expected": {...}}`` with optional ``"sensitivity"``
  (``public``, ``internal``, ``confidential`` or ``restricted``) and optional
  ``"metadata"`` (``title``, ``source_system``, ``file_path``,
  ``entity_type``: what production's classifiers read beside the text).
  ``expected`` names any of the four facets of
  :class:`~trellis.schemas.classification.ContentTags`: ``domain`` (a list,
  or one string), ``content_type``, ``scope`` and ``signal_quality``. A facet
  a row's ``expected`` leaves out is not scored for that row;
  ``"domain": []`` is scored, and means "no domain";
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), each arm one of two
  kinds:

  * ``kind: deterministic`` runs the ingestion-mode pipeline
    (:func:`~trellis.classify.factory.build_ingestion_pipeline`: structural,
    keyword-domain and source-system classifiers, no LLM). Optional
    ``domain_keywords`` stands in for ``classify.domain_keywords`` in
    ``config.yaml`` and is merged over the built-in defaults as that setting
    is. Nothing is sent anywhere and it costs nothing;
  * ``kind: llm`` runs production's LLM tagger,
    :class:`~trellis.classify.classifiers.llm.LLMFacetClassifier` over
    :class:`~trellis_workers.enrichment.service.EnrichmentService` (its
    prompt, its parser, its defaults), with an ``LLMClient`` built for the
    arm by the registry's own provider code, and scores what that classifier
    returns, as the shadow pass (:func:`~trellis.classify.shadow.shadow_classify_item`)
    records it. That classifier maps the model's tags to ``domain`` and
    nothing else to the four facets, so an ``llm`` arm's ``content_type``,
    ``scope`` and ``signal_quality`` coverage is zero by construction: the
    figures say so rather than borrowing the deterministic classifiers'.

**What is scored.** Each facet as the classifier returned it, before
:meth:`~trellis.classify.protocol.MergedClassification.to_content_tags`
fills an absent ``signal_quality`` with ``standard`` and before classify-on-write
drops ``domain``: the eval measures what a classifier says, not what a write
keeps. A single-valued facet is its first value. ``domain`` values are compared
after the enrichment parser's own ``normalize_tag``, on both sides.

Per arm and per facet: ``accuracy`` (exact match over the rows that expected
the facet; a row the arm left blank counts as wrong), ``coverage`` (the share
of those rows the arm gave any value) and ``accuracy_when_answered``; for
``domain``, ``exact_set`` (predicted set equals expected set), ``precision``
(over rows with a predicted domain) and ``recall`` (over rows expecting a
non-empty domain), each a mean of per-row values. Every mean carries a
bootstrap 95% interval, computed as the embeddings stage computes it. A
``common`` block repeats the figures over the rows every arm scored, which is
the set to compare arms on. A row is scored when its call is ``ok`` (some
facet got a value) or ``empty`` (the classifier answered with nothing); a
``failed`` call (a transport error, a timeout, a reply the parser could not
read, a reply with no model identity) and a ``withheld`` row are counted and
not scored.

**Egress.** A row reaches an ``llm`` arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, and the route is local only when the arm says ``local: true``, read
through :meth:`~trellis.llm.egress.EgressGate.for_route` as production reads
``llm.local``. A row with no label is judged ``restricted``, so an unlabelled
row reaches only a local route. The deterministic arm sends nothing and sees
every row.

Output, in a directory refused inside a git work tree: ``calls.jsonl`` (one
row per arm and sample row, with what the arm predicted) and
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
from typing import TYPE_CHECKING, Annotated, Any, Literal

import structlog
import yaml
from pydantic import Discriminator, Field, Tag, field_validator, model_validator

from trellis.classify.classifiers.llm import LLMFacetClassifier
from trellis.classify.factory import build_ingestion_pipeline
from trellis.classify.pipeline import ClassifierPipeline
from trellis.classify.protocol import ClassificationContext
from trellis.classify.refresh import default_context_builder
from trellis.core.base import TrellisModel
from trellis.errors import BackendNotInstalledError
from trellis.llm.egress import EgressGate, may_reach_route
from trellis.llm.routing import LLMConsumer, LLMRoutingError
from trellis.schemas.classification import (
    DOCUMENT_FORM_KEY,
    ContentType,
    Scope,
    Sensitivity,
    SignalQuality,
)
from trellis.stores.registry import StoreRegistry
from trellis_workers.enrichment.service import (
    EnrichmentResult,
    EnrichmentService,
    normalize_tag,
)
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
)
from trellis_workers.model_eval.embeddings import bootstrap_ci, file_sha256
from trellis_workers.model_eval.files import read_jsonl, write_private
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import core_summary, mean, outcome_counts, rate

if TYPE_CHECKING:
    from trellis.llm import LLMClient
    from trellis.llm.types import LLMResponse, Message

logger = structlog.get_logger(__name__)

DEFAULT_TIMEOUT_S = 60.0
CALLS_FILE = "calls.jsonl"

#: The facets scored, in report order. ``domain`` is the one list facet.
FACETS: tuple[str, ...] = ("domain", "content_type", "scope", "signal_quality")
SINGLE_FACETS: tuple[str, ...] = FACETS[1:]

#: The label a row without one is judged under: the strictest, as the other
#: model-eval stages judge it, so nothing unlabelled leaves the host.
UNLABELLED_AS: Sensitivity = "restricted"

EGRESS_REASON_LABEL = "label_above_route"
#: ``failure_kind`` of a call that raised past the classifier, and of a
#: failed call whose enrichment result was never seen.
FAILURE_ERROR = "error"
#: The enrichment parser's ``failure_kind`` for a reply it could not read.
FAILURE_PARSE = "parse_error"

#: Outcomes whose rows are scored: the classifier answered, with or without tags.
SCORED_OUTCOMES = frozenset({OUTCOME_OK, OUTCOME_EMPTY})

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class ExpectedTags(TrellisModel):
    """The tags a human expects; a facet left ``None`` is not scored."""

    domain: list[str] | None = None
    content_type: ContentType | None = None
    scope: Scope | None = None
    signal_quality: SignalQuality | None = None

    @field_validator("domain", mode="before")
    @classmethod
    def _one_domain_is_a_list(cls, value: Any) -> Any:
        return [value] if isinstance(value, str) else value

    @model_validator(mode="after")
    def _expects_something(self) -> ExpectedTags:
        if all(getattr(self, facet) is None for facet in FACETS):
            msg = "expected names no facet"
            raise ValueError(msg)
        return self

    def named(self) -> list[str]:
        """The facets this row is scored on."""
        return [facet for facet in FACETS if getattr(self, facet) is not None]


class TagSample(TrellisModel):
    """One document and the tags a human expects for it."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    expected: ExpectedTags
    sensitivity: Sensitivity | None = None
    #: What production's classifiers read beside the text (``title``,
    #: ``source_system``, ``file_path``, ``entity_type``).
    metadata: dict[str, Any] = Field(default_factory=dict)


class DeterministicTagArm(EvalArm):
    """The ingestion-mode pipeline: deterministic classifiers only, no LLM.

    Its prices default to ``0`` because it makes no model call.
    """

    kind: Literal["deterministic"]
    #: Stands in for ``classify.domain_keywords`` in ``config.yaml``
    #: (``domain -> [keyword, ...]``), merged over the built-in defaults as
    #: that setting is; ``None`` is the defaults alone.
    domain_keywords: dict[str, list[str]] | None = None
    input_usd_per_mtok: float | None = Field(default=0.0, ge=0)
    output_usd_per_mtok: float | None = Field(default=0.0, ge=0)


class LLMTagArm(EvalArm):
    """Production's LLM tagger on one model, built as the registry builds it."""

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

    def fingerprint_fields(self) -> dict[str, Any]:
        """Everything a call depends on, never the key's variable."""
        fields = super().fingerprint_fields()
        fields.pop("api_key_env", None)
        return fields


_ARM_KINDS = frozenset({"deterministic", "llm"})


def _arm_kind(value: Any) -> str | None:
    kind = (
        value.get("kind") if isinstance(value, dict) else getattr(value, "kind", None)
    )
    return kind if isinstance(kind, str) and kind in _ARM_KINDS else None


#: A callable discriminator with a fixed message, because pydantic's own
#: tag error quotes the ``kind`` it was given, and a key can be typed anywhere.
TagArm = Annotated[
    Annotated[DeterministicTagArm, Tag("deterministic")]
    | Annotated[LLMTagArm, Tag("llm")],
    Discriminator(
        _arm_kind,
        custom_error_type="arm_kind",
        custom_error_message="kind must be 'deterministic' or 'llm'",
    ),
]

_FINGERPRINT_HINT = (
    " (kind, domain_keywords, model, base_url, provider, local or reasoning_effort)"
)


class TagArmFile(TrellisModel):
    """The arm file: ``{"arms": [...]}`` in YAML or JSON."""

    arms: list[TagArm] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_unique(self) -> TagArmFile:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            msg = "arm names must be unique"
            raise ValueError(msg)
        return self


def load_arms(path: Path) -> list[DeterministicTagArm | LLMTagArm]:
    """Read and validate an arm file (``.yaml``/``.yml`` or JSON)."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw = (
            yaml.safe_load(raw_text)
            if path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw_text)
        )
        return TagArmFile.model_validate(raw).arms
    except (OSError, ValueError, yaml.YAMLError) as exc:
        # Never the error's own text: it can quote a key typed into the file.
        msg = (
            f"arm file {path} is not usable: "
            f"{describe_unusable_file(exc, model=TagArmFile)}"
        )
        raise EvalConfigError(msg) from None


def load_sample(path: Path) -> list[TagSample]:
    """Read the sample JSONL; a duplicate id is refused.

    A refusal names the line and the field, never a value: the rows are
    private text.
    """
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"sample file {path} is not readable: {describe_unusable_file(exc)}"
        raise EvalConfigError(msg) from None
    rows: list[TagSample] = []
    seen: set[str] = set()
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = TagSample.model_validate(json.loads(line))
        except ValueError as exc:
            msg = (
                f"sample file {path} line {number} is not a sample row: "
                f"{describe_unusable_file(exc, model=TagSample)}"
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


def _arm_registry(arm: LLMTagArm) -> StoreRegistry:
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


def arm_route_is_local(arm: LLMTagArm) -> bool:
    """Whether the arm's route is declared local, read as production reads it.

    A malformed declaration (``local: true`` on a hosted default endpoint) is
    refused here, where production's client build would refuse it, naming the
    arm and never a value.
    """
    registry = _arm_registry(arm)
    try:
        registry.llm_route(LLMConsumer.CLASSIFY_SHADOW)
    except LLMRoutingError as exc:
        msg = (
            f"arm {arm.name!r}: its llm route is not usable "
            f"({type(exc).__name__}); check local, provider and base_url"
        )
        raise EvalConfigError(msg) from None
    return EgressGate.for_route(registry, LLMConsumer.CLASSIFY_SHADOW, None).local


def build_arm_client(arm: LLMTagArm) -> LLMClient:
    """The arm's ``LLMClient``, built by the registry's own provider code."""
    try:
        client = _arm_registry(arm).build_llm_client(
            consumer=LLMConsumer.CLASSIFY_SHADOW
        )
    except (BackendNotInstalledError, LLMRoutingError) as exc:
        msg = f"arm {arm.name!r}: no LLM client could be built ({type(exc).__name__})"
        raise EvalConfigError(msg) from None
    if client is None:
        msg = (
            # Never the variable's name: a key typed into api_key_env would
            # be printed here.
            f"arm {arm.name!r}: no LLM client could be built; is the "
            f"environment variable named by api_key_env of arm {arm.name!r} set?"
        )
        raise EvalConfigError(msg)
    return client


def may_send(label: Sensitivity | None, *, local: bool) -> bool:
    """Whether a row with *label* (``None``: unlabelled) may reach the route."""
    return may_reach_route(label or UNLABELLED_AS, local=local)


class ArmCallError(Exception):
    """A model call failed; carries the failing exception's class name only."""


class GuardedClient:
    """The arm's client, with a timeout, a clock and a scrubbed error.

    Forwards each call unchanged. An exception is re-raised as
    :class:`ArmCallError` holding only the original's class name, because
    :class:`EnrichmentService` logs the exception it catches, and a provider's
    message can quote the endpoint, where a key may have been typed.
    """

    def __init__(self, inner: LLMClient, *, timeout: float) -> None:
        self._inner = inner
        self._timeout = timeout
        #: Read by :class:`EnrichmentService` for the judging model's identity.
        self._default_model = getattr(inner, "_default_model", None)
        self.latency_s: float | None = None
        self.error_class: str | None = None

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
            return await asyncio.wait_for(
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


class RecordingEnrichmentService(EnrichmentService):
    """:class:`EnrichmentService` unchanged, keeping its last result.

    :class:`LLMFacetClassifier` reads the result's tags and drops its token
    usage and ``failure_kind``; the eval needs both.
    """

    last: EnrichmentResult | None = None

    async def enrich(
        self,
        content: str,
        title: str = "",
        existing_tags: list[str] | None = None,
        include_summary: bool = True,
    ) -> EnrichmentResult:
        result = await super().enrich(
            content,
            title=title,
            existing_tags=existing_tags,
            include_summary=include_summary,
        )
        self.last = result
        return result


# ---------------------------------------------------------------------------
# Running one arm on one row
# ---------------------------------------------------------------------------


def sample_context(row: TagSample) -> ClassificationContext:
    """The context production's refresh and shadow passes build for a document."""
    return default_context_builder({"doc_id": row.id, "metadata": dict(row.metadata)})


def _first(values: Any) -> str | None:
    if isinstance(values, str):
        return values or None
    if isinstance(values, list) and values:
        return str(values[0])
    return None


def predicted_facets(tags: Mapping[str, Any]) -> dict[str, Any]:
    """The four facets of a classifier's raw tag map: a list and three scalars."""
    domain = tags.get("domain") or []
    return {
        "domain": [str(value) for value in domain],
        **{facet: _first(tags.get(facet)) for facet in SINGLE_FACETS},
    }


def _answered(predicted: Mapping[str, Any]) -> bool:
    return bool(predicted["domain"]) or any(
        predicted[facet] is not None for facet in SINGLE_FACETS
    )


def _classified(predicted: dict[str, Any], **columns: Any) -> CallResult:
    outcome = OUTCOME_OK if _answered(predicted) else OUTCOME_EMPTY
    return CallResult(outcome, columns={"predicted": predicted, **columns})


def run_deterministic(pipeline: ClassifierPipeline, row: TagSample) -> CallResult:
    """The ingestion-mode pipeline on one row. Sends nothing."""
    started = time.monotonic()
    try:
        merged = pipeline.classify(row.text, context=sample_context(row))
    except Exception as exc:
        # GRACEFUL-DEGRADATION: a classifier error is this row's outcome.
        return CallResult(
            OUTCOME_FAILED,
            CallUsage(latency_s=round(time.monotonic() - started, 4)),
            columns={"failure_kind": FAILURE_ERROR, "error": type(exc).__name__},
        )
    result = _classified(predicted_facets(merged.tags))
    result.usage = CallUsage(latency_s=round(time.monotonic() - started, 4))
    return result


def _usage(enriched: EnrichmentResult | None, client: GuardedClient) -> CallUsage:
    tokens = enriched.usage if enriched is not None else None
    if tokens is None:
        return CallUsage(latency_s=client.latency_s)
    return CallUsage(
        prompt_tokens=tokens.prompt_tokens,
        completion_tokens=tokens.completion_tokens,
        reasoning_tokens=tokens.reasoning_tokens,
        latency_s=client.latency_s,
    )


def classify_with_llm(
    row: TagSample,
    client: LLMClient,
    *,
    local: bool,
    timeout: float,
) -> CallResult:
    """Production's LLM tagger on one row, once the row's label admits the route.

    The classifier is built here, per call, around the arm's client: the same
    :class:`LLMFacetClassifier` over :class:`EnrichmentService` (defaults
    unchanged) the shadow pass builds, called the way the shadow pass calls it.
    """
    if not may_send(row.sensitivity, local=local):
        return CallResult(
            OUTCOME_WITHHELD, columns={"egress_reason": EGRESS_REASON_LABEL}
        )
    guarded = GuardedClient(client, timeout=timeout)
    service = RecordingEnrichmentService(guarded)
    classifier = LLMFacetClassifier(service)
    try:
        result = classifier.classify(row.text, context=sample_context(row))
    except Exception as exc:
        # GRACEFUL-DEGRADATION: an error past the classifier is this row's
        # outcome; the class name only, since a message can quote the input.
        return CallResult(
            OUTCOME_FAILED,
            CallUsage(latency_s=guarded.latency_s),
            columns={"failure_kind": FAILURE_ERROR, "error": type(exc).__name__},
        )
    enriched = service.last
    usage = _usage(enriched, guarded)
    if enriched is None or not enriched.success:
        columns: dict[str, Any] = {
            "failure_kind": (enriched.failure_kind if enriched is not None else None)
            or FAILURE_ERROR
        }
        if guarded.error_class is not None:
            columns["error"] = guarded.error_class
        return CallResult(OUTCOME_FAILED, usage, columns=columns)
    classified = _classified(
        predicted_facets(result.tags),
        document_form=_first(result.tags.get(DOCUMENT_FORM_KEY)),
        confidence=round(float(result.confidence), 4),
    )
    classified.usage = usage
    return classified


# ---------------------------------------------------------------------------
# The stage
# ---------------------------------------------------------------------------


class TagSamples:
    """The sample rows, in file order; ``id`` is the resume key."""

    def __init__(self, rows: Sequence[TagSample]) -> None:
        self._rows = list(rows)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(row.id, row) for row in self._rows]


ClientBuilder = Callable[[LLMTagArm], "LLMClient"]


class TagRunner:
    """Runs one arm on one sample row."""

    def __init__(
        self,
        arms: Sequence[DeterministicTagArm | LLMTagArm],
        locality: Mapping[str, bool],
        build: ClientBuilder,
        *,
        timeout: float,
    ) -> None:
        self._locality = locality
        self._build = build
        self._timeout = timeout
        self._pipelines: dict[str, ClassifierPipeline] = {}
        for arm in arms:
            if isinstance(arm, DeterministicTagArm):
                config = (
                    None
                    if arm.domain_keywords is None
                    else {"domain_keywords": arm.domain_keywords}
                )
                try:
                    self._pipelines[arm.name] = build_ingestion_pipeline(config)
                except ValueError as exc:
                    msg = (
                        f"arm {arm.name!r}: domain_keywords is not usable "
                        f"({type(exc).__name__})"
                    )
                    raise EvalConfigError(msg) from None

    def prepare(self, case: EvalCase) -> TagSample:
        source: TagSample = case.source
        return source

    def needs_client(self, prepared: Any) -> bool:
        # Every row needs one for an llm arm; build_client answers None for
        # the deterministic arm, which sends nothing.
        del prepared
        return True

    def build_client(self, arm: DeterministicTagArm | LLMTagArm) -> Any:
        if isinstance(arm, DeterministicTagArm):
            return None
        return self._build(arm)

    def run(
        self,
        arm: DeterministicTagArm | LLMTagArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del case, attempt_id
        if isinstance(arm, DeterministicTagArm):
            return run_deterministic(self._pipelines[arm.name], prepared)
        return classify_with_llm(
            prepared,
            client,
            local=self._locality[arm.name],
            timeout=self._timeout,
        )


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _domain_set(values: Sequence[str]) -> set[str]:
    return {normalize_tag(value) for value in values}


def _figure(values: Sequence[float]) -> dict[str, Any]:
    return {"mean": mean(values), "ci95": bootstrap_ci(values), "rows": len(values)}


def facet_metrics(
    pairs: Sequence[tuple[ExpectedTags, Mapping[str, Any]]],
) -> dict[str, Any]:
    """Per-facet agreement over ``(expected, predicted)`` pairs of scored rows."""
    block: dict[str, Any] = {}
    for facet in SINGLE_FACETS:
        named = [(getattr(e, facet), p.get(facet)) for e, p in pairs]
        named = [(want, got) for want, got in named if want is not None]
        answered = [(want, got) for want, got in named if got is not None]
        hits = [1.0 if want == got else 0.0 for want, got in named]
        block[facet] = {
            "expected": len(named),
            "answered": len(answered),
            "coverage": rate(len(answered), len(named)),
            "accuracy": _figure(hits),
            "accuracy_when_answered": rate(int(sum(hits)), len(answered)),
        }
    exact: list[float] = []
    precision: list[float] = []
    recall: list[float] = []
    answered_domain = 0
    for expected, predicted in pairs:
        if expected.domain is None:
            continue
        want = _domain_set(expected.domain)
        got = _domain_set(predicted.get("domain") or [])
        exact.append(1.0 if want == got else 0.0)
        if got:
            answered_domain += 1
            precision.append(len(want & got) / len(got))
        if want:
            recall.append(len(want & got) / len(want))
    block["domain"] = {
        "expected": len(exact),
        "answered": answered_domain,
        "coverage": rate(answered_domain, len(exact)),
        "exact_set": _figure(exact),
        "precision": _figure(precision),
        "recall": _figure(recall),
    }
    return block


class TagScorer:
    """Per-arm, per-facet agreement, beside the core summary."""

    def __init__(self, sample: Sequence[TagSample]) -> None:
        self._sample = {row.id: row for row in sample}

    def _sample_block(self) -> dict[str, Any]:
        rows = list(self._sample.values())
        return {
            "rows": len(rows),
            "unlabelled": sum(1 for row in rows if row.sensitivity is None),
            "expected": {
                facet: sum(1 for row in rows if facet in row.expected.named())
                for facet in FACETS
            },
        }

    def _pairs(
        self, scored: Sequence[Mapping[str, Any]]
    ) -> list[tuple[ExpectedTags, Mapping[str, Any]]]:
        return [
            (self._sample[str(call["case_id"])].expected, call.get("predicted") or {})
            for call in scored
            if str(call.get("case_id")) in self._sample
        ]

    def score(
        self,
        out_dir: Path,
        arms: Sequence[DeterministicTagArm | LLMTagArm],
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
                "rows_scored": len(scored),
                "failure_kinds": outcome_counts(
                    failed, lambda c: str(c.get("failure_kind"))
                ),
                "parse_failures": sum(
                    1 for c in failed if c.get("failure_kind") == FAILURE_PARSE
                ),
                "facets": facet_metrics(self._pairs(scored)),
            }
            if isinstance(arm, LLMTagArm):
                summary["model"] = arm.model
                summary["local"] = arm.local
            summaries[arm.name] = summary
        common = _common_ids(scored_by_arm)
        for name, summary in summaries.items():
            summary["common"] = {
                "rows": len(common),
                "facets": facet_metrics(
                    self._pairs(
                        [c for c in scored_by_arm[name] if c.get("case_id") in common]
                    )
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
            "arms": summaries,
        }


def _common_ids(scored_by_arm: Mapping[str, Sequence[Mapping[str, Any]]]) -> set[str]:
    """The row ids every arm scored: the one set arms compare on.

    An arm's own figures average over its own scored rows, and a row withheld
    from one arm (a hosted arm, a labelled row) or failed on it leaves that
    arm's denominator only, so two arms' own figures can rest on different
    rows; the common set cannot.
    """
    shared: set[str] | None = None
    for scored in scored_by_arm.values():
        ids = {str(c.get("case_id")) for c in scored}
        shared = ids if shared is None else shared & ids
    return shared or set()


def run_eval(
    sample_path: Path,
    arms: Sequence[DeterministicTagArm | LLMTagArm],
    out_dir: Path,
    *,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the sample; return the report.

    *build_client* replaces the registry-built ``LLMClient`` (tests pass a
    fake); the guard, the classifier and the parser around it are unchanged.
    """
    sample = load_sample(sample_path)
    locality = {
        arm.name: arm_route_is_local(arm) for arm in arms if isinstance(arm, LLMTagArm)
    }
    stage = EvalStage(
        name="tag_agreement",
        builder=TagSamples(sample),
        runner=TagRunner(
            arms,
            locality,
            build_arm_client if build_client is None else build_client,
            timeout=timeout,
        ),
        scorer=TagScorer(sample),
        case_key="case_id",
        calls_file=CALLS_FILE,
        # Each call runs its own event loop (LLMFacetClassifier.classify), so
        # a client is built per call, as the capture judge builds its own.
        client_scope="per_call",
        private_data="the sample rows and what each arm predicted",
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


def _text_report(report: Mapping[str, Any]) -> str:
    sample = report["sample"]
    expected = " ".join(f"{k}={v}" for k, v in sample["expected"].items())
    lines = [
        (
            f"sample: {sample['rows']} rows ({sample['unlabelled']} unlabelled); "
            f"expected: {expected}"
        ),
        f"common rows (scored by every arm): {report['common_rows']}",
    ]

    def figures(facets: Mapping[str, Any]) -> str:
        domain = facets["domain"]
        parts = [
            (
                f"domain exact={domain['exact_set']['mean']} "
                f"p={domain['precision']['mean']} r={domain['recall']['mean']} "
                f"cov={domain['coverage']}"
            )
        ]
        parts += [
            f"{facet} acc={facets[facet]['accuracy']['mean']} "
            f"cov={facets[facet]['coverage']}"
            for facet in SINGLE_FACETS
        ]
        return "; ".join(parts)

    for name, arm in sorted(report["arms"].items()):
        outcomes = " ".join(f"{k}={v}" for k, v in arm["outcomes"].items())
        lines.append(
            f"{name} ({arm['kind']}): {outcomes} "
            f"parse_failures={arm['parse_failures']} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
        lines.append(f"  own ({arm['rows_scored']}): {figures(arm['facets'])}")
        lines.append(
            f"  common ({arm['common']['rows']}): {figures(arm['common']['facets'])}"
        )
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_tags_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-tags``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-tags",
        description=(
            "Tag each sample row once per arm (the deterministic ingestion "
            "pipeline, or production's LLM tagger on a model) and score each "
            "facet against the expected tags; write rows and summaries, never "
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
        sys.stderr.write(f"eval-tags: {error}\n")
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
