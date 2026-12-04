"""Offline eval of embedding models: does each one retrieve the known-relevant rows?

``trellis-session-capture eval-embeddings`` takes three private files the
operator supplies (none ships in the repo):

* a **corpus** JSONL, one ``{"id", "text"}`` row per document, with an optional
  ``"sensitivity"`` label (``public``, ``internal``, ``confidential`` or
  ``restricted``);
* a **queries** JSONL, one ``{"query_id", "text", "relevant_ids": [...]}`` row
  per query, with optional graded ``"relevance": {id: grade}`` (an integer
  ``>= 1``; a listed id with no grade is grade 1) and an optional
  ``"sensitivity"``;
* an **arm** file (YAML or JSON, ``{"arms": [...]}``), one
  :class:`EmbedArm` per model: its OpenAI-compatible endpoint (a local
  server, the router or a hosted API), the environment variable naming its
  key, optional ``dimensions``, a ``batch_size``, a ``concurrency`` and
  optional prices.

Per arm it embeds the corpus once, in batches (the model-eval harness's
corpus step, resumable batch by batch), then embeds each query and ranks the
arm's corpus by cosine similarity in memory. The scorer reports recall@k for
each requested k, MRR and nDCG@10 over the scored queries, each with a
bootstrap 95% interval, beside tokens, latency and cost.

**What it embeds.** A corpus row's text is cut at
:data:`~trellis.retrieve.embed_limits.EMBED_INPUT_CHAR_CAP`, as ingest cuts a
document's; a query is embedded as given, as retrieval embeds an intent.

**Egress.** A row reaches an arm only when
:func:`~trellis.llm.egress.may_reach_route` admits its label on that arm's
route, and the route is local only when the arm says ``local: true``, read
through :meth:`~trellis.llm.egress.EgressGate.for_embedder` as production
reads ``embeddings.local``. A row with no label is judged ``restricted``, the
rule the judge stage applies to content it cannot read: an unlabelled file
reaches no route that is not declared local. A withheld corpus row is counted
on its batch row and is absent from that arm's index (a relevant id withheld
is a miss for that arm, and is counted); a withheld query is an outcome
(``withheld``), never sent and never scored.

**Relevant ids missing from the corpus** are counted, per query and in the
run's ``queries`` block, and leave the denominators; a query none of whose
relevant ids is in the corpus is ``skipped`` (``no_relevant_in_corpus``).

Output, in a directory refused inside a git work tree: ``corpus_calls.jsonl``
(one row per arm and batch), ``calls.jsonl`` (one row per arm and query, with
each relevant id's rank), ``vectors/<arm>/<batch>.npz`` (float32 vectors and
their ids) and ``summary-<arm>.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np
import structlog
import yaml
from pydantic import Field, ValidationError, model_validator

from trellis.core.base import TrellisModel
from trellis.core.path_presence import path_is_present
from trellis.errors import ConfigError
from trellis.llm.egress import EgressGate, may_reach_route
from trellis.retrieve.embed_limits import EMBED_INPUT_CHAR_CAP
from trellis.schemas.classification import Sensitivity
from trellis.stores.registry import StoreRegistry
from trellis_workers.model_eval.contract import (
    OUTCOME_EMPTY,
    OUTCOME_FAILED,
    OUTCOME_OK,
    OUTCOME_SKIPPED,
    OUTCOME_WITHHELD,
    CallResult,
    CallUsage,
    CorpusStep,
    EvalArm,
    EvalCase,
    EvalConfigError,
    EvalStage,
)
from trellis_workers.model_eval.files import open_private, read_jsonl, write_private
from trellis_workers.model_eval.runner import run_stage
from trellis_workers.model_eval.summary import core_summary, mean, usage_totals

logger = structlog.get_logger(__name__)

DEFAULT_KS: tuple[int, ...] = (5, 10, 20)
#: The cutoff of the reported nDCG.
NDCG_AT = 10
DEFAULT_BATCH_SIZE = 32
DEFAULT_TIMEOUT_S = 60.0
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 0
#: An interval needs at least this many values to resample.
_MIN_BOOTSTRAP_VALUES = 2

CALLS_FILE = "calls.jsonl"
CORPUS_CALLS_FILE = "corpus_calls.jsonl"
VECTORS_DIR = "vectors"

#: The label a row without one is judged under: the strictest, as the judge
#: stage judges content it cannot read, so nothing unlabelled leaves the host.
UNLABELLED_AS: Sensitivity = "restricted"

EGRESS_REASON_LABEL = "label_above_route"
SKIP_NO_RELEVANT = "no_relevant_in_corpus"
SKIP_EMPTY_INDEX = "no_corpus_embedded"

EXIT_OK = 0
EXIT_CONFIG = 1


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------


class CorpusRow(TrellisModel):
    """One document of the corpus."""

    id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    sensitivity: Sensitivity | None = None


class QueryRow(TrellisModel):
    """One query and the corpus ids a human judged relevant to it."""

    query_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    relevant_ids: list[str] = Field(default_factory=list)
    #: Graded relevance; an id here need not repeat in ``relevant_ids``.
    relevance: dict[str, int] = Field(default_factory=dict)
    sensitivity: Sensitivity | None = None

    @model_validator(mode="after")
    def _names_something_relevant(self) -> QueryRow:
        if not self.relevant_ids and not self.relevance:
            msg = "a query needs relevant_ids or relevance"
            raise ValueError(msg)
        if any(grade < 1 for grade in self.relevance.values()):
            msg = "a relevance grade is an integer >= 1"
            raise ValueError(msg)
        return self

    def grades(self) -> dict[str, int]:
        """Each relevant id's grade: its ``relevance`` entry, else 1."""
        grades = dict.fromkeys(self.relevant_ids, 1)
        grades.update(self.relevance)
        return grades


class EmbedArm(EvalArm):
    """One embedding model to evaluate, on an OpenAI-compatible endpoint.

    ``name``, ``concurrency`` and the prices come from
    :class:`~trellis_workers.model_eval.contract.EvalArm`; an embeddings arm
    states ``output_usd_per_mtok: 0`` for its cost to be estimated.
    """

    model: str = Field(min_length=1)
    #: The endpoint; ``None`` is the provider's hosted default.
    base_url: str | None = None
    #: Name of the environment variable holding the key, read only when the
    #: client is built. An endpoint that needs no key still needs it set.
    api_key_env: str = Field(min_length=1)
    provider: Literal["openai"] = "openai"
    #: Sent as ``dimensions`` when set (for models that can shorten).
    dimensions: int | None = Field(default=None, gt=0)
    batch_size: int = Field(default=DEFAULT_BATCH_SIZE, gt=0, le=2048)
    #: The operator's declaration that this endpoint keeps data on the host,
    #: as ``embeddings.local`` in ``config.yaml``; never inferred.
    local: bool = False

    def fingerprint_fields(self) -> dict[str, Any]:
        """Everything a call or a batch depends on, never the key's variable."""
        fields = super().fingerprint_fields()
        fields.pop("api_key_env", None)
        return fields


_FINGERPRINT_HINT = " (model, base_url, provider, dimensions, batch_size, local)"


class EmbedArmFile(TrellisModel):
    """The arm file: ``{"arms": [...]}`` in YAML or JSON."""

    arms: list[EmbedArm] = Field(min_length=1)

    @model_validator(mode="after")
    def _names_unique(self) -> EmbedArmFile:
        names = [arm.name for arm in self.arms]
        if len(set(names)) != len(names):
            msg = "arm names must be unique"
            raise ValueError(msg)
        return self


def load_arms(path: Path) -> list[EmbedArm]:
    """Read and validate an arm file (``.yaml``/``.yml`` or JSON)."""
    try:
        raw_text = path.read_text(encoding="utf-8")
        raw = (
            yaml.safe_load(raw_text)
            if path.suffix.lower() in {".yaml", ".yml"}
            else json.loads(raw_text)
        )
        return EmbedArmFile.model_validate(raw).arms
    except (OSError, ValueError, yaml.YAMLError) as exc:
        msg = f"arm file {path} is not usable: {exc}"
        raise EvalConfigError(msg) from exc


def _load_jsonl(path: Path, kind: str) -> list[dict[str, Any]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        msg = f"{kind} file {path} is not readable: {exc}"
        raise EvalConfigError(msg) from exc
    rows: list[dict[str, Any]] = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError as exc:
            msg = f"{kind} file {path} line {number} is not JSON: {exc}"
            raise EvalConfigError(msg) from exc
        if not isinstance(row, dict):
            msg = f"{kind} file {path} line {number} is not an object"
            raise EvalConfigError(msg)
        rows.append({"_line": number, **row})
    return rows


def load_corpus(path: Path) -> list[CorpusRow]:
    """Read the corpus JSONL; a duplicate id is refused."""
    rows: list[CorpusRow] = []
    seen: set[str] = set()
    for raw in _load_jsonl(path, "corpus"):
        number = raw.pop("_line")
        try:
            row = CorpusRow.model_validate(raw)
        except ValidationError as exc:
            msg = f"corpus file {path} line {number} is not a corpus row: {exc}"
            raise EvalConfigError(msg) from exc
        if row.id in seen:
            msg = f"corpus file {path} line {number}: duplicate id"
            raise EvalConfigError(msg)
        seen.add(row.id)
        rows.append(row)
    if not rows:
        msg = f"corpus file {path} has no rows"
        raise EvalConfigError(msg)
    return rows


def load_queries(path: Path) -> list[QueryRow]:
    """Read the queries JSONL; a duplicate ``query_id`` is refused."""
    rows: list[QueryRow] = []
    seen: set[str] = set()
    for raw in _load_jsonl(path, "queries"):
        number = raw.pop("_line")
        try:
            row = QueryRow.model_validate(raw)
        except ValidationError as exc:
            msg = f"queries file {path} line {number} is not a query row: {exc}"
            raise EvalConfigError(msg) from exc
        if row.query_id in seen:
            msg = f"queries file {path} line {number}: duplicate query_id"
            raise EvalConfigError(msg)
        seen.add(row.query_id)
        rows.append(row)
    if not rows:
        msg = f"queries file {path} has no rows"
        raise EvalConfigError(msg)
    return rows


def file_sha256(path: Path) -> str:
    """The file's content digest, recorded so a resume refuses a changed input."""
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as exc:
        msg = f"{path} is not readable: {exc}"
        raise EvalConfigError(msg) from exc


# ---------------------------------------------------------------------------
# Routes and egress
# ---------------------------------------------------------------------------


def _arm_registry(arm: EmbedArm) -> StoreRegistry:
    """A store-less registry whose ``embeddings:`` block is this arm."""
    return StoreRegistry(
        embedding_config={
            "provider": arm.provider,
            "model": arm.model,
            "base_url": arm.base_url,
            "api_key_env": arm.api_key_env,
            "local": arm.local,
        }
    )


def arm_embedder_is_local(arm: EmbedArm) -> bool:
    """Whether the arm's embedder is declared local, read as production reads it.

    A malformed declaration (``local: true`` on the hosted default endpoint)
    is refused here, where production's ``embedding_fn`` would raise.
    """
    registry = _arm_registry(arm)
    try:
        registry.embedding_local  # noqa: B018 - raises on a bad declaration
    except ConfigError as exc:
        msg = f"arm {arm.name!r}: {exc}"
        raise EvalConfigError(msg) from exc
    return EgressGate.for_embedder(registry, None).local


def may_send(label: Sensitivity | None, *, local: bool) -> bool:
    """Whether a row with *label* (``None``: unlabelled) may reach the route."""
    return may_reach_route(label or UNLABELLED_AS, local=local)


# ---------------------------------------------------------------------------
# The embedder client and the one place a text is sent
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EmbedReply:
    """One batch's vectors, in input order, and its reported prompt tokens."""

    vectors: list[list[float]]
    prompt_tokens: int | None = None


class Embedder(Protocol):
    """What the stage needs from a client: one call per batch of texts."""

    def embed_batch(self, texts: list[str]) -> EmbedReply: ...


class OpenAICompatibleEmbedder:
    """An :class:`Embedder` over an OpenAI-compatible ``/embeddings`` endpoint."""

    def __init__(self, arm: EmbedArm, *, timeout: float) -> None:
        key = os.environ.get(arm.api_key_env)
        if not key:
            msg = (
                f"arm {arm.name!r}: environment variable {arm.api_key_env} is not "
                "set (an endpoint that needs no key still needs it set)"
            )
            raise EvalConfigError(msg)
        try:
            from openai import OpenAI  # noqa: PLC0415
        except ModuleNotFoundError as exc:
            msg = "the openai package is required: pip install trellis-ai[llm-openai]"
            raise EvalConfigError(msg) from exc
        self._model = arm.model
        self._dimensions = arm.dimensions
        self._client = OpenAI(api_key=key, base_url=arm.base_url, timeout=timeout)

    def embed_batch(self, texts: list[str]) -> EmbedReply:
        kwargs: dict[str, Any] = {"input": texts, "model": self._model}
        if self._dimensions is not None:
            kwargs["dimensions"] = self._dimensions
        resp = self._client.embeddings.create(**kwargs)
        data = sorted(resp.data, key=lambda item: item.index)
        usage = getattr(resp, "usage", None)
        tokens = getattr(usage, "prompt_tokens", None)
        return EmbedReply(
            vectors=[list(item.embedding) for item in data],
            prompt_tokens=tokens if isinstance(tokens, int) else None,
        )


@dataclass(frozen=True)
class _Sent:
    vectors: np.ndarray | None
    usage: CallUsage
    error: str | None = None
    empty: bool = False


def _send(client: Embedder, texts: list[str], *, dimensions: int | None) -> _Sent:
    """The stage's one embedder call; every egress check is made before it."""
    started = time.monotonic()
    try:
        reply = client.embed_batch(texts)
    except Exception as exc:
        # GRACEFUL-DEGRADATION: a failed call is the arm's outcome, not the
        # run's; the class name only, since a message can quote the input.
        latency = round(time.monotonic() - started, 4)
        return _Sent(None, CallUsage(latency_s=latency), error=type(exc).__name__)
    usage = CallUsage(
        prompt_tokens=reply.prompt_tokens,
        latency_s=round(time.monotonic() - started, 4),
    )
    if not reply.vectors:
        return _Sent(None, usage, empty=True)
    lengths = {len(vector) for vector in reply.vectors}
    if len(reply.vectors) != len(texts) or len(lengths) != 1 or 0 in lengths:
        return _Sent(None, usage, error="reply_shape")
    matrix = np.asarray(reply.vectors, dtype=np.float32)
    if not np.isfinite(matrix).all():
        return _Sent(None, usage, error="reply_not_finite")
    if dimensions is not None and matrix.shape[1] != dimensions:
        return _Sent(None, usage, error="reply_dimensions")
    return _Sent(matrix, usage)


# ---------------------------------------------------------------------------
# Vectors on disk
# ---------------------------------------------------------------------------


def _arm_vectors_dir(out_dir: Path, arm_name: str) -> Path:
    path = out_dir / VECTORS_DIR / arm_name
    for each in (out_dir / VECTORS_DIR, path):
        # exist_ok: arms on parallel pools create the shared parent at once.
        each.mkdir(mode=0o700, exist_ok=True)
        each.chmod(0o700)
    return path


def write_batch_vectors(
    out_dir: Path, arm_name: str, batch_id: str, ids: list[str], vectors: np.ndarray
) -> None:
    """Write one batch's ids and float32 vectors, owner-only, atomically."""
    target = _arm_vectors_dir(out_dir, arm_name) / f"{batch_id}.npz"
    partial = target.with_suffix(".partial")
    fd = open_private(partial, os.O_WRONLY | os.O_TRUNC)
    with os.fdopen(fd, "wb") as handle:
        np.savez(handle, ids=np.asarray(ids, dtype=str), vectors=vectors)
    partial.replace(target)


@dataclass(frozen=True)
class ArmIndex:
    """One arm's embedded corpus: ids in corpus order, unit-length rows."""

    ids: list[str]
    unit: np.ndarray

    @property
    def size(self) -> int:
        return len(self.ids)


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.asarray(matrix / np.where(norms == 0, 1.0, norms), dtype=np.float32)


def load_arm_index(out_dir: Path, arm_name: str, batch_ids: Sequence[str]) -> ArmIndex:
    """The arm's batches, in batch order; a batch with no file sent nothing."""
    ids: list[str] = []
    blocks: list[np.ndarray] = []
    for batch_id in batch_ids:
        path = out_dir / VECTORS_DIR / arm_name / f"{batch_id}.npz"
        if not path_is_present(path):
            continue
        with np.load(path, allow_pickle=False) as data:
            ids.extend(str(each) for each in data["ids"])
            blocks.append(np.asarray(data["vectors"], dtype=np.float32))
    if not blocks:
        return ArmIndex([], np.zeros((0, 0), dtype=np.float32))
    widths = {block.shape[1] for block in blocks}
    if len(widths) != 1:
        msg = f"arm {arm_name!r}: corpus batches hold vectors of widths {widths}"
        raise EvalConfigError(msg)
    return ArmIndex(ids, _unit_rows(np.vstack(blocks)))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def query_metrics(
    relevant: Sequence[tuple[int, int | None]], ks: Sequence[int]
) -> dict[str, float]:
    """recall@k per k, reciprocal rank and nDCG@10 for one query.

    *relevant* holds ``(grade, rank)`` for each relevant id in the corpus;
    ``rank`` is 1-based, or ``None`` when the arm's index lacks the id (its
    row was withheld from the arm). Gain is linear in the grade; recall counts
    ids, whatever their grade.
    """
    total = len(relevant)
    ranks = [rank for _grade, rank in relevant if rank is not None]
    metrics: dict[str, float] = {}
    for k in ks:
        hits = sum(1 for rank in ranks if rank <= k)
        metrics[f"recall@{k}"] = hits / total if total else 0.0
    metrics["rr"] = 1.0 / min(ranks) if ranks else 0.0
    dcg = sum(
        grade / math.log2(rank + 1)
        for grade, rank in relevant
        if rank is not None and rank <= NDCG_AT
    )
    ideal = sorted((grade for grade, _rank in relevant), reverse=True)[:NDCG_AT]
    idcg = sum(grade / math.log2(i + 2) for i, grade in enumerate(ideal))
    metrics[f"ndcg@{NDCG_AT}"] = dcg / idcg if idcg else 0.0
    return metrics


def bootstrap_ci(
    values: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> list[float] | None:
    """A percentile bootstrap 95% interval of the mean; ``None`` under two values."""
    if len(values) < _MIN_BOOTSTRAP_VALUES:
        return None
    data = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, len(data), size=(resamples, len(data)))
    means = data[picks].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return [round(float(low), 4), round(float(high), 4)]


# ---------------------------------------------------------------------------
# The stage: corpus batches, query cases, scorer
# ---------------------------------------------------------------------------


class CorpusBatches:
    """One arm's corpus, cut into batches of its ``batch_size``."""

    def __init__(self, corpus: Sequence[CorpusRow]) -> None:
        self._corpus = list(corpus)

    def batches(self, arm: EmbedArm) -> list[EvalCase]:
        size = arm.batch_size
        return [
            EvalCase(f"batch-{start // size:06d}", self._corpus[start : start + size])
            for start in range(0, len(self._corpus), size)
        ]


ClientBuilder = Callable[[EmbedArm], Embedder]


class CorpusEmbedRunner:
    """Embeds one batch of the corpus for one arm and stores its vectors."""

    def __init__(
        self, out_dir: Path, locality: Mapping[str, bool], build: ClientBuilder
    ) -> None:
        self._out_dir = out_dir
        self._locality = locality
        self._build = build

    def prepare(self, case: EvalCase) -> Any:
        return case.source

    def needs_client(self, prepared: Any) -> bool:
        return bool(prepared)

    def build_client(self, arm: EmbedArm) -> Embedder:
        return self._build(arm)

    def run(
        self,
        arm: EmbedArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del attempt_id
        rows: list[CorpusRow] = prepared
        local = self._locality[arm.name]
        send = [row for row in rows if may_send(row.sensitivity, local=local)]
        columns: dict[str, Any] = {
            "rows": len(rows),
            "rows_withheld": len(rows) - len(send),
            "rows_embedded": 0,
        }
        if not send:
            columns["egress_reason"] = EGRESS_REASON_LABEL
            return CallResult(OUTCOME_WITHHELD, columns=columns)
        sent = _send(
            client,
            [row.text[:EMBED_INPUT_CHAR_CAP] for row in send],
            dimensions=arm.dimensions,
        )
        if sent.error is not None:
            return CallResult(
                OUTCOME_FAILED, sent.usage, columns={**columns, "error": sent.error}
            )
        if sent.vectors is None:
            return CallResult(OUTCOME_EMPTY, sent.usage, columns=columns)
        ids = [row.id for row in send]
        write_batch_vectors(self._out_dir, arm.name, case.case_id, ids, sent.vectors)
        columns["rows_embedded"] = len(send)
        columns["vector_width"] = int(sent.vectors.shape[1])
        return CallResult(OUTCOME_OK, sent.usage, columns=columns)


@dataclass(frozen=True)
class PreparedQuery:
    """A query with its relevant ids split by whether the corpus holds them."""

    row: QueryRow
    #: ``id -> grade`` for the relevant ids the corpus holds.
    present: dict[str, int]
    missing: int


class QuerySamples:
    """The queries, in file order; ``case_id`` is the ``query_id``."""

    def __init__(self, queries: Sequence[QueryRow]) -> None:
        self._queries = list(queries)

    def cases(self) -> list[EvalCase]:
        return [EvalCase(query.query_id, query) for query in self._queries]


class QueryRunner:
    """Embeds one query for one arm and ranks the arm's corpus by cosine."""

    def __init__(
        self,
        out_dir: Path,
        corpus: CorpusBatches,
        corpus_ids: set[str],
        locality: Mapping[str, bool],
        build: ClientBuilder,
    ) -> None:
        self._out_dir = out_dir
        self._corpus = corpus
        self._corpus_ids = corpus_ids
        self._locality = locality
        self._build = build
        self._indexes: dict[str, ArmIndex] = {}
        self._lock = threading.Lock()

    def prepare(self, case: EvalCase) -> PreparedQuery:
        row: QueryRow = case.source
        grades = row.grades()
        present = {key: g for key, g in grades.items() if key in self._corpus_ids}
        return PreparedQuery(row, present, len(grades) - len(present))

    def needs_client(self, prepared: Any) -> bool:
        return bool(prepared.present)

    def build_client(self, arm: EmbedArm) -> Embedder:
        return self._build(arm)

    def _index(self, arm: EmbedArm) -> ArmIndex:
        with self._lock:
            if arm.name not in self._indexes:
                batch_ids = [batch.case_id for batch in self._corpus.batches(arm)]
                self._indexes[arm.name] = load_arm_index(
                    self._out_dir, arm.name, batch_ids
                )
            return self._indexes[arm.name]

    def run(  # noqa: PLR0911 - one return per named outcome
        self,
        arm: EmbedArm,
        case: EvalCase,
        prepared: Any,
        client: Any,
        *,
        attempt_id: str,
    ) -> CallResult:
        del case, attempt_id
        query: PreparedQuery = prepared
        columns: dict[str, Any] = {
            "relevant_total": len(query.present) + query.missing,
            "relevant_missing": query.missing,
        }
        if not query.present:
            columns["skip_reason"] = SKIP_NO_RELEVANT
            return CallResult(OUTCOME_SKIPPED, columns=columns)
        if not may_send(query.row.sensitivity, local=self._locality[arm.name]):
            columns["egress_reason"] = EGRESS_REASON_LABEL
            return CallResult(OUTCOME_WITHHELD, columns=columns)
        index = self._index(arm)
        if index.size == 0:
            columns["skip_reason"] = SKIP_EMPTY_INDEX
            return CallResult(OUTCOME_SKIPPED, columns=columns)
        sent = _send(client, [query.row.text], dimensions=arm.dimensions)
        if sent.error is not None:
            return CallResult(
                OUTCOME_FAILED, sent.usage, columns={**columns, "error": sent.error}
            )
        if sent.vectors is None:
            return CallResult(OUTCOME_EMPTY, sent.usage, columns=columns)
        if sent.vectors.shape[1] != index.unit.shape[1]:
            return CallResult(
                OUTCOME_FAILED,
                sent.usage,
                columns={**columns, "error": "query_width_mismatch"},
            )
        scores = index.unit @ _unit_rows(sent.vectors)[0]
        # Stable: a tie keeps corpus order, so a rank never depends on a run.
        order = np.argsort(-scores, kind="stable")
        rank_of = {index.ids[int(pos)]: place + 1 for place, pos in enumerate(order)}
        relevant = [
            {"id": key, "grade": grade, "rank": rank_of.get(key)}
            for key, grade in sorted(query.present.items())
        ]
        columns["relevant"] = relevant
        columns["relevant_withheld"] = sum(1 for r in relevant if r["rank"] is None)
        columns["corpus_size"] = index.size
        return CallResult(OUTCOME_OK, sent.usage, columns=columns)


def _column_sum(rows: Sequence[Mapping[str, Any]], column: str) -> int:
    return sum(int(row.get(column) or 0) for row in rows)


class RecallScorer:
    """Per-arm recall@k, MRR and nDCG@10, beside the core summary."""

    def __init__(
        self,
        corpus: CorpusBatches,
        queries: Sequence[QueryRow],
        corpus_ids: set[str],
        ks: Sequence[int],
    ) -> None:
        self._corpus = corpus
        self._queries = list(queries)
        self._corpus_ids = corpus_ids
        self._ks = list(ks)

    def _queries_block(self) -> dict[str, Any]:
        missing = [
            sum(1 for key in q.grades() if key not in self._corpus_ids)
            for q in self._queries
        ]
        none_present = sum(
            1
            for q in self._queries
            if not any(key in self._corpus_ids for key in q.grades())
        )
        return {
            "total": len(self._queries),
            "with_missing_relevant": sum(1 for n in missing if n),
            "missing_relevant_ids": sum(missing),
            "no_relevant_in_corpus": none_present,
        }

    def _metrics(self, scored: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        per_query = [
            query_metrics(
                [(int(r["grade"]), r["rank"]) for r in call["relevant"]], self._ks
            )
            for call in scored
        ]
        names = [f"recall@{k}" for k in self._ks] + ["rr", f"ndcg@{NDCG_AT}"]
        block: dict[str, Any] = {}
        for name in names:
            values = [m[name] for m in per_query]
            label = "mrr" if name == "rr" else name
            block[label] = mean(values)
            block[f"{label}_ci95"] = bootstrap_ci(values)
        return block

    def score(
        self, out_dir: Path, arms: Sequence[EmbedArm], labels: Any = None
    ) -> dict[str, Any]:
        del labels
        calls = read_jsonl(out_dir / CALLS_FILE)
        corpus_calls = read_jsonl(out_dir / CORPUS_CALLS_FILE)
        summaries: dict[str, Any] = {}
        for arm in arms:
            mine = [c for c in calls if c.get("arm") == arm.name]
            batches = [c for c in corpus_calls if c.get("arm") == arm.name]
            expected = {b.case_id for b in self._corpus.batches(arm)}
            ready = {
                str(c.get("batch_id"))
                for c in batches
                if c.get("outcome") in {OUTCOME_OK, OUTCOME_WITHHELD, OUTCOME_SKIPPED}
            }
            scored = [c for c in mine if c.get("outcome") == OUTCOME_OK]
            totals = usage_totals([*batches, *mine])
            summary: dict[str, Any] = {
                "arm": arm.name,
                "model": arm.model,
                "local": arm.local,
                "corpus": {
                    **core_summary(arm, batches),
                    "batches_expected": len(expected),
                    "complete": expected <= ready,
                    "rows_embedded": _column_sum(batches, "rows_embedded"),
                    "rows_withheld": _column_sum(batches, "rows_withheld"),
                },
                "queries": core_summary(
                    arm, mine, completed_outcomes=frozenset({OUTCOME_OK})
                ),
                "queries_scored": len(scored),
                "queries_with_relevant_withheld": sum(
                    1 for c in scored if c.get("relevant_withheld")
                ),
                "metrics": self._metrics(scored),
                "prompt_tokens": totals["prompt_tokens"],
                "estimated_cost_usd": core_summary(arm, [*batches, *mine])[
                    "estimated_cost_usd"
                ],
            }
            write_private(
                out_dir / f"summary-{arm.name}.json",
                json.dumps(summary, indent=2, sort_keys=True) + "\n",
            )
            summaries[arm.name] = summary
        return {
            "output_dir": str(out_dir),
            "ks": self._ks,
            "queries": self._queries_block(),
            "arms": summaries,
        }


def run_eval(
    corpus_path: Path,
    queries_path: Path,
    arms: list[EmbedArm],
    out_dir: Path,
    *,
    ks: Sequence[int] = DEFAULT_KS,
    timeout: float = DEFAULT_TIMEOUT_S,
    build_client: ClientBuilder | None = None,
) -> dict[str, Any]:
    """Run every arm over the corpus and the queries; return the report.

    *build_client* replaces the OpenAI-compatible client (tests pass a fake).
    """
    corpus = load_corpus(corpus_path)
    queries = load_queries(queries_path)
    corpus_ids = {row.id for row in corpus}
    locality = {arm.name: arm_embedder_is_local(arm) for arm in arms}

    def default_build(arm: EmbedArm) -> Embedder:
        return OpenAICompatibleEmbedder(arm, timeout=timeout)

    build = default_build if build_client is None else build_client
    batches = CorpusBatches(corpus)
    stage = EvalStage(
        name="embeddings_recall",
        builder=QuerySamples(queries),
        runner=QueryRunner(out_dir, batches, corpus_ids, locality, build),
        scorer=RecallScorer(batches, queries, corpus_ids, ks),
        case_key="query_id",
        calls_file=CALLS_FILE,
        client_scope="per_arm",
        private_data="the corpus, the queries and their vectors",
        fingerprint_hint=_FINGERPRINT_HINT,
        corpus=CorpusStep(
            builder=batches,
            runner=CorpusEmbedRunner(out_dir, locality, build),
            calls_file=CORPUS_CALLS_FILE,
        ),
    )
    settings = {
        "corpus_sha256": file_sha256(corpus_path),
        "queries_sha256": file_sha256(queries_path),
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


def _ks(value: str) -> list[int]:
    try:
        ks = sorted({int(part) for part in value.split(",") if part.strip()})
    except ValueError as exc:
        msg = f"must be comma-separated positive integers, got {value!r}"
        raise argparse.ArgumentTypeError(msg) from exc
    if not ks or ks[0] <= 0:
        msg = f"must be comma-separated positive integers, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return ks


def _text_report(report: Mapping[str, Any]) -> str:
    queries = report["queries"]
    lines = [
        (
            f"queries: {queries['total']} "
            f"(missing relevant ids: {queries['missing_relevant_ids']} in "
            f"{queries['with_missing_relevant']} queries; "
            f"none in corpus: {queries['no_relevant_in_corpus']})"
        ),
    ]
    for name, arm in sorted(report["arms"].items()):
        metrics = arm["metrics"]
        recalls = " ".join(
            f"recall@{k}={metrics.get(f'recall@{k}')}" for k in report["ks"]
        )
        lines.append(
            f"{name}: corpus_complete={arm['corpus']['complete']} "
            f"scored={arm['queries_scored']} {recalls} mrr={metrics.get('mrr')} "
            f"ndcg@{NDCG_AT}={metrics.get(f'ndcg@{NDCG_AT}')} "
            f"prompt_tokens={arm['prompt_tokens']} "
            f"estimated_cost_usd={arm['estimated_cost_usd']}"
        )
    lines.append(f"output: {report['output_dir']}")
    return "\n".join(lines) + "\n"


def eval_embeddings_main(argv: list[str]) -> int:
    """``trellis-session-capture eval-embeddings``: print the summaries."""
    parser = argparse.ArgumentParser(
        prog="trellis-session-capture eval-embeddings",
        description=(
            "Embed a corpus and its queries once per arm and score how well each "
            "arm retrieves the known-relevant ids; write rows, vectors and "
            "summaries, never to a store."
        ),
    )
    parser.add_argument("--corpus", type=Path, required=True, help="corpus JSONL")
    parser.add_argument("--queries", type=Path, required=True, help="queries JSONL")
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
        "--k",
        type=_ks,
        default=list(DEFAULT_KS),
        help="comma-separated recall cutoffs (default 5,10,20)",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=DEFAULT_TIMEOUT_S,
        help="per embedding call, seconds",
    )
    parser.add_argument("--format", dest="output_format", choices=("json", "text"))
    args = parser.parse_args(argv)
    output_format = args.output_format or "json"
    report: dict[str, Any] | None = None
    error: str | None = None
    try:
        arms = load_arms(args.arms)
        report = run_eval(
            args.corpus,
            args.queries,
            arms,
            args.output,
            ks=args.k,
            timeout=args.timeout,
        )
    except EvalConfigError as exc:
        error = str(exc)
    exit_code = EXIT_CONFIG if error is not None else EXIT_OK
    if error is not None:
        sys.stderr.write(f"eval-embeddings: {error}\n")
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
