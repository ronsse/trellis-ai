"""Pack builder — orchestrates search strategies to assemble retrieval packs.

Failure semantics (C2 Phase 4):

* A single configured strategy that raises is treated as a hard
  failure: the build cannot meaningfully assemble a pack without it.
  :class:`PackAssemblyError` is raised. Required-strategy failures
  never produce a quiet empty pack.
* When **multiple** strategies are configured and one (or more) fails,
  the build continues with the survivors. Each failure is recorded in
  a :class:`StrategyFailure` and surfaced in the ``PACK_ASSEMBLED``
  event payload under ``strategy_failures``. If **all** strategies
  fail the build raises :class:`PackAssemblyError`.
* A configured reranker that raises is treated as a hard failure for
  the same reason — the caller asked for reranked relevance, and
  silently falling back to the unranked order would mask the misconfig.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from functools import partial
from typing import Any, NamedTuple, TypeVar

import structlog

from trellis.classify.dedup.minhash import MinHashIndex
from trellis.core.base import utc_now
from trellis.core.error_sanitize import (
    SUPPRESSED_MARKER,
    sanitize_error_message,
    summarize_exception,
)
from trellis.core.hashing import content_hash
from trellis.core.pack_holdout import (
    HOLDOUT_ADVISORY_IDS_KEY,
    HOLDOUT_ITEMS_KEY,
    HOLDOUT_KEY,
    HOLDOUT_RATE_KEY,
    HOLDOUT_SECTIONS_KEY,
    is_held_out,
)
from trellis.core.precedent_document import is_promoted_precedent_document
from trellis.core.variants import VARIANTS_KEY, active_variants
from trellis.learning.scoring import normalize_intent_family
from trellis.meta.agents import META_AGENT_PREFIX
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.retrieve.authority_rank import (
    AuthorityRankConfig,
    apply_authority_rank,
    authority_rank_telemetry,
    resolve_authority_rank_config,
)
from trellis.retrieve.class_prior import (
    CLASS_PRIOR_REJECTION_REASON,
    PARENTS_AND_CHUNKS_SCOPE,
    ClassPriorConfig,
    ParentFormResolver,
    apply_class_prior,
    class_prior_telemetry,
    effective_form,
    resolve_class_prior_config,
)
from trellis.retrieve.concentration import measure_parent_concentration
from trellis.retrieve.disclosure import (
    DEFAULT_DISCLOSURE,
    DISCLOSURE_OFF,
    SESSION_DEDUP_POINTER_REPEAT_REASON,
    DisclosureConfig,
    DisclosureResult,
    apply_disclosure,
)
from trellis.retrieve.evaluate import QualityReport
from trellis.retrieve.excerpts import (
    DEFAULT_CONTENT_FLOOR,
    EXCERPT_MAX_CHARS,
    ContentFloorConfig,
    apply_content_floor,
)
from trellis.retrieve.feedback_prior import (
    FeedbackEvidenceProvider,
    FeedbackPriorConfig,
    MemoizedEvidence,
    feedback_prior_step,
    resolve_feedback_prior_config,
)
from trellis.retrieve.formatters import format_index_line
from trellis.retrieve.lifecycle import (
    ARCHIVED_REJECTION_REASON,
    DEMOTED_REJECTION_REASON,
    SUPERSEDED_REJECTION_REASON,
    partition_archived,
    partition_demoted,
    partition_superseded,
)
from trellis.retrieve.nearby import (
    NEARBY_KEY,
    NearbyMode,
    build_nearby,
    nearby_event_block,
    resolve_nearby_mode,
)
from trellis.retrieve.noise import (
    NOISE_REJECTION_REASON,
    partition_by_signal_quality,
    resolve_signal_quality_spec,
)
from trellis.retrieve.parent_verdicts import (
    ParentVerdictCache,
    parent_document_form,
    partition_by_parent_archived,
    partition_by_parent_signal_quality,
)
from trellis.retrieve.precedents import (
    PRECEDENT_WITHHELD_UNREADABLE,
    PrecedentClearance,
)
from trellis.retrieve.public_pack import (
    project_for_public,
    readable_stored_copy,
)
from trellis.retrieve.public_rank import PublicRead, public_read_slot
from trellis.retrieve.relevance_cutoff import (
    RelevanceCutoffConfig,
    RelevanceCutoffResult,
    apply_relevance_cutoff,
    merge_native_scores,
    native_scores_of,
    pack_metadata_for,
    resolve_relevance_cutoff_config,
    stamp_native_scores,
)
from trellis.retrieve.relevance_cutoff import (
    holdout_telemetry as relevance_cutoff_holdout_telemetry,
)
from trellis.retrieve.rerankers.base import Reranker
from trellis.retrieve.sensitivity import (
    SENSITIVITY_REJECTION_REASON,
    SENSITIVITY_UNREADABLE_REJECTION_REASON,
    CandidateIndex,
    conceal_unreadable_successors,
    concealed_ids_metadata,
    is_public_only,
    partition_by_clearance,
    public_withholding,
    reader_for,
)
from trellis.retrieve.servable import strip_non_servable
from trellis.retrieve.strategies import (
    DEFAULT_SEED_NAMESPACES,
    GRAPH_CALLER_SEED_IDS_KEY,
    GRAPH_SEED_IDS_KEY,
    GRAPH_SEED_NAMESPACE_KEY,
    GRAPH_SLICE_PRIORITISED_KEY,
    GRAPH_STRATEGY_NAME,
    MALFORMED_METADATA_REJECTION_REASON,
    RECENCY_CLOCK_METADATA_KEY,
    EmbedderResolveFailure,
    GraphSearch,
    KeywordSearch,
    SearchStrategy,
    SemanticSearch,
    public_store_filters,
    resolve_graph_axis_state,
)
from trellis.retrieve.tier_mapping import TierMapper
from trellis.retrieve.token_counting import DEFAULT_TOKEN_COUNTER, TokenCounter
from trellis.retrieve.withholding import SECTION_FILTER_REASON, summarize_withheld
from trellis.schemas.advisory import Advisory
from trellis.schemas.classification import Sensitivity, facet_values
from trellis.schemas.document_metadata import document_form_of
from trellis.schemas.pack import (
    BudgetStep,
    Pack,
    PackBudget,
    PackItem,
    PackSection,
    RejectedItem,
    RetrievalReport,
    SectionedPack,
    SectionRequest,
)
from trellis.schemas.well_known import ACTIVITY
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.document import DocumentStore
from trellis.stores.base.event_log import EventLog, EventType
from trellis.stores.base.graph import GraphStore

logger = structlog.get_logger()

#: Bound for :meth:`PackBuilder._blind_advisories_for_empty_pack`, which
#: must hand back the exact pack type it was given.
_PackT = TypeVar("_PackT", Pack, SectionedPack)

#: Default window for session-aware dedup. When a ``session_id`` is
#: supplied, items served in prior packs within this window are excluded.
#: This is the *time* bound on the served-set scan: a pack assembled more
#: than this many minutes ago is not consulted, so its items become
#: eligible for re-serving. Bounded, documented staleness — not a leak.
DEFAULT_SESSION_DEDUP_WINDOW_MINUTES = 60

#: Maximum number of ``PACK_ASSEMBLED`` events scanned when deriving the
#: session served-set. This is the *count* bound, complementing the time
#: window above. The ``session_id`` predicate is pushed SQL-side (see
#: :meth:`PackBuilder._recently_served`) so the cap counts only *this*
#: session's own packs — a busy neighbouring session cannot crowd the
#: window — and the scan runs newest-first (``order="desc"``) so hitting
#: the cap drops the *oldest* packs, never the recent end. A session that
#: assembles more than this many packs inside the time window will re-serve
#: items last seen beyond the cap: bounded, documented staleness.
DEFAULT_SESSION_DEDUP_EVENT_LIMIT = 200

#: Allowed values for the optional ``retrieval_phase`` passed to :meth:`build`
#: / :meth:`build_sectioned` — when in the task this pack was fetched,
#: relative to the work it is meant to inform. ``None`` (the default) means
#: the caller did not say. ``"post_hoc"`` is a retrieval made after the work
#: is already done (e.g. a stop hook asking an agent to retrieve before
#: ending), which mixes "pack that could have helped" with "hindsight
#: relevance check" unless it is told apart from the other two.
RETRIEVAL_PHASES: frozenset[str] = frozenset({"pre_work", "mid_task", "post_hoc"})


def _validate_retrieval_phase(retrieval_phase: str | None) -> None:
    """Raise ``ValueError`` for a stated-but-unrecognised ``retrieval_phase``.

    ``None`` (not stated) always passes. Checked case-sensitively against
    :data:`RETRIEVAL_PHASES` exactly — no case folding, so a near-miss
    (``"Post_Hoc"``) is refused rather than silently landing in the wrong
    bucket, the same posture :data:`trellis.schemas.graph.ALLOWED_EXTRACTOR_TIERS`
    takes.
    """
    if retrieval_phase is not None and retrieval_phase not in RETRIEVAL_PHASES:
        msg = (
            f"retrieval_phase must be one of {sorted(RETRIEVAL_PHASES)} or "
            f"None; got {retrieval_phase!r}"
        )
        raise ValueError(msg)


#: Signature for an optional assembly-time pack evaluator. Consumers own the
#: scenario-resolution logic (e.g., lookup by ``agent_id`` + ``intent``) and
#: return a :class:`QualityReport` when the pack should be scored, or ``None``
#: to skip. See :mod:`trellis.retrieve.evaluate` for scorer building blocks
#: and ``docs/agent-guide/pack-quality-evaluation.md`` for usage.
PackEvaluator = Callable[[Pack], "QualityReport | None"]

#: Kill switch for withholding advisories minted before the #394 generator
#: repair (decision-ledger D-4, option B). Unset means **on**.
#:
#: A **read-side** knob, deliberately outside :mod:`trellis.core.write_config`
#: for the same reason :data:`trellis.retrieve.builder_factory.GRAPH_SEEDING_ENV`
#: lives there instead of here: that module is the one home for *ingest-time*
#: behaviour, and this is what gets *served*, not what gets written.
#:
#: Pre-#394, the generator minted a fresh ULID ``advisory_id`` every nightly
#: pass and never wrote ``AdvisoryEvidence.evidence_confidence`` (the field
#: did not exist). #394 keyed ids on the finding instead
#: (``adv-<category>-<hash>``), so a legacy ULID row can never collide with
#: a regenerated one and is never replaced — it is stuck, forever, exactly
#: as the old generator left it. decision-ledger D-4 calls these "known-
#: degenerate output" the fitness loop must not be the first to see. Default
#: **on** because that is the owner's chosen posture; the one-knob reversal
#: is what makes it safe to ship without a live-store purge in the same
#: change (clearing the rows is a separate, operator-only step).
FILTER_LEGACY_ADVISORIES_ENV = "TRELLIS_FILTER_LEGACY_ADVISORIES"

#: Settings-store key for the same knob (#settings-store PR 2/2) — see
#: ``SettingSpec(name="filter_legacy_advisories")`` in
#: :mod:`trellis.core.settings_registry`. Deliberately the same spelling as
#: the setting name so a reader never has to map between the two.
FILTER_LEGACY_ADVISORIES_SETTING = "filter_legacy_advisories"

#: Accepted spellings, matching :mod:`trellis.retrieve.builder_factory`. A
#: value in neither set is a typo, and a typo'd kill switch that silently
#: keeps the default is how an operator ends up believing they disabled
#: something they did not — so it warns rather than going quiet.
_LEGACY_ADVISORY_TRUTHY = frozenset({"1", "true", "yes", "on"})
_LEGACY_ADVISORY_FALSEY = frozenset({"0", "false", "no", "off"})


def _filter_legacy_advisories_enabled(settings: dict[str, Any] | None = None) -> bool:
    """Read :data:`FILTER_LEGACY_ADVISORIES_ENV`, env > settings > default.

    ``settings`` is the already-loaded ``name -> value`` mapping (e.g. from
    :func:`trellis.stores.settings_store.load_settings_values`); a caller
    with no settings access (or a direct :class:`PackBuilder` construction
    that passes nothing) gets the env-only behaviour this had before
    settings existed. Unset/unrecognised in the environment falls through
    to :data:`FILTER_LEGACY_ADVISORIES_SETTING`; unset or non-bool there
    means on — the same default either knob shipped with.

    Read per build rather than at import, so a long-lived process picks up
    an operator's change between runs — the same posture
    :func:`trellis.retrieve.builder_factory._graph_seeding_enabled` takes.
    """
    raw = os.environ.get(FILTER_LEGACY_ADVISORIES_ENV, "").strip().lower()
    if raw:
        if raw in _LEGACY_ADVISORY_FALSEY:
            return False
        if raw not in _LEGACY_ADVISORY_TRUTHY:
            logger.warning(
                "filter_legacy_advisories_env_unrecognised",
                var=FILTER_LEGACY_ADVISORIES_ENV,
                value=raw,
                effective=True,
            )
        return True
    value = (settings or {}).get(FILTER_LEGACY_ADVISORIES_SETTING)
    return value if isinstance(value, bool) else True


class PackAssemblyError(RuntimeError):
    """Raised when pack assembly cannot make progress.

    Two surfaces raise this:

    * **Required-strategy failure** — the single configured strategy
      raises. Returning an empty pack here would mask the bug; the
      caller asked for retrieval and the system could not perform any.
    * **All-strategies failure** — every strategy in a multi-strategy
      pipeline raised. The build has nothing to assemble.

    The collected :class:`StrategyFailure` entries are attached via
    :attr:`strategy_failures` so the caller can inspect which strategies
    failed and why, even though the original exceptions are chained
    via ``__cause__`` (only the last one — the others are listed in
    the failure records).
    """

    def __init__(self, message: str, strategy_failures: list[StrategyFailure]) -> None:
        super().__init__(message)
        self.strategy_failures = list(strategy_failures)


def _audit_message(exc: Exception) -> str:
    """Sanitized one-line summary of ``exc``, for the stored audit event.

    Wrapped whole, not guarded by a list of exception types the way the
    collect loop's own ``except Exception`` is — :func:`resolve_stamp_staleness`
    (``trellis.core.version``) is the model AGENTS.md names for this shape.
    ``summarize_exception`` is not total: it reads ``exc.message`` on a
    :class:`~trellis.errors.TrellisError`, which a subclass whose
    ``__init__`` skips ``super().__init__()`` does not have, and it reads
    driver-code attributes (``sqlstate``, ``code``, ``errno``) via
    ``getattr`` with a default that only absorbs ``AttributeError`` — a
    ``.code`` *property* that itself raises escapes that default. Both
    call sites below run this inside the collect loop's own
    GRACEFUL-DEGRADATION ``except Exception``, which exists precisely to
    absorb arbitrary failures from the open ``SearchStrategy`` protocol;
    an exotic exception shape must not turn that degrade into a crash.
    Falling back to :data:`~trellis.core.error_sanitize.SUPPRESSED_MARKER`
    means telemetry can never be the reason a strategy failure becomes
    unrecoverable.
    """
    try:
        return str(summarize_exception(exc)["message"])
    except Exception:  # advisory; must never block a degrade
        return SUPPRESSED_MARKER


@dataclass(frozen=True)
class StrategyFailure:
    """One entry per failed :class:`SearchStrategy.search` call.

    Attached to :class:`PackAssemblyError` when raised, and included in
    the ``PACK_ASSEMBLED`` event payload under ``strategy_failures``
    when the build continues with survivors. These two consumers have
    different, incompatible disclosure rules for the same failure, so
    this carries two message fields rather than one:

    * ``message`` — the raw ``str(exc)``. ``PackAssemblyError`` quotes
      this verbatim into the exception text
      (:func:`_raise_if_blocking_strategy_failures`), and
      :mod:`trellis_cli.main`'s plain-text render arm prints it
      unsanitized to a human's terminal by design (#493,
      ``tests/unit/cli/test_pack_assembly_boundary.py::test_the_machine_arm_suppresses_a_leaky_axis_message``)
      — "it is going to a terminal, not into an artifact." The CLI's
      own ``--format json`` arm and the MCP boundary already sanitize
      this independently at render time
      (:func:`~trellis.core.error_sanitize.sanitized_error_payload`,
      :func:`~trellis.core.error_sanitize.render_exception_detail`), so
      leaving it raw here does not leak it to either of those surfaces.
    * ``audit_message`` — a sanitized one-line summary, computed once at
      construction via the module-level :func:`_audit_message` helper
      (``summarize_exception(exc)["message"]``, falling back to
      :data:`~trellis.core.error_sanitize.SUPPRESSED_MARKER` if
      summarizing itself raises) when a caller passes the original
      exception, or at this constructor's own ``__post_init__`` when it
      does not. This is what the two ``build``/``build_sectioned`` call
      sites write into the *stored* ``PACK_ASSEMBLED`` event
      (:meth:`to_audit_event_payload`) — a durable audit row has no
      "it's just a terminal" excuse, so it never gets the raw, unbounded
      ``str(exc)`` that could echo a DSN, credential or row value. When
      a caller omits ``audit_message`` — the embedder-resolve branch
      (:class:`~trellis.retrieve.strategies.EmbedderResolveFailure`) and
      most tests, both constructing from an already-safe string rather
      than a caught exception — ``__post_init__`` defaults it to
      ``sanitize_error_message(message)``, never the raw ``message``
      itself, so the stored form is sanitized by construction rather
      than by caller discipline alone.

    The axes block a pack response carries
    (:func:`~trellis.retrieve.builder_factory.describe_axes`,
    rendered by :func:`trellis_wire.axes.format_failed_axes_note`) never
    reads either field — it names only which axes failed, never why —
    so neither message can reach that agent-facing surface.
    """

    strategy: str
    error_class: str
    message: str
    audit_message: str | None = None

    def __post_init__(self) -> None:
        if self.audit_message is None:
            object.__setattr__(
                self, "audit_message", sanitize_error_message(self.message)
            )

    def to_event_payload(self) -> dict[str, str]:
        """Serialize for :mod:`trellis_cli.main`'s render helpers — raw ``message``."""
        return {
            "strategy": self.strategy,
            "error_class": self.error_class,
            "message": self.message,
        }

    def to_audit_event_payload(self) -> dict[str, str]:
        """Serialize for the stored ``PACK_ASSEMBLED`` event — sanitized."""
        return {
            "strategy": self.strategy,
            "error_class": self.error_class,
            "message": self.audit_message or "",
        }


#: Leading YAML frontmatter block: a ``---`` fence line at the very start,
#: arbitrary YAML, then a closing ``---`` or ``...`` fence. Mirrors the ingest
#: markdown handler's ``_FRONTMATTER`` pattern — the same shape that produced
#: these corpus copies — kept independent to avoid a cross-package import into
#: the corpus layer. Consumes the trailing newline so the stripped body starts
#: cleanly.
_DEDUP_FRONTMATTER_RE = re.compile(
    r"\A---[ \t]*\r?\n.*?\r?\n(?:---|\.\.\.)[ \t]*(?:\r?\n|\Z)",
    re.DOTALL,
)


def _strip_dedup_frontmatter(text: str) -> str:
    """Drop a leading YAML frontmatter block before MinHash comparison.

    F14: the same fact stored via ``save_memory`` (raw body) and via corpus
    ingestion (the identical body wrapped in a ``---`` YAML frontmatter block
    plus a heading) must collapse to one pack item. But the corpus copy's
    ~130-char frontmatter/heading prefix dilutes the shingle-set overlap —
    on the F14-shaped test fixture the 3-shingle Jaccard estimate drops to
    ~0.75, under the 0.85 threshold, and the near-duplicate survives. (For
    documents longer than the strategies' 500-char excerpt window the prefix
    compounds the problem by also displacing shared body out of the compared
    excerpt.)

    Stripping the frontmatter before shingling restores the estimate to
    ~0.95+ so the default threshold catches the pair, without loosening the
    global match sensitivity (which would risk over-suppressing genuinely-
    distinct items). This only normalizes the text used for the *similarity
    comparison*; the excerpt served in the pack is untouched.

    Text without a leading frontmatter fence — including a mid-document
    ``---`` horizontal rule — is returned unchanged (the ``\\A`` anchor and
    required closing fence guard against false strips).

    Known limitation (accepted): a document whose *first* line is a bare
    ``---`` markdown horizontal rule and which contains a later ``---`` (or
    ``...``) line is indistinguishable from frontmatter by shape, so its
    leading section is stripped as if it were frontmatter. This affects only
    the comparison text, and errs in the safe direction — at worst two such
    docs sharing a post-rule body compare as more similar, and the
    relevance-order winner rule keeps the best copy.
    """
    return _DEDUP_FRONTMATTER_RE.sub("", text, count=1)


def _note_graph_seeds(items: Iterable[PackItem], into: dict[str, None]) -> None:
    """Add the seeds a graph-axis result set was expanded from to ``into``.

    ``into`` is an insertion-ordered set (a ``dict`` of ``None``), so the
    payload lists seeds in the order the axis resolved them. The caller
    passes only items the *graph strategy* returned: the key is stamped by
    :class:`~trellis.retrieve.strategies.GraphSearch`, and a keyword or
    semantic item whose stored metadata happens to carry the same name must
    not be read as a seed. Anything but a list of non-empty strings is
    ignored rather than trusted.
    """
    for item in items:
        seeds = (item.metadata or {}).get(GRAPH_SEED_IDS_KEY)
        if not isinstance(seeds, list):
            continue
        for seed in seeds:
            if isinstance(seed, str) and seed:
                into[seed] = None


def _strip_graph_seeds(items: Iterable[PackItem]) -> list[PackItem]:
    """Return graph-axis ``items`` without their per-item seed stamp.

    :class:`~trellis.retrieve.strategies.GraphSearch` stamps the whole seed
    list on every item it returns so :func:`_note_graph_seeds` can read it
    back. Once read, the list belongs to the pack
    (``PACK_ASSEMBLED.seed_entity_ids``), not to each item: left on, every
    REST/SDK response repeated it once per graph item.

    Items are **copied**, never edited in place: a strategy is free to hand
    back objects it still holds (a stub, a cache), and the stamp must stay
    on those. An item without the key is passed through unchanged. Call this
    only on items the graph strategy returned, as :func:`_note_graph_seeds`
    does: the same key on a document is that document's own property.
    """
    out: list[PackItem] = []
    for item in items:
        metadata = item.metadata
        if metadata and GRAPH_SEED_IDS_KEY in metadata:
            out.append(
                item.model_copy(
                    update={
                        "metadata": {
                            k: v for k, v in metadata.items() if k != GRAPH_SEED_IDS_KEY
                        }
                    }
                )
            )
        else:
            out.append(item)
    return out


class _StrategyOutput(NamedTuple):
    """What :func:`_search_strategy` hands the collect loops."""

    items: list[PackItem]
    #: The graph axis's withheld state; ``None`` for every other strategy.
    axis_state: str | None
    #: Placeholders for rows the strategy skipped as malformed.
    skipped: list[PackItem]


def _search_strategy(
    strategy: SearchStrategy,
    intent: str,
    *,
    limit: int,
    filters: dict[str, Any] | None,
) -> _StrategyOutput:
    """One strategy's candidates, its withheld state and its skipped rows.

    The graph axis alone can answer "nothing, and here is why" (see
    :class:`~trellis.retrieve.strategies.GraphAnswer`), and the keyword and
    semantic axes report rows they skipped as malformed
    (:class:`~trellis.retrieve.strategies.StrategyResult`, and the graph axis's
    ``GraphAnswer.skipped``); every other strategy, and any test double, goes
    through :meth:`SearchStrategy.search` and has neither to report. Both loops
    call this, so the two cannot disagree about which strategies are asked for
    them.
    """
    if isinstance(strategy, GraphSearch):
        answer = strategy.search_answer(intent, limit=limit, filters=filters)
        return _StrategyOutput(answer.items, answer.axis_state, answer.skipped)
    if isinstance(strategy, (KeywordSearch, SemanticSearch)):
        result = strategy.search_result(intent, limit=limit, filters=filters)
        return _StrategyOutput(result.items, None, result.skipped)
    return _StrategyOutput(
        strategy.search(intent, limit=limit, filters=filters), None, []
    )


def _lift_graph_seeds(items: list[PackItem], into: dict[str, None]) -> list[PackItem]:
    """Record ``items``' seeds into ``into``, then return them unstamped.

    The order is the contract: the seeds are read *before* the key is
    removed, and both happen before dedup and the budget cut so that a pack
    whose graph items are all cut there still records the seeds it expanded
    from.
    """
    _note_graph_seeds(items, into)
    return _strip_graph_seeds(items)


def _item_attribution(item: PackItem) -> dict[str, Any]:
    """Per-item attribution stamped onto ``PACK_ASSEMBLED.injected_items``.

    ``trellis.learning.pack_observations._join_one`` reads ``title`` /
    ``category`` / ``domain_system`` off the *pack* payload (not the
    feedback payload) to describe promotion candidates. Without them every
    candidate carried ``title=None, category=None``, so a human reviewing
    ``intent_learning_candidates.json`` saw only opaque item_ids.

    All three are derived from metadata the strategies already attach —
    nothing new is computed here:

    * ``title`` — ``title``, then ``capture_title`` (the key the Claude
      Code session-capture ingest writes,
      :mod:`trellis_workers.session_capture.capture`), then ``name`` for
      graph nodes — whose name the graph strategy folds into the excerpt
      rather than the metadata, so most entities legitimately have none.
    * ``category`` — the ``content_type`` facet of
      :class:`~trellis.schemas.classification.ContentTags`, and *only*
      that. The closed vocabulary (pattern / decision / error-resolution /
      …) already answers "what shape of information is this", which is
      exactly what a candidate's category means. A flat
      ``metadata["content_type"]`` is deliberately **not** read as a
      fallback: ingest handlers stamp their own vocabulary on that key
      (``"conversation"`` in :mod:`trellis.ingest_corpus.conversations`,
      ``"entity_summary"`` in :mod:`trellis.retrieve.semantic_seeds`), and
      mixing those in would make the column ambiguous across item kinds.
      An item the tagging pipeline never touched carries no category — a
      known-unknown beats a value drawn from a second taxonomy.
    * ``domain_system`` — the ``source_system`` the
      :class:`~trellis.classify.classifiers.source_system.SourceSystemClassifier`
      records (dbt, snowflake, …). Despite the name it is *provenance*, not
      the ``domain`` facet, which is why the facet is carried separately.
    * ``domain`` — the ``domain`` facet itself, as a list. Without it the
      outcome join was tag-blind: every graded row could say which item was
      served and none could say what it was tagged, so no analysis could ask
      whether a tag predicts a good pack. That is the question the whole
      tagging ladder is eventually judged on.
    * ``signal_quality`` — the facet the noise filter acts on, so an
      effectiveness analysis can separate "served and unhelpful" from
      "served despite being marked low".
    * ``graph_selection`` — how the graph axis chose the candidate:
      ``"seeded"`` (the intent reached the store, via
      :class:`~trellis.retrieve.strategies.GraphSeedExtractor` or an
      explicit ``seed_ids``), ``"caller_seeded"`` (the caller named an
      entity, through a section's ``entity_ids``, and the store held it) or
      ``"recency_window"`` (neither happened — the axis returned the
      newest rows and never consulted the query, #371; opt-in since #961,
      otherwise the axis serves nothing and carries no stamp).
      Only graph items carry it. Without it, whether a served entity was
      query-relevant at all is not a property of the record — it has to be
      inferred from which wiring was deployed that week, which §1.2 of
      `docs/design/swarm-handoff.md` shows is exactly the inference that
      goes wrong. It reveals nothing about content: three enum values
      describing the *mechanism*, next to a ``title`` that already names
      the thing.
    * ``graph_seed_namespace`` — which seed path reached a seeded graph
      item (:data:`~trellis.retrieve.strategies.GRAPH_SEED_NAMESPACE_KEY`):
      a seed namespace such as ``"tool"``, or ``"alias"``, ``"caller"``,
      ``"seed_ids"``, ``"bare_id"``, ``"unattributed"``. Here for the
      ``graph_selection`` reason one level down: whether a seeded item was
      cited helpful depends on which seed reached it, and without the field
      that split is a hand analysis. A path name only, never the seed id or
      the intent word. Absent on a recency-window item and on a row written
      before the field existed.
    * ``recency_clock`` — which clock recency decay actually read for this
      item: ``"source"`` (the metadata bag's stamp, the content's own clock),
      ``"row"`` (the store row's write-clock column) or ``"none"`` (no usable
      candidate, so the item was scored **undecayed** — the maximum
      multiplier, not a neutral one). Only the two document-backed axes carry
      it, because only they resolve through
      :func:`~trellis.retrieve.strategies.resolve_recency_stamp`; **absence
      means the item came from some other axis**, the same
      omission-as-a-value convention the fields above use.

      Here for the ``graph_selection`` reason (#371, #465). The three outcomes
      are up to 3.3x apart in the resulting multiplier — a median 2.20x
      between ``"source"`` and ``"row"`` on the 148 rows #417 measured, and
      ``"none"`` fails *open* at ``1 / floor`` — so an item's rank can be
      dominated by which branch fired, and without this field which one fired
      is recoverable only by re-reading the code that ran. ``"none"`` is the
      load-bearing value: it is how the semantic-axis residual #462 left open
      (a document whose own ``created_at`` is malformed or in the future has
      nothing to fall through to) becomes a query over served records instead
      of a code-reading finding. It reveals nothing about content — three enum
      values naming a mechanism.

    * ``document_form`` — :func:`~trellis.schemas.document_metadata.document_form_of`
      on the item's metadata: the ingest-stamped provenance/format (e.g.
      ``"conversation"``), not the ``category`` facet above. Added so
      :func:`~trellis.retrieve.pack_replay.replay_class_prior` can tell,
      after the fact, which served items a class-scoped serving rule
      would have matched — the event otherwise has no form-shaped field
      for a counterfactual to key on. Absence means the document carries
      no form, the same omission-as-a-value convention as the rest of
      this function.

    * ``node_type`` / ``node_role`` — the graph row's own type and role, as
      stamped by :class:`~trellis.retrieve.strategies.GraphSearch` and
      :class:`~trellis.retrieve.observation_strategy.ObservationSearch`
      (#375 gate 4). Only items sourced from a graph node carry either;
      **absence means "this item is not a graph node", and is recorded by
      omitting the key** — the same convention the five fields above use.
      Neither is ever defaulted: a ``node_role`` filled in as ``"semantic"``
      for a document would make the per-role split a statement about the
      filler rather than about the corpus, which is the failure mode #363 /
      #385 / #388 each shipped a version of.

      They are here because the per-type split is the axis's whole
      effectiveness story — `docs/design/plan-375-graph-candidates.md` §2.1
      shows the graph axis's citations concentrated in one ``node_type``
      and zero in eight others — and deriving it required joining every
      served id back to ``nodes WHERE valid_to IS NULL``. That join happens
      to have held (all 78 served ids resolved), but it reads a *mutable*
      table to describe a *past* serving: a node deleted, re-typed or
      re-minted since is either absent or answers for a different row.
      A standing measurement must not depend on it.

      Read them **beside** ``strategy_source``, not instead of it. A vector
      row whose metadata was written from a graph node — the Neo4j shape-#2
      layout, where the vector ``item_id`` *is* the ``node_id`` — carries
      them onto a ``semantic`` item legitimately. On the reference
      deployment no vector row carries either key today, so in practice
      they mark the ``graph`` and ``observation`` axes.

    * ``graph_slice_prioritised`` — ``True`` on a graph item whose seeded
      neighbourhood overflowed ``limit`` and whose kept slice the
      seeds-then-precedents rule changed
      (:data:`~trellis.retrieve.strategies.GRAPH_SLICE_PRIORITISED_KEY`).
      The one non-string key copied here, and only as the literal ``True``:
      an allowlist of one, so a stray ``False``, string or object in a
      metadata bag never reaches the event. Absence means the rule did not
      touch the item, as it does on the metadata (never ``False``). Without
      it a prioritised slice and a plain one were indistinguishable in
      ``PACK_ASSEMBLED`` (#958), whatever ``graph_selection`` said about who
      chose the seeds.

    **On disclosure.** ``domain`` is open-vocabulary and reveals subject
    matter, which is why :mod:`trellis.classify.shadow` deliberately keeps it
    *off* ``MEMORY_OP_JUDGED``. The rule differs here because the payloads
    differ: that event carries only a digest and a verdict, so a domain tag
    would be the sole content-revealing field in it, whereas
    ``injected_items`` has carried ``title`` since #285 — which reveals
    strictly more about a document than its domain does. Adding the facet
    changes what this event reveals by a smaller margin than the field
    already next to it.

    Empty values are omitted rather than emitted as ``None`` so thin items
    keep the pre-existing payload shape.
    """
    meta = item.metadata or {}
    raw_tags = meta.get("content_tags")
    tags: dict[str, Any] = raw_tags if isinstance(raw_tags, dict) else {}
    fields = {
        "title": meta.get("title") or meta.get("capture_title") or meta.get("name"),
        "category": tags.get("content_type"),
        "domain_system": meta.get("source_system"),
        "signal_quality": tags.get("signal_quality"),
        "graph_selection": meta.get("graph_selection"),
        GRAPH_SEED_NAMESPACE_KEY: meta.get(GRAPH_SEED_NAMESPACE_KEY),
        "document_form": document_form_of(meta),
        RECENCY_CLOCK_METADATA_KEY: meta.get(RECENCY_CLOCK_METADATA_KEY),
        "node_type": meta.get("node_type"),
        "node_role": meta.get("node_role"),
    }
    attribution: dict[str, Any] = {
        key: value.strip()
        for key, value in fields.items()
        if isinstance(value, str) and value.strip()
    }

    domain = [d.strip() for d in facet_values(tags.get("domain")) if d.strip()]
    if domain:
        attribution["domain"] = domain
    if meta.get(GRAPH_SLICE_PRIORITISED_KEY) is True:
        attribution[GRAPH_SLICE_PRIORITISED_KEY] = True
    return attribution


@dataclass(frozen=True)
class SemanticDedupConfig:
    """Configuration for MinHash/LSH-based fuzzy dedup in :class:`PackBuilder`.

    Catches near-duplicate pack items that survived exact ``item_id`` dedup
    (e.g., the same excerpt indexed twice under mirrored entity ids, or
    almost-identical content from different source systems). Closes Gap 3.2.

    The infrastructure — :class:`~trellis.classify.dedup.minhash.MinHashIndex`
    — already exists and is wired into ``save_memory``; enabling it in
    PackBuilder is a wire-up, not new logic.

    Threshold selection guidance:

    * ``0.90+`` — very strict (typo / casing / punctuation only). Use for
      short excerpts where the risk of false positives is high.
    * ``0.80-0.90`` — standard. Good default for pack excerpts.
    * ``0.70-0.80`` — loose. Catches reworded content; higher false-positive
      risk on short text.

    ``min_shingles`` is an entropy filter — items with fewer shingles than
    this are never compared (protects against false matches on trivial
    text like "see above" or "TBD").
    """

    threshold: float = 0.85
    num_perm: int = 128
    num_bands: int = 16
    shingle_size: int = 3
    min_shingles: int = 5


@dataclass(frozen=True)
class _ServedSet:
    """The session dedup served-set, split into id- and content-knowledge.

    Session dedup is item-id based, but an item whose *content* changed
    since it was served (a superseded / updated doc reusing the same id)
    should be eligible for re-serving. So the served-set carries two
    things derived from prior ``PACK_ASSEMBLED`` events:

    * ``ids`` — every ``item_id`` served in the window, whether the event
      was rich (carried per-item hashes) or thin (historical, hash-less).
      This preserves the id-only suppression contract for old events.
    * ``hashes`` — ``item_id -> {content_hash, ...}`` for the ids whose
      served content we actually know (from the ``injected_item_hashes``
      payload field). An id can accumulate several hashes across the
      window if its content changed between serves.
    * ``body_hashes`` — the subset of ``hashes`` recorded by a pack that
      served the item with its body, i.e. not listed in that pack's
      ``disclosure.pointer_item_ids`` (#1426). A hash in ``hashes`` but not
      here was only ever served as a disclosure pointer.

    Suppression (:meth:`PackBuilder._is_suppressed`): an id not in ``ids``
    was never served → keep. An id in ``ids`` with *no* known hash (only
    thin events) → suppress by id, exactly as before content hashing
    existed. An id in ``ids`` *with* known hashes → suppress only when the
    candidate's current content hash matches one already served *with a
    body*; a match seen only as a pointer is kept for now and withheld after
    disclosure unless it gets a body this time
    (:meth:`PackBuilder._is_pointer_repeat`); a hash miss means the content
    changed → re-serve.

    A row written before #1426 hashed a pointer's text, not its content, so
    it never matches a candidate: the item is re-served once, exactly as
    before, and the row that serving writes covers it from then on.
    """

    ids: frozenset[str]
    hashes: dict[str, set[str]]
    body_hashes: dict[str, set[str]] = field(default_factory=dict)


def _served_pointer_ids(payload: Mapping[str, Any]) -> frozenset[str]:
    """Ids a ``PACK_ASSEMBLED`` payload served as disclosure pointers.

    Read from ``disclosure.pointer_item_ids``, the record graduated
    disclosure already writes. A payload without that block (a sectioned
    pack, an index pack's ``off`` mode, or a row from before disclosure)
    served every item with its body, so the answer is empty.
    """
    block = payload.get("disclosure")
    if not isinstance(block, Mapping):
        return frozenset()
    ids = block.get("pointer_item_ids")
    if not isinstance(ids, list):
        return frozenset()
    return frozenset(iid for iid in ids if isinstance(iid, str))


def _raise_if_blocking_strategy_failures(
    strategy_failures: list[StrategyFailure],
    total_strategies: int,
    *,
    pack_kind: str,
) -> None:
    """Raise :class:`PackAssemblyError` for required-fail and all-fail (C2 Phase 4).

    ``pack_kind`` is interpolated into the all-failed message so
    sectioned vs. flat builds report which path tripped.
    """
    if not strategy_failures:
        return
    if total_strategies == 1:
        first = strategy_failures[0]
        msg = (
            f"Required strategy {first.strategy!r} failed: "
            f"{first.error_class}: {first.message}"
        )
        raise PackAssemblyError(msg, strategy_failures)
    if len(strategy_failures) == total_strategies:
        msg = (
            f"All {total_strategies} configured strategies failed; "
            f"no candidates available for {pack_kind} assembly"
        )
        raise PackAssemblyError(msg, strategy_failures)


class PackBuilder:
    """Assembles retrieval packs by running search strategies and applying budgets.

    Usage::

        builder = PackBuilder(strategies=[keyword, semantic, graph])
        pack = builder.build(intent="deploy checklist", domain="platform")
    """

    def __init__(
        self,
        strategies: list[SearchStrategy] | None = None,
        event_log: EventLog | None = None,
        advisory_store: AdvisoryStore | None = None,
        reranker: Reranker | None = None,
        semantic_dedup: SemanticDedupConfig | None = None,
        evaluator: PackEvaluator | None = None,
        token_counter: TokenCounter | None = None,
        token_budget_safety_margin: float = 0.0,
        token_budget_validator: TokenCounter | None = None,
        content_floor: ContentFloorConfig | None = None,
        disclosure: DisclosureConfig | None = None,
        project: str | None = None,
        holdout_rate: float = 0.0,
        embedder_configured: bool = False,
        embedder_resolve_failure: EmbedderResolveFailure | None = None,
        filter_legacy_advisories: bool | None = None,
        class_prior_config: ClassPriorConfig | None = None,
        document_store: DocumentStore | None = None,
        excerpt_max_chars: int = EXCERPT_MAX_CHARS,
        graph_store: GraphStore | None = None,
        *,
        authority_rank_config: AuthorityRankConfig | None = None,
        relevance_cutoff_config: RelevanceCutoffConfig | None = None,
        feedback_prior_config: FeedbackPriorConfig | None = None,
        feedback_evidence: FeedbackEvidenceProvider | None = None,
        nearby_mode: NearbyMode | None = None,
        domain_resolver: Callable[[str], dict[str, Any] | None] | None = None,
        graph_seed_namespaces_state: str | None = None,
    ) -> None:
        if not 0.0 <= holdout_rate <= 1.0:
            msg = f"holdout_rate must be in [0.0, 1.0]; got {holdout_rate!r}"
            raise ValueError(msg)
        self._strategies = strategies or []
        self._event_log = event_log
        self._advisory_store = advisory_store
        self._reranker = reranker
        #: Whether an embedder resolved when :func:`build_strategies` built
        #: ``strategies`` — the one-time outcome ``describe_axes`` call
        #: sites read instead of re-reading ``registry.embedding_fn``
        #: themselves (Q5-A).
        self._embedder_configured = embedder_configured
        #: Set when ``registry.embedding_fn`` raised instead of resolving.
        #: ``None`` means either an embedder resolved or none is
        #: configured at all — see :attr:`embedder_configured` to tell
        #: those two apart.
        self._embedder_resolve_failure = embedder_resolve_failure
        #: Fuzzy-dedup config. ``None`` disables (exact ``item_id`` dedup only).
        self._semantic_dedup = semantic_dedup
        #: Optional assembly-time evaluator. When set, :meth:`build` runs the
        #: callable after pack assembly and, if it returns a
        #: :class:`QualityReport`, attaches it under
        #: ``pack.metadata["quality_report"]``. Exceptions are logged and
        #: swallowed — evaluation must never fail pack assembly.
        self._evaluator = evaluator
        #: Counter used to estimate tokens for budget enforcement and
        #: per-item annotation. Defaults to the 4-chars-per-token heuristic
        #: — plug in an accurate tokenizer (tiktoken, anthropic) to close
        #: boundary drift (Gap 3.1).
        self._token_counter: TokenCounter = token_counter or DEFAULT_TOKEN_COUNTER
        if not 0.0 <= token_budget_safety_margin < 1.0:
            msg = (
                "token_budget_safety_margin must be in [0.0, 1.0); "
                f"got {token_budget_safety_margin!r}"
            )
            raise ValueError(msg)
        #: Fractional headroom subtracted from ``max_tokens`` before the
        #: greedy budget walk. Guards against under-counting estimators
        #: overflowing the real context window. ``0.0`` preserves prior
        #: behavior. Recommended: ``0.05-0.10`` when using the heuristic
        #: counter against a real LLM window.
        self._token_budget_safety_margin = token_budget_safety_margin
        #: Optional second-pass counter invoked after pack assembly for
        #: post-hoc validation. When set, the real token total plus the
        #: delta vs. the estimator is included in ``PACK_ASSEMBLED``
        #: telemetry so drift is observable even when the estimator is
        #: the heuristic.
        self._token_budget_validator = token_budget_validator
        #: Substance floor for pack items. Defaults to
        #: :data:`~trellis.retrieve.excerpts.DEFAULT_CONTENT_FLOOR` —
        #: demote name-only stubs, never drop them. Pass an explicit
        #: config for ``mode="exclude"`` or ``mode="off"``.
        self._content_floor = content_floor or DEFAULT_CONTENT_FLOOR
        #: Graduated-disclosure policy for flat packs. Defaults to
        #: :data:`~trellis.retrieve.disclosure.DEFAULT_DISCLOSURE` — the
        #: first ``body_items`` items keep their excerpts, the tail is
        #: served as pointers. Pass
        #: :data:`~trellis.retrieve.disclosure.DISCLOSURE_OFF` for the
        #: every-item-gets-a-body behaviour that preceded it.
        self._disclosure = disclosure or DEFAULT_DISCLOSURE
        #: Project stamped on every ``PACK_ASSEMBLED`` payload: per process,
        #: not per request, and ``None`` (never absent) when unknown.
        self._project = project
        #: Records how a request's ``domain`` resolves on ``PACK_ASSEMBLED``
        #: (``domain_resolution``), recording only: nothing reads the record
        #: and ``domain`` is used exactly as sent. ``None`` records ``None``;
        #: :func:`~trellis.retrieve.builder_factory.build_pack_builder` wires
        #: the shared resolver.
        self._domain_resolver = domain_resolver
        # ``builder_factory.GRAPH_SEED_NAMESPACES_INVALID`` when the configured
        # seed namespace list was unusable and the default was used.
        self._graph_seed_namespaces_state = graph_seed_namespaces_state
        #: Share of packs withheld for the pack-effect measurement
        #: (:mod:`trellis.core.pack_holdout`). ``0.0`` withholds nothing;
        #: the factory reads it from ``TRELLIS_PACK_HOLDOUT_RATE`` per build.
        self._holdout_rate = holdout_rate
        #: Resolved env > settings > default outcome for
        #: :data:`FILTER_LEGACY_ADVISORIES_ENV`, or ``None`` to defer to a
        #: live, env-only read in :meth:`_select_advisories` — the shape a
        #: direct ``PackBuilder(...)`` construction (no factory in front of
        #: it) relies on. :func:`trellis.retrieve.builder_factory.build_pack_builder`
        #: resolves this once, with settings, and passes the bool in.
        self._filter_legacy_advisories = filter_legacy_advisories
        #: Resolved class-level serving prior for one document form (see
        #: :mod:`trellis.retrieve.class_prior`), or ``None`` to defer to a
        #: live, env-and-settings-free read in :meth:`_effective_class_prior_config`
        #: — same ``None``-means-"resolve later" shape as
        #: ``filter_legacy_advisories`` above, for a direct
        #: ``PackBuilder(...)`` construction with no factory in front of it.
        #: :func:`trellis.retrieve.builder_factory.build_pack_builder` resolves
        #: this once, with settings, and passes the :class:`ClassPriorConfig` in.
        self._class_prior_config = class_prior_config
        #: Post-rerank authority boost (:mod:`trellis.retrieve.authority_rank`),
        #: or ``None`` to defer to an env-only read in
        #: :meth:`_effective_authority_rank_config`, the same shape as
        #: ``class_prior_config`` above. Off by default.
        self._authority_rank_config = authority_rank_config
        #: Collect-seam relevance cutoff (:mod:`trellis.retrieve.relevance_cutoff`),
        #: or ``None`` for a live env-only read. Off by default.
        self._relevance_cutoff_config = relevance_cutoff_config
        #: "Nearby" section over the cutoff's cut items
        #: (:mod:`trellis.retrieve.nearby`), or ``None`` for a live env-only
        #: read. Off by default.
        self._nearby_mode = nearby_mode
        #: Post-rerank feedback prior (:mod:`trellis.retrieve.feedback_prior`)
        #: and its evidence source; ``None`` config defers to an env-only
        #: read, a ``None`` provider reports ``evidence_unavailable`` when
        #: the mode is not off. Off by default.
        self._feedback_prior_config = feedback_prior_config
        self._feedback_evidence = feedback_evidence
        #: Resolves a chunk's parent document at the collect seam so an
        #: archived or noise verdict recorded against the parent reaches
        #: its chunks (see :mod:`trellis.retrieve.parent_verdicts`).
        #: ``None`` for a direct ``PackBuilder(...)`` construction with no
        #: store wired in — every parent lookup then misses, which is the
        #: same "no verdict, serve the chunk" outcome a store that simply
        #: lacks the row produces.
        self._document_store = document_store
        #: Where a promoted precedent's ``source_item_id`` is read from (its
        #: graph node), for :meth:`_apply_precedent_source_gate`. ``None`` leaves
        #: that gate judging a precedent by its own row only.
        self._graph_store = graph_store
        #: The cut :func:`~trellis.retrieve.excerpts.truncate_excerpt` makes
        #: of a stored document's text, the same one the keyword axis was
        #: built with (:func:`build_strategies` ``excerpt_max_chars``). Only
        #: the public-only path reads it: it re-reads each item's text from
        #: the stored row and must cut it the way the pack does.
        self._excerpt_max_chars = excerpt_max_chars

    def _effective_class_prior_config(self) -> ClassPriorConfig:
        """``self._class_prior_config``, or a fresh env-only resolve.

        Mirrors :meth:`_select_advisories`'s
        ``effective_filter = self._filter_legacy_advisories or
        _filter_legacy_advisories_enabled()`` fallback. A builder
        constructed directly (no settings available) still gets the
        shipped-off default rather than silently skipping the gate.
        """
        if self._class_prior_config is not None:
            return self._class_prior_config
        return resolve_class_prior_config()

    def _effective_relevance_cutoff_config(self) -> RelevanceCutoffConfig:
        """``self._relevance_cutoff_config``, or a fresh env-only resolve."""
        if self._relevance_cutoff_config is not None:
            return self._relevance_cutoff_config
        return resolve_relevance_cutoff_config()

    def _attach_nearby(
        self,
        pack: Pack | SectionedPack,
        *,
        unservable: Callable[[], dict[str, str]],
    ) -> dict[str, Any] | None:
        """Add the ``nearby`` block to ``pack.metadata``; return its event copy.

        Renders only when the flag is on and the cutoff (mode ``on``) left
        cut items on the pack that it could have served (``unservable``,
        :meth:`_nearby_unservable` bound to this build, names the rest; it
        is called only when the section is on and something was cut);
        otherwise the pack is untouched and this returns ``None``. The
        returned ``PACK_ASSEMBLED`` copy leaves out the rendered
        ``markdown``.
        """
        mode = (
            self._nearby_mode
            if self._nearby_mode is not None
            else resolve_nearby_mode()
        )
        cutoff_meta = pack.metadata.get("relevance_cutoff")
        rows = cutoff_meta.get("cut_items") if isinstance(cutoff_meta, dict) else None
        if mode != "on" or not rows:
            return None
        block = build_nearby(
            rows, mode=mode, pack_id=pack.pack_id, unservable=unservable()
        )
        if block is None:
            return None
        pack.metadata[NEARBY_KEY] = block
        return nearby_event_block(block)

    def _nearby_unservable(
        self,
        cut: list[PackItem],
        *,
        include_structural: bool,
        include_meta: bool,
        served: _ServedSet | None,
    ) -> dict[str, str]:
        """Cut ids a later collect-seam gate would have rejected anyway.

        The cutoff runs before the structural filter, the meta-activity
        filter and session dedup, so a cut item may be one the pack could
        never have served. Maps each such id to the reason that gate gives,
        using the gates' own predicates, so the nearby section does not list
        it. Empty when the cutoff cut nothing.
        """
        out: dict[str, str] = {}
        for item in cut:
            if not include_structural and self._is_structural(item):
                out[item.item_id] = "structural_filter"
            elif not include_meta and self._is_meta_activity(item):
                out[item.item_id] = "meta_activity_filter"
            elif served is not None and self._is_suppressed(item, served):
                out[item.item_id] = "session_dedup"
        return out

    def _apply_relevance_cutoff_pool(
        self, items: list[PackItem], evidence: MemoizedEvidence
    ) -> RelevanceCutoffResult:
        """The relevance cutoff over the merged pool, priced by excerpt tokens.

        ``evidence`` is this build's one ledger read, shared with
        :meth:`_apply_feedback_prior`; the cutoff reads it only when its
        evidence exemption is on and some item failed the floor.
        """
        return apply_relevance_cutoff(
            items,
            config=self._effective_relevance_cutoff_config(),
            price=lambda item: self._token_counter.count(item.excerpt),
            title_of=lambda item: _item_attribution(item).get("title"),
            evidence=evidence.evidence,
        )

    def _effective_authority_rank_config(self) -> AuthorityRankConfig:
        """``self._authority_rank_config``, or a fresh env-only resolve."""
        if self._authority_rank_config is not None:
            return self._authority_rank_config
        return resolve_authority_rank_config()

    def _apply_feedback_prior(
        self, items: list[PackItem], evidence: MemoizedEvidence
    ) -> tuple[list[PackItem], dict[str, Any] | None]:
        """The feedback-prior step; ``(items, None)`` itself when off. Never raises."""
        config = self._feedback_prior_config or resolve_feedback_prior_config()
        provider = evidence if self._feedback_evidence is not None else None
        return feedback_prior_step(items, config, provider)

    @property
    def holdout_rate(self) -> float:
        """The share of packs this builder withholds, in ``[0.0, 1.0]``."""
        return self._holdout_rate

    @property
    def embedder_configured(self) -> bool:
        """Whether an embedder resolved when this builder's strategies were built.

        Sourced once, at construction, from
        :attr:`~trellis.retrieve.strategies.BuildStrategiesResult.embedder_configured`
        — callers must read this instead of ``registry.embedding_fn``,
        which re-raises on every access when misconfigured (Q5-A).
        """
        return self._embedder_configured

    @property
    def embedder_resolve_failure(self) -> EmbedderResolveFailure | None:
        """Set when resolving the embedder raised instead of resolving.

        ``None`` means either an embedder resolved (:attr:`embedder_configured`
        is ``True``) or none is configured at all. See
        :func:`~trellis.retrieve.strategies.build_strategies`.
        """
        return self._embedder_resolve_failure

    def _record_embedder_resolve_failure(
        self, strategy_failures: list[StrategyFailure]
    ) -> None:
        """Append the embedder-resolve-failure entry, mutating in place.

        Call this *after* ``_raise_if_blocking_strategy_failures`` has
        already run against ``strategy_failures`` and
        ``len(self._strategies)`` (Q5-A). The semantic axis never
        reached ``self._strategies`` — ``build_strategies`` drops it
        before construction when the embedder fails to resolve — so it
        was never a candidate for the required-strategy or all-failed
        blocking check, and appending here keeps it that way: visible to
        ``PACK_ASSEMBLED.strategy_failures`` (and the
        ``FailedStrategyReport`` tally it feeds) but never able to raise
        :class:`PackAssemblyError` on its own.
        """
        if self._embedder_resolve_failure is not None:
            strategy_failures.append(
                self._embedder_resolve_failure.to_strategy_failure()
            )

    def add_strategy(self, strategy: SearchStrategy) -> None:
        """Add a search strategy."""
        self._strategies.append(strategy)

    @property
    def strategy_names(self) -> list[str]:
        """Names of the axes this builder *has*, in run order.

        ``RetrievalReport.strategies_used`` names the axes that **ran**.
        The difference between the two is the only way a caller can tell an
        axis that failed this build from an axis the deployment never had —
        :func:`~trellis.retrieve.strategies.build_strategies` drops the
        semantic axis with a log line when no embedder resolves, and
        swallows a vector-backend init failure the same way, so absence
        alone says nothing about which happened (#410).
        """
        return [strategy.name for strategy in self._strategies]

    @property
    def graph_seed_namespaces(self) -> list[str] | None:
        """The graph seed namespaces in force, when they are not the default.

        ``None`` when the builder has no graph axis, when its extractor has no
        namespace roster, or when the roster is
        :data:`~trellis.retrieve.strategies.DEFAULT_SEED_NAMESPACES` — so a
        pack built under ``TRELLIS_GRAPH_SEED_NAMESPACES`` is told apart from
        a default one by the data alone, and a default pack's shape is
        unchanged.
        """
        for strategy in self._strategies:
            if isinstance(strategy, GraphSearch):
                namespaces = strategy.seed_namespaces
                if namespaces is not None and namespaces != DEFAULT_SEED_NAMESPACES:
                    return list(namespaces)
                return None
        return None

    @property
    def graph_seed_namespaces_state(self) -> str | None:
        """The seed namespace list's marker, or ``None`` when it was usable.

        Set by ``build_pack_builder`` when the configured list was unusable
        and the extractor fell back to the default list, so every pack built
        that way says so.
        """
        return self._graph_seed_namespaces_state

    def _seed_namespaces_payload(self) -> dict[str, Any]:
        """The namespace list when non-default, and the fallback marker if set.

        ``{}`` on a default build, so a default event keeps its shape.
        """
        payload: dict[str, Any] = {}
        namespaces = self.graph_seed_namespaces
        if namespaces is not None:
            payload["graph_seed_namespaces"] = namespaces
        if self._graph_seed_namespaces_state is not None:
            payload["graph_seed_namespaces_state"] = self._graph_seed_namespaces_state
        return payload

    def build(  # noqa: PLR0912, PLR0915
        self,
        intent: str,
        *,
        clearance: Sensitivity,
        domain: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
        intent_family: str | None = None,
        budget: PackBudget | None = None,
        filters: dict[str, Any] | None = None,
        tag_filters: dict[str, Any] | None = None,
        limit_per_strategy: int = 20,
        include_structural: bool = False,
        include_meta: bool = False,
        session_dedup_window_minutes: int = DEFAULT_SESSION_DEDUP_WINDOW_MINUTES,
        refresh: bool = False,
        index_mode: bool = False,
        retrieval_phase: str | None = None,
        principal_id: str | None = None,
    ) -> Pack:
        """Assemble a pack by running all strategies and applying budget.

        Steps:
            1. Run each strategy with the intent as query.
            2. Collect all PackItems.
            3. Deduplicate by item_id (keep highest score).
            4. Drop structural items unless ``include_structural=True``.
            5. Drop Trellis-internal meta-Activities unless
               ``include_meta=True``. Since #375 a *newly written*
               meta-Activity is also ``node_role="structural"``, so the
               graph axis drops it one step earlier and ``include_meta=True``
               alone will not surface it — pass ``include_structural=True``
               as well. Rows written before #375 are still ``semantic`` and
               ``include_meta=True`` alone reaches them.
            6. Drop items already served in this session (session dedup).
            7. Apply the content floor (demote, or drop, substance-free
               excerpts — see :mod:`trellis.retrieve.excerpts`), then sort
               by relevance_score descending.
            8. Apply budget limits (max_items, then max_tokens).
            9. Build RetrievalReport.
            10. Return Pack.

        When ``session_id`` is provided, any ``item_id`` that appears in a
        ``PACK_ASSEMBLED`` event for this session within the last
        ``session_dedup_window_minutes`` is excluded (reason:
        ``session_dedup``). This prevents the agent from receiving the
        same context repeatedly across multiple tool calls in one
        conversation. The scan is bounded on two axes — the time window
        above and :data:`DEFAULT_SESSION_DEDUP_EVENT_LIMIT` events — both
        documented as bounded staleness rather than leaks.

        Session dedup is content-aware: an item is only suppressed when
        the content served earlier still matches. If the same ``item_id``
        is re-retrieved with *changed* content (a superseded / updated
        doc), its content hash no longer matches the served one and it is
        re-served. Events predating content hashing carry no per-item
        hashes and are suppressed by ``item_id`` alone, as before.

        ``refresh`` (default ``False``) bypasses session dedup for this
        call only: the served-set subtraction is skipped entirely and
        previously-served items are eligible again. This is the
        client-compaction signal — only the caller knows its context
        window was truncated and it needs the earlier items re-injected.

        ``include_meta`` (default ``False``) filters out graph nodes
        produced by :func:`trellis.meta.record_meta_analysis` — i.e.,
        ``Activity`` nodes whose ``agent_id`` starts with
        ``trellis_meta_``. Without this default, every agent-facing pack
        would surface Trellis's own analysis traces (see Item 6 Phase 2
        of ``docs/design/plan-self-improvement-program.md``). Set
        ``include_meta=True`` to surface them — useful for the
        ``meta_trace_round_trip`` eval scenario and for operators
        debugging the self-improvement loop.

        **Since #375/#436 that flag is not sufficient on its own.** The
        recorder mints its ``Activity`` ``node_role="structural"``, which
        ``GraphSearch`` drops inside the strategy, before the candidate
        slice and long before this gate. Pass ``include_structural=True``
        alongside it. Rows written before #436 are still ``semantic`` and
        respond to ``include_meta`` alone — so the hatch appears to work on
        an older corpus and stops working as it ages over.

        ``run_id`` and ``intent_family`` are request-scoped attribution
        the item layer cannot know. Both land in the ``PACK_ASSEMBLED``
        payload so :mod:`trellis.learning.pack_observations` can bucket
        the pack's outcome by intent family and credit the supporting
        run. ``intent_family`` defaults to
        :func:`~trellis.learning.scoring.normalize_intent_family` over
        ``intent`` — the same canonical normalizer the learning half
        uses, so an unmatched intent still lands in ``general_context``
        rather than a made-up bucket. ``run_id`` has no derivation:
        omitted when the caller has none, and the join keeps its
        ``"unknown-run"`` bucket.

        ``index_mode`` (default ``False``, #305) assembles the pack for an
        *index* rendering — one compact line per item instead of excerpt
        bodies. Only the token-budget walk changes: each item is charged
        its :func:`~trellis.retrieve.formatters.format_index_line` cost
        rather than its excerpt cost, so the same ``max_tokens`` admits
        many more items (``max_items`` still caps first, unchanged). The
        *response*-level overhead is the caller's to reserve — subtract
        :func:`~trellis.retrieve.formatters.index_render_overhead_tokens`
        from the response budget before passing it here, so every item
        charged as served is an item the rendering shows. The
        assembled :class:`Pack` is otherwise identical — items keep their
        excerpts, ``pack_id`` and the full ``PACK_ASSEMBLED`` telemetry
        (per-item hashes, ``injected_items``, session-dedup visibility)
        are intact, so ``record_feedback`` attribution and the learning
        join are unchanged. An index serve *counts as a serve* for session
        dedup; ``refresh=True`` remains the re-injection escape hatch.
        The payload carries ``index_mode`` so analyzers can tell the two
        serve shapes apart.

        With a ``holdout_rate`` above zero the assembled pack is drawn for
        the pack-effect holdout (:func:`~trellis.core.pack_holdout.is_held_out`
        on its ``pack_id``). A withheld pack is returned empty, in the
        normal shape and with nothing that names the holdout, and its
        would-be items are recorded under ``holdout_items`` instead of
        ``injected_items``; :meth:`build_sectioned` does the same per pack.

        ``retrieval_phase`` (default ``None``) says when in the task this
        pack was fetched, relative to the work it is meant to inform — pass
        ``"post_hoc"`` when retrieving after the work is done, e.g. to check
        conclusions. Not stored on the :class:`Pack`; recorded only in the
        ``PACK_ASSEMBLED`` payload so grading can tell a pre-work pack from
        a hindsight relevance check. ``None`` means the caller did not say.
        A stated-but-unrecognised value raises :class:`ValueError`.

        ``principal_id`` (default ``None``) is the API key id the caller
        authenticated as. Only the public-only path (``clearance`` of
        ``public``, an ``external`` key) reads it; see
        :meth:`_build_public`.
        """
        _validate_retrieval_phase(retrieval_phase)
        if is_public_only(clearance):
            return self._build_public(
                intent,
                clearance=clearance,
                domain=domain,
                agent_id=agent_id,
                session_id=session_id,
                run_id=run_id,
                intent_family=intent_family,
                budget=budget,
                filters=filters,
                tag_filters=tag_filters,
                limit_per_strategy=limit_per_strategy,
                include_structural=include_structural,
                include_meta=include_meta,
                index_mode=index_mode,
                principal_id=principal_id,
            )
        start_time = time.perf_counter()
        budget = budget or PackBudget()
        all_items: list[PackItem] = []
        strategies_used: list[str] = []
        candidates_found = 0
        rejected: list[RejectedItem] = []
        strategy_failures: list[StrategyFailure] = []
        # Rows each strategy skipped as malformed, for
        # ``PACK_ASSEMBLED.malformed_row_skips`` (what ``analyze health`` reads).
        malformed_row_skips: dict[str, int] = {}
        meta_filtered_count = 0

        scoped_filters, scoped_tag_filters = self._apply_domain_scope(
            domain, filters, tag_filters
        )
        merged_filters = self._build_filters(scoped_filters, scoped_tag_filters)
        signal_quality_spec = resolve_signal_quality_spec(scoped_tag_filters)
        # Propagate structural preference into the per-strategy filter so
        # GraphSearch can skip the client-side filter when requested.
        if include_structural:
            merged_filters = dict(merged_filters) if merged_filters else {}
            merged_filters["include_structural"] = True

        class_prior_config = self._effective_class_prior_config()
        # Seeds the graph axis expanded from this build (``[]`` when it ran
        # the recency window), for ``PACK_ASSEMBLED.seed_entity_ids``.
        graph_seed_ids: dict[str, None] = {}
        # Set when the graph axis ran and was withheld for want of a seed.
        graph_axis_withheld: str | None = None
        # One cache for the whole build: shared across every strategy's
        # pass over the collect gates below, so a parent shared by chunks
        # from two axes (or by several chunks on one axis) costs one
        # DocumentStore.get() for the whole pack, not one per strategy.
        parent_verdict_cache = ParentVerdictCache(self._document_store)
        # Every collected candidate, kept so a row an earlier gate rejects can
        # still be judged against the clearance (#1022).
        candidates = CandidateIndex(clearance)
        for strategy in self._strategies:
            try:
                found, axis_state, skipped = _search_strategy(
                    strategy,
                    intent,
                    limit=limit_per_strategy,
                    filters=(dict(merged_filters) if merged_filters else None),
                )
                graph_axis_withheld = axis_state or graph_axis_withheld
                servable = strip_non_servable(found)
                candidates.add(servable)
                self._record_skipped_rows(
                    strategy.name, skipped, candidates, rejected, malformed_row_skips
                )
                items, gate_rejected = self._apply_collect_gates(
                    servable,
                    signal_quality_spec=signal_quality_spec,
                    strategy_name=strategy.name,
                    parent_verdict_cache=parent_verdict_cache,
                )
                rejected.extend(gate_rejected)
                # Lift the seeds into the pack-level record and drop the
                # per-item stamp before anything else holds the items.
                if strategy.name == GRAPH_STRATEGY_NAME:
                    items = _lift_graph_seeds(items, graph_seed_ids)
                items = self._stamp_collecting_strategy(
                    items, strategy.name, config=class_prior_config
                )
                # Native per-strategy score, carried through fusion as
                # telemetry (trellis.retrieve.relevance_cutoff).
                items = stamp_native_scores(items, strategy.name)
                candidates_found += len(items)
                all_items.extend(items)
                strategies_used.append(strategy.name)
                logger.debug(
                    "strategy_completed", strategy=strategy.name, items=len(items)
                )
            # AGGREGATE: collected and re-raised post-loop by
            # _raise_if_blocking_strategy_failures (required-strategy +
            # all-failed cases) or surfaced in PACK_ASSEMBLED payload
            # under strategy_failures (partial-failure case).
            except Exception as exc:
                logger.exception("strategy_failed", strategy=strategy.name)
                strategy_failures.append(
                    StrategyFailure(
                        strategy=strategy.name,
                        error_class=type(exc).__name__,
                        message=str(exc),
                        audit_message=_audit_message(exc),
                    )
                )
                continue

        if parent_verdict_cache.degraded:
            logger.warning(
                "parent_verdict_fetch_degraded",
                intent=intent,
                pack_kind="pack",
            )

        # Loud-by-default failure surfaces (C2 Phase 4).
        # 1. Single configured strategy that failed: required-strategy
        #    failure — never return an empty pack here.
        # 2. Multiple configured strategies and *all* of them failed:
        #    we cannot make progress, raise.
        _raise_if_blocking_strategy_failures(
            strategy_failures,
            len(self._strategies),
            pack_kind="pack",
        )
        self._record_embedder_resolve_failure(strategy_failures)

        # Promote metadata["source_strategy"] → strategy_source field
        all_items = self._promote_strategy_source(all_items)

        # Never serve both sides of a declared supersession (#613). Over the
        # whole pool, not per strategy: the successor may be on another axis.
        # Before dedup, so rows are per (strategy, item) like every gate, and
        # after the promote above, so each row carries its item's axis. A
        # successor the caller cannot read is no successor (#1029): the pack
        # is the one built without it, not one that names its presence.
        all_items, superseded = partition_superseded(
            all_items, successor_visible=reader_for(clearance, parent_verdict_cache)
        )
        rejected.extend(self._reject(superseded, SUPERSEDED_REJECTION_REASON))

        # The caller's clearance (#194): a document above it is withheld on
        # every strategy's candidates, a chunk by its parent's label too.
        # After supersession so the gate sees the survivors, but supersession
        # itself ignores a successor the caller cannot read (above), so a
        # restricted successor never withholds a loser the caller may read.
        all_items, over_clearance = partition_by_clearance(
            all_items, clearance, parent_verdict_cache
        )
        rejected.extend(self._reject(over_clearance, SENSITIVITY_REJECTION_REASON))
        # A promoted precedent is judged by its source's label as well as its
        # own (#1080), at this seam so every strategy is covered.
        all_items, precedent_withheld = self._apply_precedent_source_gate(
            all_items, clearance
        )
        rejected.extend(precedent_withheld)
        # A loser kept above still carries its stored ``superseded_by``: drop
        # an id the caller cannot read from the served copy (#1029).
        all_items = conceal_unreadable_successors(
            all_items, self._document_store, clearance
        )

        # The class-level serving prior runs after supersession is resolved,
        # not inside the per-strategy loop above: applying it earlier let a
        # withheld successor un-supersede its own loser (the loser stays
        # kept because, from the loop's point of view, nothing rejected the
        # successor yet). Running it here means a withheld successor's loser
        # stays rejected as superseded, and the successor is rejected as
        # class_prior — neither one reaches the pack.
        all_items, class_prior_rejected, class_prior_forms = (
            self._apply_class_prior_pool(
                all_items,
                config=class_prior_config,
                parent_verdict_cache=parent_verdict_cache,
            )
        )
        rejected.extend(class_prior_rejected)

        # Relevance cutoff (default off), after every other collect-seam gate
        # and before dedup, so each copy is judged with all its axes known.
        # One ledger read per build, shared by the cutoff's evidence
        # exemption and the feedback prior; neither reads it when off.
        build_evidence = MemoizedEvidence(self._feedback_evidence)
        cutoff = self._apply_relevance_cutoff_pool(all_items, build_evidence)
        all_items = cutoff.kept
        rejected.extend(cutoff.rejected)

        # Deduplicate by item_id (keep highest relevance_score)
        deduped, dedup_rejected = self._deduplicate_tracked(all_items)
        rejected.extend(dedup_rejected)

        # Fuzzy/semantic dedup (Gap 3.2): near-duplicates that survived exact
        # item_id dedup (mirrored schemas, cross-system clones) are collapsed
        # here via MinHash/LSH. Skipped when config is None.
        if self._semantic_dedup is not None:
            deduped, semantic_rejected = self._semantic_dedup_tracked(
                deduped, self._semantic_dedup
            )
            rejected.extend(semantic_rejected)

        # Defense-in-depth: drop any item whose metadata marks it structural,
        # even if it slipped past a strategy-level filter (e.g., a keyword
        # hit against a document whose parent entity is structural).
        if not include_structural:
            deduped, structural_dropped = self._partition(deduped, self._is_structural)
            rejected.extend(self._reject(structural_dropped, "structural_filter"))

        # Meta-Activity filter (Item 6 Phase 2): drop graph nodes that
        # represent Trellis's own analyzer runs. Without this default,
        # every agent-facing pack would pollute itself with the
        # ``Activity`` nodes emitted by ``record_meta_analysis``. Opt-in
        # via ``include_meta=True``.
        if not include_meta:
            deduped, meta_dropped = self._partition(deduped, self._is_meta_activity)
            meta_filtered_count = len(meta_dropped)
            rejected.extend(self._reject(meta_dropped, "meta_activity_filter"))

        # Session dedup: drop items recently served in this session.
        # ``refresh`` bypasses the subtraction entirely (client-compaction
        # signal — the caller lost its window and needs served items back).
        served: _ServedSet | None = None
        if session_id and not refresh:
            served = self._recently_served(
                session_id, window_minutes=session_dedup_window_minutes
            )
            if served.ids:
                deduped, session_dropped = self._partition(
                    deduped, lambda item: self._is_suppressed(item, served)
                )
                rejected.extend(self._reject(session_dropped, "session_dedup"))

        # Rerank if a reranker is configured (after dedup + filters, before budget).
        # Loud-by-default (C2 Phase 4): a configured reranker that fails
        # is a misconfiguration the caller needs to see — silently
        # falling back to unranked order would mask it.
        if self._reranker is not None:
            try:
                deduped = self._reranker.rerank(intent, deduped)
                logger.debug("reranker_applied", reranker=self._reranker.name)
            except Exception as exc:
                logger.exception("reranker_failed", reranker=self._reranker.name)
                msg = (
                    f"Reranker {self._reranker.name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise PackAssemblyError(msg, strategy_failures) from exc

        # Authority boost (off by default): after fusion, which would discard
        # a collect-seam multiplier, and before the sort below that makes it
        # move the item. Off returns ``deduped`` itself.
        authority_config = self._effective_authority_rank_config()
        deduped = apply_authority_rank(deduped, authority_config)
        authority_block = authority_rank_telemetry(authority_config, deduped)
        # Feedback prior (off by default): same seam, same reason. Off
        # returns ``deduped`` itself and no block.
        deduped, feedback_prior_block = self._apply_feedback_prior(
            deduped, build_evidence
        )

        # Content floor: demote (or, when configured, drop) items whose
        # excerpt carries no substance — the logic lives in
        # ``trellis.retrieve.excerpts``. Applied after rerank so the
        # penalty is not overwritten, and before the sort so it actually
        # moves the item down the ranking.
        floor_result = apply_content_floor(deduped, self._content_floor)
        deduped = floor_result.items
        rejected.extend(floor_result.rejected)

        # Sort by relevance_score descending
        deduped.sort(key=lambda x: x.relevance_score, reverse=True)

        # Apply budget: max_items first
        # A row cut here never reaches the token walk, so it is priced now
        # at what the walk would have charged (``_item_budget_tokens``): the
        # replay re-spends freed budget on it and has no other source.
        if len(deduped) > budget.max_items:
            rejected.extend(
                self._reject(
                    deduped[budget.max_items :],
                    "max_items",
                    price=lambda item: self._item_budget_tokens(
                        item, index_mode=index_mode
                    ),
                )
            )
        selected = deduped[: budget.max_items]

        # Apply budget: max_tokens (estimate ~4 chars per token). In index
        # mode each item is charged its index-line cost, not its excerpt.
        selected, token_rejected, budget_trace = self._apply_token_budget_tracked(
            selected, budget.max_tokens, index_mode=index_mode
        )
        rejected.extend(token_rejected)

        # Graduated disclosure runs *after* the walk, on the item set the
        # walk chose, so the tokens it frees are not spent (see
        # :mod:`trellis.retrieve.disclosure`). An index pack is already all
        # pointers, so it is exempt rather than cut twice.
        disclosure_config = DISCLOSURE_OFF if index_mode else self._disclosure
        disclosure_result = apply_disclosure(selected, disclosure_config)
        # Session dedup's second half (#1426): an unchanged item this session
        # saw only as a pointer gets one more serving, with a body. One that
        # disclosure would make a pointer again is withheld here. Every such
        # item sits in the tail, so re-running disclosure without it leaves
        # every other item's form unchanged, and the freed slot is not
        # backfilled: the walk has already run. The walk charged the item, so
        # its step stays in ``budget_trace`` marked ``withheld`` and its row
        # is priced at that charge: a replay re-runs the walk from both.
        repeat_ids = self._pointer_repeat_ids(selected, disclosure_result, served)
        if repeat_ids:
            selected, repeats = self._partition(
                selected, lambda item: item.item_id in repeat_ids
            )
            rejected.extend(
                self._reject(
                    repeats,
                    SESSION_DEDUP_POINTER_REPEAT_REASON,
                    price=partial(self._item_budget_tokens, index_mode=index_mode),
                )
            )
            disclosure_result = apply_disclosure(selected, disclosure_config)
        selected = disclosure_result.items
        budget_trace = self._recharge_budget_trace(
            budget_trace,
            selected,
            index_mode=index_mode,
            demoted=frozenset(disclosure_result.pointer_item_ids),
            withheld=dict.fromkeys(repeat_ids, SESSION_DEDUP_POINTER_REPEAT_REASON),
        )

        selected = self._annotate_selected_items(selected)

        # Repeat-source measurement (B2). Read-only, and taken *after*
        # disclosure so an extra serving already reduced to a pointer is
        # not counted as a body a rollup could reclaim. See
        # :mod:`trellis.retrieve.concentration` for the production numbers
        # that refused the rollup this measures.
        concentration = measure_parent_concentration(
            selected,
            pointer_item_ids=frozenset(disclosure_result.pointer_item_ids),
        )

        report = RetrievalReport(
            queries_run=len(strategies_used),
            candidates_found=candidates_found,
            items_selected=len(selected),
            duration_ms=round((time.perf_counter() - start_time) * 1000),
            strategies_used=strategies_used,
            graph_axis=graph_axis_withheld,
            rejected_items=rejected,
            budget_trace=budget_trace,
        )

        # Attach matching advisories and stamp per-item provenance
        # (Unit C1, foundation for D1 axis C semantic tightening).
        # Capped at :attr:`_ADVISORY_MAX_COUNT` (#392); provenance is
        # stamped from the *served* set, because an advisory the caller
        # never saw cannot have influenced anything it did.
        (
            advisories,
            advisories_matched,
            advisories_explored,
            advisories_filtered_legacy,
        ) = self._select_advisories(domain)
        selected = self._attach_advisory_provenance(selected, advisories)

        # What this build removed and did not serve (#404). Computed from
        # ``rejected`` against the *served* ids, so a rejection whose item
        # is on screen anyway (the losing copy of a dedup, or a row one
        # axis gated and another served) is not reported as withheld. See
        # :mod:`trellis.retrieve.withholding`.
        withholding = summarize_withheld(
            rejected,
            [item.item_id for item in selected],
            class_prior_forms=class_prior_forms,
        )

        pack = Pack(
            intent=intent,
            items=selected,
            retrieval_report=report,
            budget=budget,
            domain=domain,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            intent_family=intent_family or normalize_intent_family(intent=intent),
            advisories=advisories,
            assembled_at=utc_now(),
            # One home, on both pack kinds: ``SectionedPack`` has no
            # top-level ``RetrievalReport`` to hold this, and the renderer
            # must read it the same way for both.
            metadata={
                "withholding": withholding.as_telemetry(),
                **concealed_ids_metadata(
                    rejected, candidates, clearance, parent_verdict_cache
                ),
                # Empty unless the cutoff is on and cut something.
                **pack_metadata_for(cutoff),
            },
        )

        telemetry: dict[str, Any] = {
            "meta_filtered_count": meta_filtered_count,
            "content_floor": floor_result.as_telemetry(),
            "disclosure": disclosure_result.as_telemetry(),
            "parent_concentration": concentration.as_telemetry(),
            "withholding": withholding.as_telemetry(),
            "advisories_matched": advisories_matched,
            "advisories_explored": advisories_explored,
            "advisories_filtered_legacy": advisories_filtered_legacy,
            "class_prior": class_prior_telemetry(class_prior_config),
            "parent_verdict_degraded": parent_verdict_cache.degraded,
        }
        # Present only when the boost is on, so an off build's event is
        # unchanged. A held-out pack's telemetry is replaced below.
        if authority_block is not None:
            telemetry["authority_rank"] = authority_block
        # Present only when the cutoff is not off.
        if cutoff.telemetry is not None:
            telemetry["relevance_cutoff"] = cutoff.telemetry
        if feedback_prior_block is not None:
            telemetry["feedback_prior"] = feedback_prior_block
        # Present only when the section rendered; a held-out pack's metadata
        # and telemetry are replaced below, so it carries neither.
        nearby_block = self._attach_nearby(
            pack,
            unservable=lambda: self._nearby_unservable(
                cutoff.cut,
                include_structural=include_structural,
                include_meta=include_meta,
                served=served,
            ),
        )
        if nearby_block is not None:
            telemetry["nearby"] = nearby_block
        # The pack-effect holdout (:mod:`trellis.core.pack_holdout`), drawn
        # once the pack id exists and the would-be pack is known. A withheld
        # caller receives an ordinary empty pack: blind, so nothing in the
        # response names the holdout, and the would-be pack is recorded
        # apart from the served one in PACK_ASSEMBLED.
        withheld_from: Pack | None = None
        if is_held_out(pack.pack_id, self._holdout_rate):
            withheld_from, pack = pack, self._withhold_flat(pack)
            telemetry = self._withheld_flat_telemetry(
                index_mode=index_mode,
                class_prior_config=class_prior_config,
                parent_verdict_degraded=parent_verdict_cache.degraded,
                relevance_cutoff_block=cutoff.telemetry,
            )

        # R1 (#844): applied to the *served* pack only, after the holdout
        # draw above — ``withheld_from`` already captured the true would-be
        # advisories, so this cannot touch the audit trail. A pack that is
        # naturally empty (never drawn into the holdout) must still look
        # like a withheld one, which ``_withhold_flat`` already empties.
        pack = self._blind_advisories_for_empty_pack(pack, has_items=bool(pack.items))
        if NEARBY_KEY not in pack.metadata:
            telemetry.pop(NEARBY_KEY, None)

        # Optional assembly-time quality evaluation (fail-soft).
        self._attach_quality_report(pack)

        # Emit telemetry event
        if self._event_log is not None:
            self._emit_telemetry(
                pack,
                strategy_failures=strategy_failures,
                malformed_row_skips=malformed_row_skips,
                seed_entity_ids=list(graph_seed_ids),
                graph_axis_state=resolve_graph_axis_state(
                    self.strategy_names, strategies_used, graph_axis_withheld
                ),
                index_mode=index_mode,
                retrieval_phase=retrieval_phase,
                refresh=refresh,
                withheld_from=withheld_from,
                pointer_content_hashes=disclosure_result.pointer_content_hashes,
                **telemetry,
            )

        return pack

    def build_sectioned(  # noqa: PLR0912, PLR0915
        self,
        intent: str,
        *,
        clearance: Sensitivity,
        sections: list[SectionRequest],
        domain: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
        run_id: str | None = None,
        intent_family: str | None = None,
        filters: dict[str, Any] | None = None,
        tag_filters: dict[str, Any] | None = None,
        limit_per_strategy: int = 20,
        tier_mapper: TierMapper | None = None,
        include_structural: bool = False,
        include_meta: bool = False,
        session_dedup_window_minutes: int = DEFAULT_SESSION_DEDUP_WINDOW_MINUTES,
        refresh: bool = False,
        retrieval_phase: str | None = None,
        principal_id: str | None = None,
    ) -> SectionedPack:
        """Assemble a sectioned pack with independently budgeted sections.

        Session dedup (step 3a) mirrors :meth:`build`: content-aware
        suppression bounded by the time window and event-count cap, and
        ``refresh=True`` bypasses it for this call only (client-compaction
        signal). ``run_id`` / ``intent_family`` mirror :meth:`build` too.
        See :meth:`build` for the full contract.

        ``retrieval_phase`` (default ``None``) mirrors :meth:`build`: pass
        ``"post_hoc"`` when retrieving after the work is done, e.g. to check
        conclusions. Recorded only in the ``PACK_ASSEMBLED`` payload; a
        stated-but-unrecognised value raises :class:`ValueError`.

        Steps:
            1. Run all strategies once to collect a candidate pool.
            2. Deduplicate the pool.
            3. Drop structural items unless ``include_structural=True``.
            4. For each SectionRequest, filter candidates by section criteria,
               sort by relevance, apply per-section budget, annotate.
            5. Cross-section dedup: keep each item in its highest-scoring section.
            6. Emit telemetry and return SectionedPack.
        """
        _validate_retrieval_phase(retrieval_phase)
        if is_public_only(clearance):
            return self._build_public_sectioned(
                intent,
                clearance=clearance,
                sections=sections,
                domain=domain,
                agent_id=agent_id,
                session_id=session_id,
                run_id=run_id,
                intent_family=intent_family,
                filters=filters,
                tag_filters=tag_filters,
                limit_per_strategy=limit_per_strategy,
                tier_mapper=tier_mapper,
                include_structural=include_structural,
                include_meta=include_meta,
                principal_id=principal_id,
            )
        start_time = time.perf_counter()
        mapper = tier_mapper or TierMapper()

        # 1. Collect candidate pool (same as build())
        all_items: list[PackItem] = []
        strategies_used: list[str] = []
        candidates_found = 0
        strategy_failures: list[StrategyFailure] = []
        malformed_row_skips: dict[str, int] = {}
        # Pool-level rejections, for the withholding summary (#404). Kept
        # separate from the per-section ``RetrievalReport.rejected_items``,
        # which stays the content-floor attribution it already was: a
        # pool-level gate has no single section to be blamed on, and
        # copying it into every section would double-count.
        rejected: list[RejectedItem] = []

        scoped_filters, scoped_tag_filters = self._apply_domain_scope(
            domain, filters, tag_filters
        )
        merged_filters = self._build_filters(scoped_filters, scoped_tag_filters)
        signal_quality_spec = resolve_signal_quality_spec(scoped_tag_filters)
        if include_structural:
            merged_filters = dict(merged_filters) if merged_filters else {}
            merged_filters["include_structural"] = True
        # A section's ``entity_ids`` route items to that section (TierMapper)
        # *and* name where the caller wants the graph axis to look. Without
        # the second half an agent that named exactly the entity it is about
        # to touch still got the newest-nodes window, so anything attached
        # to that entity and older than the window was unreachable. The
        # union across sections, in first-named order; ``[]`` adds no key, so
        # a pack that names no entity builds exactly as it did.
        caller_entity_ids = list(
            dict.fromkeys(eid for section in sections for eid in section.entity_ids)
        )
        if caller_entity_ids:
            merged_filters = dict(merged_filters) if merged_filters else {}
            merged_filters[GRAPH_CALLER_SEED_IDS_KEY] = caller_entity_ids

        class_prior_config = self._effective_class_prior_config()
        graph_axis_withheld: str | None = None
        # One cache for the whole build — see the matching note in
        # :meth:`build`.
        parent_verdict_cache = ParentVerdictCache(self._document_store)
        # Every collected candidate, kept so a row an earlier gate rejects can
        # still be judged against the clearance (#1022).
        candidates = CandidateIndex(clearance)
        for strategy in self._strategies:
            try:
                found, axis_state, skipped = _search_strategy(
                    strategy,
                    intent,
                    limit=limit_per_strategy,
                    filters=(dict(merged_filters) if merged_filters else None),
                )
                graph_axis_withheld = axis_state or graph_axis_withheld
                servable = strip_non_servable(found)
                candidates.add(servable)
                self._record_skipped_rows(
                    strategy.name, skipped, candidates, rejected, malformed_row_skips
                )
                items, gate_rejected = self._apply_collect_gates(
                    servable,
                    signal_quality_spec=signal_quality_spec,
                    strategy_name=strategy.name,
                    parent_verdict_cache=parent_verdict_cache,
                )
                rejected.extend(gate_rejected)
                # The sectioned payload records no seeds (see
                # :meth:`_emit_telemetry`), so the stamp is only dropped.
                if strategy.name == GRAPH_STRATEGY_NAME:
                    items = _strip_graph_seeds(items)
                items = self._stamp_collecting_strategy(
                    items, strategy.name, config=class_prior_config
                )
                # Native per-strategy score, carried through fusion as
                # telemetry (trellis.retrieve.relevance_cutoff).
                items = stamp_native_scores(items, strategy.name)
                candidates_found += len(items)
                all_items.extend(items)
                strategies_used.append(strategy.name)
            # AGGREGATE: collected and re-raised post-loop by
            # _raise_if_blocking_strategy_failures (see matching note
            # in :meth:`build`); partial failures surface in the
            # PACK_ASSEMBLED event payload.
            except Exception as exc:
                logger.exception("strategy_failed", strategy=strategy.name)
                strategy_failures.append(
                    StrategyFailure(
                        strategy=strategy.name,
                        error_class=type(exc).__name__,
                        message=str(exc),
                        audit_message=_audit_message(exc),
                    )
                )
                continue

        if parent_verdict_cache.degraded:
            logger.warning(
                "parent_verdict_fetch_degraded",
                intent=intent,
                pack_kind="sectioned_pack",
            )

        # Loud-by-default failure surfaces (C2 Phase 4) — see build().
        _raise_if_blocking_strategy_failures(
            strategy_failures,
            len(self._strategies),
            pack_kind="sectioned pack",
        )
        self._record_embedder_resolve_failure(strategy_failures)

        # 1a. Pairwise supersession gate (#613) — see build(). A successor the
        # caller cannot read does not count as one.
        all_items, superseded = partition_superseded(
            all_items, successor_visible=reader_for(clearance, parent_verdict_cache)
        )
        rejected.extend(self._reject(superseded, SUPERSEDED_REJECTION_REASON))

        # The caller's clearance (#194): a document above it is withheld on
        # every strategy's candidates, a chunk by its parent's label too.
        # After supersession so the gate sees the survivors, but supersession
        # itself ignores a successor the caller cannot read (above).
        all_items, over_clearance = partition_by_clearance(
            all_items, clearance, parent_verdict_cache
        )
        rejected.extend(self._reject(over_clearance, SENSITIVITY_REJECTION_REASON))
        # A promoted precedent is judged by its source's label as well as its
        # own (#1080), at this seam so every strategy is covered.
        all_items, precedent_withheld = self._apply_precedent_source_gate(
            all_items, clearance
        )
        rejected.extend(precedent_withheld)
        # A kept loser's stored ``superseded_by`` is dropped when the caller
        # cannot read the successor — see build() (#1029).
        all_items = conceal_unreadable_successors(
            all_items, self._document_store, clearance
        )

        # 1b. Class-level serving prior, after supersession — see build().
        all_items, class_prior_rejected, class_prior_forms = (
            self._apply_class_prior_pool(
                all_items,
                config=class_prior_config,
                parent_verdict_cache=parent_verdict_cache,
            )
        )
        rejected.extend(class_prior_rejected)

        # 1c. Relevance cutoff (default off) — see build().
        # One ledger read per build, shared by the cutoff's evidence
        # exemption and the feedback prior; neither reads it when off.
        build_evidence = MemoizedEvidence(self._feedback_evidence)
        cutoff = self._apply_relevance_cutoff_pool(all_items, build_evidence)
        all_items = cutoff.kept
        rejected.extend(cutoff.rejected)

        # 2. Deduplicate
        deduped = self._deduplicate(all_items)

        # 2a. Fuzzy/semantic dedup (Gap 3.2 / #259). Per-section reports are
        # built later from the collapsed pool, so the rejection *records*
        # aren't threaded into section RetrievalReports — but the count is
        # kept so the sectioned PACK_ASSEMBLED emit carries the same
        # ``semantic_dedup_rejected`` observability as the flat path.
        semantic_dedup_rejected_count = 0
        if self._semantic_dedup is not None:
            deduped, semantic_rejected = self._semantic_dedup_tracked(
                deduped, self._semantic_dedup
            )
            semantic_dedup_rejected_count = len(semantic_rejected)
            rejected.extend(semantic_rejected)

        # 3. Defense-in-depth structural filter.
        if not include_structural:
            deduped, structural_dropped = self._partition(deduped, self._is_structural)
            rejected.extend(self._reject(structural_dropped, "structural_filter"))

        # 3a-meta. Meta-Activity filter (Item 6 Phase 2).
        meta_filtered_count = 0
        if not include_meta:
            deduped, meta_dropped = self._partition(deduped, self._is_meta_activity)
            meta_filtered_count = len(meta_dropped)
            rejected.extend(self._reject(meta_dropped, "meta_activity_filter"))

        # 3a. Session dedup: drop items recently served in this session.
        # ``refresh`` bypasses it (client-compaction signal) — see build().
        served: _ServedSet | None = None
        if session_id and not refresh:
            served = self._recently_served(
                session_id, window_minutes=session_dedup_window_minutes
            )
            if served.ids:
                deduped, session_dropped = self._partition(
                    deduped, lambda item: self._is_suppressed(item, served)
                )
                rejected.extend(self._reject(session_dropped, "session_dedup"))

        # 3b. Rerank the shared candidate pool before section filling.
        # Loud-by-default (C2 Phase 4) — see build().
        if self._reranker is not None:
            try:
                deduped = self._reranker.rerank(intent, deduped)
                logger.debug("reranker_applied_sectioned", reranker=self._reranker.name)
            except Exception as exc:
                logger.exception(
                    "reranker_failed_sectioned", reranker=self._reranker.name
                )
                msg = (
                    f"Reranker {self._reranker.name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise PackAssemblyError(msg, strategy_failures) from exc

        # 3b'. Authority boost (off by default) — mirrors build(): after
        # fusion, before the per-section sort that makes it move an item.
        authority_config = self._effective_authority_rank_config()
        deduped = apply_authority_rank(deduped, authority_config)
        authority_block = authority_rank_telemetry(authority_config, deduped)
        # Feedback prior (off by default): same seam, same reason. Off
        # returns ``deduped`` itself and no block.
        deduped, feedback_prior_block = self._apply_feedback_prior(
            deduped, build_evidence
        )

        # 3c. Content floor over the shared pool — mirrors build(). The floor
        # runs before items are assigned to sections, so a dropped item has
        # no single "best" section to be attributed to; it is recorded on
        # every section whose filter it matched, i.e. every report where its
        # absence would otherwise be unexplained.
        floor_result = apply_content_floor(deduped, self._content_floor)
        floor_rejections = {r.item_id: r for r in floor_result.rejected}
        floor_dropped = [i for i in deduped if i.item_id in floor_rejections]
        deduped = floor_result.items
        rejected.extend(floor_result.rejected)

        # 4. Fill each section independently
        #    Track which section each item lands in (for cross-section dedup)
        #
        #    Keyed by the section's *position* in the request, never its
        #    name: names are caller-supplied and nothing makes them unique,
        #    so a name key let a second same-named section overwrite the
        #    first's selection (silently dropping its items) and then pass
        #    the "best section" test alongside it, serving the same item
        #    twice in one pack.
        item_best_section: dict[
            str, tuple[int, float]
        ] = {}  # item_id -> (section index, score)
        raw_sections: dict[int, list[PackItem]] = {}
        # Ids some requested section matched, accumulated across the fill
        # loop so the section-routing gate below can be defined as "matched
        # *no* section" rather than per-section leftovers (#440).
        matched_any: set[str] = set()

        for section_idx, section_req in enumerate(sections):
            section_budget = PackBudget(
                max_items=section_req.max_items,
                max_tokens=section_req.max_tokens,
            )

            # Filter candidates for this section
            matched = [
                item for item in deduped if mapper.matches_section(item, section_req)
            ]
            matched_any.update(item.item_id for item in matched)
            matched.sort(key=lambda x: x.relevance_score, reverse=True)

            # Apply per-section budget. Both cuts are recorded: an item
            # a section could not afford is absent for a reason the caller
            # can act on, and the withholding summary drops it again if
            # another section served it (rejected minus served).
            within_items = matched[: section_budget.max_items]
            rejected.extend(
                self._reject(matched[section_budget.max_items :], "max_items")
            )
            selected = self._apply_token_budget(within_items, section_budget.max_tokens)
            rejected.extend(self._reject(within_items[len(selected) :], "token_budget"))

            raw_sections[section_idx] = selected

            for item in selected:
                prev = item_best_section.get(item.item_id)
                if prev is None or item.relevance_score > prev[1]:
                    item_best_section[item.item_id] = (
                        section_idx,
                        item.relevance_score,
                    )

        # 4a. Section routing is a removal gate like any other, and until
        # #440 it was the only one that recorded nothing — so a sectioned
        # pack could route every candidate away, serve zero items and
        # report ``total: 0 withheld``, a stronger and more misleading
        # signal than the silence #404 replaced. ``summarize_withheld``
        # reports the count apart from ``by_reason``; the measured reason
        # is in :mod:`trellis.retrieve.withholding`.
        #
        # "Matched no section at all", not per-section leftovers: an item
        # that matched section B and lost B's ``max_items`` cut must stay
        # attributed to ``max_items``, and a per-section row from section A
        # could win that attribution on ordering alone. The two sets are
        # disjoint by construction, so appending after the loop leaves
        # first-reason attribution intact for every other gate.
        rejected.extend(
            self._reject(
                [item for item in deduped if item.item_id not in matched_any],
                SECTION_FILTER_REASON,
            )
        )

        # Snapshotted once rather than per section: every section report
        # describes the same build, and timing each separately would
        # measure the loop body's own dict lookups, not retrieval.
        section_duration_ms = round((time.perf_counter() - start_time) * 1000)

        # 4. Cross-section dedup — keep item only in its best section
        pack_sections: list[PackSection] = []
        for section_idx, section_req in enumerate(sections):
            deduped_items = [
                item
                for item in raw_sections.get(section_idx, [])
                if item_best_section.get(item.item_id, (None,))[0] == section_idx
            ]

            annotated = self._annotate_selected_items(deduped_items)
            # Tag selection_reason with section name
            annotated = [
                item.model_copy(
                    update={
                        "selection_reason": f"section:{section_req.name}",
                    }
                )
                for item in annotated
            ]

            section_report = RetrievalReport(
                queries_run=len(strategies_used),
                candidates_found=len(raw_sections.get(section_idx, [])),
                items_selected=len(annotated),
                duration_ms=section_duration_ms,
                strategies_used=strategies_used,
                graph_axis=graph_axis_withheld,
                rejected_items=[
                    floor_rejections[item.item_id]
                    for item in floor_dropped
                    if mapper.matches_section(item, section_req)
                ],
            )

            pack_sections.append(
                PackSection(
                    name=section_req.name,
                    items=annotated,
                    retrieval_report=section_report,
                    budget=PackBudget(
                        max_items=section_req.max_items,
                        max_tokens=section_req.max_tokens,
                    ),
                )
            )

        (
            advisories,
            advisories_matched,
            advisories_explored,
            advisories_filtered_legacy,
        ) = self._select_advisories(domain)

        # Stamp per-item advisory provenance across all sections
        # (Unit C1, foundation for D1 axis C semantic tightening).
        if advisories:
            for section in pack_sections:
                section.items = self._attach_advisory_provenance(
                    section.items, advisories
                )

        withholding = summarize_withheld(
            rejected,
            [item.item_id for section in pack_sections for item in section.items],
            class_prior_forms=class_prior_forms,
        )

        sectioned_pack = SectionedPack(
            intent=intent,
            sections=pack_sections,
            domain=domain,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            intent_family=intent_family or normalize_intent_family(intent=intent),
            advisories=advisories,
            assembled_at=utc_now(),
            metadata={
                "withholding": withholding.as_telemetry(),
                **concealed_ids_metadata(
                    rejected, candidates, clearance, parent_verdict_cache
                ),
                # Empty unless the cutoff is on and cut something.
                **pack_metadata_for(cutoff),
            },
        )

        telemetry: dict[str, Any] = {
            "meta_filtered_count": meta_filtered_count,
            "semantic_dedup_rejected_count": semantic_dedup_rejected_count,
            "content_floor": floor_result.as_telemetry(),
            "withholding": withholding.as_telemetry(),
            "advisories_matched": advisories_matched,
            "advisories_explored": advisories_explored,
            "advisories_filtered_legacy": advisories_filtered_legacy,
            "class_prior": class_prior_telemetry(class_prior_config),
            "parent_verdict_degraded": parent_verdict_cache.degraded,
        }
        if authority_block is not None:
            telemetry["authority_rank"] = authority_block
        # Present only when the cutoff is not off.
        if cutoff.telemetry is not None:
            telemetry["relevance_cutoff"] = cutoff.telemetry
        if feedback_prior_block is not None:
            telemetry["feedback_prior"] = feedback_prior_block
        # Present only when the section rendered; a held-out pack's metadata
        # and telemetry are replaced below, so it carries neither.
        nearby_block = self._attach_nearby(
            sectioned_pack,
            unservable=lambda: self._nearby_unservable(
                cutoff.cut,
                include_structural=include_structural,
                include_meta=include_meta,
                served=served,
            ),
        )
        if nearby_block is not None:
            telemetry["nearby"] = nearby_block
        # The pack-effect holdout, drawn as in :meth:`build`: the whole
        # sectioned pack is withheld or none of it.
        withheld_from: SectionedPack | None = None
        if is_held_out(sectioned_pack.pack_id, self._holdout_rate):
            withheld_from = sectioned_pack
            sectioned_pack = self._withhold_sectioned(sectioned_pack)
            telemetry = self._withheld_sectioned_telemetry(
                class_prior_config=class_prior_config,
                parent_verdict_degraded=parent_verdict_cache.degraded,
                relevance_cutoff_block=cutoff.telemetry,
            )

        # R1 (#844): see the matching comment in :meth:`build` — applied
        # after the holdout draw, so ``withheld_from`` keeps the true
        # would-be advisories and only the served pack is blinded.
        sectioned_pack = self._blind_advisories_for_empty_pack(
            sectioned_pack,
            has_items=any(section.items for section in sectioned_pack.sections),
        )
        if NEARBY_KEY not in sectioned_pack.metadata:
            telemetry.pop(NEARBY_KEY, None)

        # 5. Emit telemetry
        if self._event_log is not None:
            self._emit_sectioned_telemetry(
                sectioned_pack,
                strategy_failures=strategy_failures,
                malformed_row_skips=malformed_row_skips,
                graph_axis_state=resolve_graph_axis_state(
                    self.strategy_names, strategies_used, graph_axis_withheld
                ),
                retrieval_phase=retrieval_phase,
                refresh=refresh,
                withheld_from=withheld_from,
                **telemetry,
            )

        return sectioned_pack

    def _public_strategies(self) -> list[SearchStrategy]:
        """The axes a public-only caller runs: the keyword and semantic axes.

        An allow-list, not a deny-list. Only these two have a public-only read
        (``public_result``) that ranks public documents alone, so a strategy
        added later (a plugin, or the graph axis) does not run for this caller
        until it has one: it is not in ``strategies_used``, and the pack's
        ``axes`` block lists it as not run (``failed``), or reads the graph
        axis ``"absent"``. The graph axis serves entities, which carry no
        document label, and would report on the graph (seeded or not, how many
        nodes matched), which is a function of what the caller may not read.
        """
        return [
            s
            for s in self._strategies
            if isinstance(s, (KeywordSearch, SemanticSearch))
        ]

    def _search_public(
        self,
        strategy: SearchStrategy,
        intent: str,
        *,
        limit: int,
        filters: dict[str, Any] | None,
        clearance: Sensitivity,
        signal_quality_spec: dict[str, Any],
        parent_verdict_cache: ParentVerdictCache,
        public_read: PublicRead,
    ) -> list[PackItem]:
        """One axis's items for a public-only caller: readable, refreshed, gated.

        The strategy reads public documents alone (``public_result``): which
        rows it ranks and the scores it ranks them by are functions of those
        documents, so there is no window to widen and no hidden row to
        outrank a public one. Each row is then rebuilt from its stored
        document (:func:`readable_stored_copy`, which also re-applies the
        label) before the archived and noise gates judge it, so a stale
        vector row cannot carry text or a stamp the document no longer holds.
        """
        if isinstance(strategy, KeywordSearch):
            found = strategy.public_result(
                intent, limit=limit, filters=filters, read=public_read
            ).items
        elif isinstance(strategy, SemanticSearch):
            found = strategy.public_result(
                intent,
                self._document_store,
                limit=limit,
                filters=filters,
                read=public_read,
            ).items
        else:  # pragma: no cover - _public_strategies never offers another
            msg = f"strategy {strategy.name!r} has no public-only read"
            raise TypeError(msg)
        readable = [
            copy
            for item in strip_non_servable(found)
            if (
                copy := readable_stored_copy(
                    clearance,
                    item,
                    parent_verdict_cache,
                    excerpt_max_chars=self._excerpt_max_chars,
                )
            )
            is not None
        ]
        kept, _gate_rejected = self._apply_collect_gates(
            readable,
            signal_quality_spec=signal_quality_spec,
            strategy_name=strategy.name,
            parent_verdict_cache=parent_verdict_cache,
        )
        return kept[:limit]

    @public_read_slot()
    def _collect_public_pool(
        self,
        intent: str,
        *,
        clearance: Sensitivity,
        filters: dict[str, Any] | None,
        tag_filters: dict[str, Any] | None,
        domain: str | None,
        limit_per_strategy: int,
        include_structural: bool,
        include_meta: bool,
        pack_kind: str,
    ) -> tuple[list[PackItem], int, list[str], list[StrategyFailure]]:
        """The public-only candidate pool, down to dedup and structural filters.

        Returns ``(pool, candidates_found, strategies_used, strategy_failures)``.
        ``candidates_found`` counts the rows that were readable and passed every
        gate that can withhold one (collect, supersession, class prior), which
        is all a public-only caller may be told about the search. Everything
        here, supersession included, sees only whole documents labelled
        ``public``, so the pool is a function of those documents alone.

        Holds one public-read slot for the whole collection
        (:func:`~trellis.retrieve.public_rank.public_read_slot`), so a process
        runs at most a few of these at once; at the limit it raises
        :class:`~trellis.errors.PublicReadBusyError` before reading anything.
        """
        scoped_filters, scoped_tag_filters = self._apply_domain_scope(
            domain, filters, tag_filters
        )
        merged_filters = self._build_filters(scoped_filters, scoped_tag_filters)
        signal_quality_spec = resolve_signal_quality_spec(scoped_tag_filters)
        if include_structural:
            merged_filters = dict(merged_filters) if merged_filters else {}
            merged_filters["include_structural"] = True
        class_prior_config = self._effective_class_prior_config()
        parent_verdict_cache = ParentVerdictCache(self._document_store)
        strategies = self._public_strategies()
        # One read of the public documents, shared by the keyword and semantic
        # axes: they ask for the same rows.
        public_read = PublicRead(
            self._document_store, filters=public_store_filters(merged_filters)
        )
        pool: list[PackItem] = []
        strategies_used: list[str] = []
        strategy_failures: list[StrategyFailure] = []
        for strategy in strategies:
            try:
                items = self._search_public(
                    strategy,
                    intent,
                    limit=limit_per_strategy,
                    filters=merged_filters,
                    clearance=clearance,
                    signal_quality_spec=signal_quality_spec,
                    parent_verdict_cache=parent_verdict_cache,
                    public_read=public_read,
                )
                items = self._stamp_collecting_strategy(
                    items, strategy.name, config=class_prior_config
                )
                pool.extend(items)
                strategies_used.append(strategy.name)
            # AGGREGATE: re-raised by _raise_if_blocking_strategy_failures,
            # exactly as on the ordinary path.
            except Exception as exc:
                logger.exception("strategy_failed", strategy=strategy.name)
                strategy_failures.append(
                    StrategyFailure(
                        strategy=strategy.name,
                        error_class=type(exc).__name__,
                        message=str(exc),
                        audit_message=_audit_message(exc),
                    )
                )
        _raise_if_blocking_strategy_failures(
            strategy_failures, len(strategies), pack_kind=pack_kind
        )
        pool = self._promote_strategy_source(pool)
        # Supersession among documents the caller may read: a successor it
        # cannot read is no successor, and a hidden document is not a
        # candidate at all by now.
        pool, _superseded = partition_superseded(
            pool, successor_visible=reader_for(clearance, parent_verdict_cache)
        )
        pool, _class_prior_rejected, _forms = self._apply_class_prior_pool(
            pool,
            config=class_prior_config,
            parent_verdict_cache=parent_verdict_cache,
        )
        # Counted once every gate that can withhold a row has run, so a
        # document that was found and then withheld is not in it.
        candidates_found = len(pool)
        pool, _dedup_rejected = self._deduplicate_tracked(pool)
        if self._semantic_dedup is not None:
            pool, _semantic_rejected = self._semantic_dedup_tracked(
                pool, self._semantic_dedup
            )
        if not include_structural:
            pool, _structural = self._partition(pool, self._is_structural)
        if not include_meta:
            pool, _meta = self._partition(pool, self._is_meta_activity)
        return pool, candidates_found, strategies_used, strategy_failures

    def _rerank_and_project_public(
        self,
        intent: str,
        pool: list[PackItem],
        strategy_failures: list[StrategyFailure],
    ) -> list[PackItem]:
        """Rerank, apply the content floor, and cut each item to what is served.

        The feedback prior is deliberately absent here, in every mode: its
        evidence is how non-public callers graded items, and the served order
        alone would disclose it (see :mod:`trellis.retrieve.feedback_prior`).

        Projection comes last so the allowlist is applied to the item the
        reranker returned (it adds ``original_score`` to the breakdown), and
        before anything that renders the item (the disclosure pointer label
        reads the metadata, which by then is the allowlisted set).
        """
        if self._reranker is not None:
            try:
                pool = self._reranker.rerank(intent, pool)
            except Exception as exc:
                logger.exception("reranker_failed", reranker=self._reranker.name)
                msg = (
                    f"Reranker {self._reranker.name!r} failed: "
                    f"{type(exc).__name__}: {exc}"
                )
                raise PackAssemblyError(msg, strategy_failures) from exc
        # Off returns ``pool`` itself; see the matching seam in :meth:`build`.
        pool = apply_authority_rank(pool, self._effective_authority_rank_config())
        pool = apply_content_floor(pool, self._content_floor).items
        return [project_for_public(item) for item in pool]

    def _emit_public_served(
        self,
        pack_id: str,
        *,
        entity_type: str,
        items: Iterable[PackItem],
        principal_id: str | None,
    ) -> None:
        """Record what a public-only pack served, in its own event type.

        Not ``PACK_ASSEMBLED``: that event drives the holdout, session dedup,
        attribution and promotion, and an ``external`` key is outside all of
        them. This one answers only "what did that key read": the pack id,
        the item ids served, their count, and the key's id.
        """
        if self._event_log is None:
            return
        served = [item.item_id for item in items]
        self._event_log.emit(
            EventType.PUBLIC_PACK_SERVED,
            source="pack_builder",
            entity_id=pack_id,
            entity_type=entity_type,
            payload={
                "pack_id": pack_id,
                "served_item_ids": served,
                "count": len(served),
                "key_id": principal_id,
            },
        )

    def _build_public(
        self,
        intent: str,
        *,
        clearance: Sensitivity,
        domain: str | None,
        agent_id: str | None,
        session_id: str | None,
        run_id: str | None,
        intent_family: str | None,
        budget: PackBudget | None,
        filters: dict[str, Any] | None,
        tag_filters: dict[str, Any] | None,
        limit_per_strategy: int,
        include_structural: bool,
        include_meta: bool,
        index_mode: bool,
        principal_id: str | None,
    ) -> Pack:
        """The flat pack for a public-only caller (an ``external`` API key).

        What this caller receives must not depend on anything it may not read,
        so this is a separate pipeline rather than a filter on
        :meth:`build`'s. It differs from the ordinary path in that:

        * the candidate pool holds public whole documents only, re-read from
          their stored rows (:meth:`_search_public`); the graph axis does not
          run;
        * nothing counts what was filtered: ``candidates_found`` counts only
          what passed, ``rejected_items`` and the withholding block are empty
          (same keys), and no concealed-id list is attached;
        * item metadata is cut to the allowlist and no raw strategy score is
          served;
        * the pack is not drawn into the holdout, does not read or write
          session dedup, runs no quality evaluator, and emits
          ``PUBLIC_PACK_SERVED`` instead of ``PACK_ASSEMBLED``.
        """
        start_time = time.perf_counter()
        budget = budget or PackBudget()
        pool, candidates_found, strategies_used, strategy_failures = (
            self._collect_public_pool(
                intent,
                clearance=clearance,
                filters=filters,
                tag_filters=tag_filters,
                domain=domain,
                limit_per_strategy=limit_per_strategy,
                include_structural=include_structural,
                include_meta=include_meta,
                pack_kind="pack",
            )
        )
        self._record_embedder_resolve_failure(strategy_failures)
        pool = self._rerank_and_project_public(intent, pool, strategy_failures)
        pool.sort(key=lambda x: x.relevance_score, reverse=True)
        selected = pool[: budget.max_items]
        selected, _token_rejected, budget_trace = self._apply_token_budget_tracked(
            selected, budget.max_tokens, index_mode=index_mode
        )
        disclosure_result = apply_disclosure(
            selected, DISCLOSURE_OFF if index_mode else self._disclosure
        )
        selected = disclosure_result.items
        budget_trace = self._recharge_budget_trace(
            budget_trace,
            selected,
            index_mode=index_mode,
            demoted=frozenset(disclosure_result.pointer_item_ids),
        )
        selected = self._annotate_selected_items(selected)
        pack = Pack(
            intent=intent,
            items=selected,
            retrieval_report=RetrievalReport(
                queries_run=len(strategies_used),
                candidates_found=candidates_found,
                items_selected=len(selected),
                duration_ms=round((time.perf_counter() - start_time) * 1000),
                strategies_used=strategies_used,
                rejected_items=[],
                budget_trace=budget_trace,
            ),
            budget=budget,
            domain=domain,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            intent_family=intent_family or normalize_intent_family(intent=intent),
            advisories=[],
            assembled_at=utc_now(),
            metadata={"withholding": public_withholding(len(selected))},
        )
        self._emit_public_served(
            pack.pack_id,
            entity_type="pack",
            items=pack.items,
            principal_id=principal_id,
        )
        return pack

    def _build_public_sectioned(
        self,
        intent: str,
        *,
        clearance: Sensitivity,
        sections: list[SectionRequest],
        domain: str | None,
        agent_id: str | None,
        session_id: str | None,
        run_id: str | None,
        intent_family: str | None,
        filters: dict[str, Any] | None,
        tag_filters: dict[str, Any] | None,
        limit_per_strategy: int,
        tier_mapper: TierMapper | None,
        include_structural: bool,
        include_meta: bool,
        principal_id: str | None,
    ) -> SectionedPack:
        """The sectioned pack for a public-only caller; see :meth:`_build_public`.

        Sections are routed on the allowlisted metadata only: a section that
        filters on a tag or affinity the allowlist drops matches nothing, so
        routing cannot be used to read a stored field the pack would not
        serve. A section with no filter takes every candidate.
        """
        start_time = time.perf_counter()
        mapper = tier_mapper or TierMapper()
        pool, _candidates_found, strategies_used, strategy_failures = (
            self._collect_public_pool(
                intent,
                clearance=clearance,
                filters=filters,
                tag_filters=tag_filters,
                domain=domain,
                limit_per_strategy=limit_per_strategy,
                include_structural=include_structural,
                include_meta=include_meta,
                pack_kind="sectioned pack",
            )
        )
        self._record_embedder_resolve_failure(strategy_failures)
        pool = self._rerank_and_project_public(intent, pool, strategy_failures)
        item_best_section: dict[str, tuple[int, float]] = {}
        raw_sections: dict[int, list[PackItem]] = {}
        for section_idx, section_req in enumerate(sections):
            matched = [
                item for item in pool if mapper.matches_section(item, section_req)
            ]
            matched.sort(key=lambda x: x.relevance_score, reverse=True)
            within_items = matched[: section_req.max_items]
            selected = self._apply_token_budget(within_items, section_req.max_tokens)
            raw_sections[section_idx] = selected
            for item in selected:
                prev = item_best_section.get(item.item_id)
                if prev is None or item.relevance_score > prev[1]:
                    item_best_section[item.item_id] = (
                        section_idx,
                        item.relevance_score,
                    )
        section_duration_ms = round((time.perf_counter() - start_time) * 1000)
        pack_sections: list[PackSection] = []
        for section_idx, section_req in enumerate(sections):
            kept = [
                item
                for item in raw_sections.get(section_idx, [])
                if item_best_section.get(item.item_id, (None,))[0] == section_idx
            ]
            annotated = [
                item.model_copy(
                    update={"selection_reason": f"section:{section_req.name}"}
                )
                for item in self._annotate_selected_items(kept)
            ]
            pack_sections.append(
                PackSection(
                    name=section_req.name,
                    items=annotated,
                    retrieval_report=RetrievalReport(
                        queries_run=len(strategies_used),
                        candidates_found=len(raw_sections.get(section_idx, [])),
                        items_selected=len(annotated),
                        duration_ms=section_duration_ms,
                        strategies_used=strategies_used,
                        rejected_items=[],
                    ),
                    budget=PackBudget(
                        max_items=section_req.max_items,
                        max_tokens=section_req.max_tokens,
                    ),
                )
            )
        sectioned_pack = SectionedPack(
            intent=intent,
            sections=pack_sections,
            domain=domain,
            agent_id=agent_id,
            session_id=session_id,
            run_id=run_id,
            intent_family=intent_family or normalize_intent_family(intent=intent),
            advisories=[],
            assembled_at=utc_now(),
            metadata={
                "withholding": public_withholding(
                    sum(len(sec.items) for sec in pack_sections)
                )
            },
        )
        self._emit_public_served(
            sectioned_pack.pack_id,
            entity_type="sectioned_pack",
            items=[item for section in pack_sections for item in section.items],
            principal_id=principal_id,
        )
        return sectioned_pack

    @staticmethod
    def _withhold_flat(pack: Pack) -> Pack:
        """The pack a withheld caller receives: the same pack, emptied.

        Identity and request fields stay (``pack_id``, intent, budget,
        session, run, intent family). Items and advisories go, and the
        report and withholding summary are the ones a build that found
        nothing carries, so the response reads like any greenfield pack.
        """
        report = pack.retrieval_report
        return pack.model_copy(
            update={
                "items": [],
                "advisories": [],
                "retrieval_report": RetrievalReport(
                    queries_run=report.queries_run,
                    duration_ms=report.duration_ms,
                    strategies_used=list(report.strategies_used),
                    graph_axis=report.graph_axis,
                ),
                "metadata": {"withholding": summarize_withheld([], []).as_telemetry()},
            }
        )

    @staticmethod
    def _withhold_sectioned(pack: SectionedPack) -> SectionedPack:
        """The sectioned pack a withheld caller receives: every section empty.

        Section names and budgets stay, because the request fixed them;
        each section's report is the one an empty section carries.
        """
        return pack.model_copy(
            update={
                "sections": [
                    PackSection(
                        name=section.name,
                        retrieval_report=RetrievalReport(
                            queries_run=section.retrieval_report.queries_run,
                            duration_ms=section.retrieval_report.duration_ms,
                            strategies_used=list(
                                section.retrieval_report.strategies_used
                            ),
                            graph_axis=section.retrieval_report.graph_axis,
                        ),
                        budget=section.budget,
                    )
                    for section in pack.sections
                ],
                "advisories": [],
                "metadata": {"withholding": summarize_withheld([], []).as_telemetry()},
            }
        )

    def _withheld_flat_telemetry(
        self,
        *,
        index_mode: bool,
        class_prior_config: ClassPriorConfig,
        parent_verdict_degraded: bool,
        relevance_cutoff_block: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Telemetry blocks for the empty pack a withheld caller received.

        Each is what this builder computes over an empty item list, so a
        withheld row's standard keys read as a greenfield pack's; the
        would-be pack rides the ``holdout_*`` keys instead. ``class_prior``
        and ``parent_verdict_degraded`` are the exceptions: both describe
        the gate run's *configuration* or outcome, not anything derived
        from the (empty) item list, so both are passed in rather than
        recomputed over ``[]`` — the gate already ran before the holdout
        draw, so the served branch would have reported the same values.
        """
        disclosure = apply_disclosure(
            [], DISCLOSURE_OFF if index_mode else self._disclosure
        )
        return {
            "meta_filtered_count": 0,
            "content_floor": apply_content_floor(
                [], self._content_floor
            ).as_telemetry(),
            "disclosure": disclosure.as_telemetry(),
            "parent_concentration": measure_parent_concentration(
                [], pointer_item_ids=frozenset()
            ).as_telemetry(),
            "withholding": summarize_withheld([], []).as_telemetry(),
            "advisories_matched": 0,
            "advisories_explored": [],
            "advisories_filtered_legacy": 0,
            "class_prior": class_prior_telemetry(class_prior_config),
            "parent_verdict_degraded": parent_verdict_degraded,
            **self._withheld_cutoff_block(relevance_cutoff_block),
        }

    @staticmethod
    def _withheld_cutoff_block(block: dict[str, Any] | None) -> dict[str, Any]:
        """The relevance-cutoff key a held-out row carries: config only.

        Like ``class_prior``: the gate ran before the draw, so its mode and
        thresholds are recorded, but never its outcome or an item id (the
        would-be pack rides the ``holdout_*`` keys). Absent when off.
        """
        config_only = relevance_cutoff_holdout_telemetry(block)
        return {} if config_only is None else {"relevance_cutoff": config_only}

    def _withheld_sectioned_telemetry(
        self,
        *,
        class_prior_config: ClassPriorConfig,
        parent_verdict_degraded: bool,
        relevance_cutoff_block: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """The sectioned counterpart of :meth:`_withheld_flat_telemetry`."""
        return {
            "meta_filtered_count": 0,
            "semantic_dedup_rejected_count": 0,
            "content_floor": apply_content_floor(
                [], self._content_floor
            ).as_telemetry(),
            "withholding": summarize_withheld([], []).as_telemetry(),
            "advisories_matched": 0,
            "advisories_explored": [],
            "advisories_filtered_legacy": 0,
            "class_prior": class_prior_telemetry(class_prior_config),
            "parent_verdict_degraded": parent_verdict_degraded,
            **self._withheld_cutoff_block(relevance_cutoff_block),
        }

    def _emit_sectioned_telemetry(
        self,
        pack: SectionedPack,
        *,
        strategy_failures: list[StrategyFailure] | None = None,
        malformed_row_skips: dict[str, int] | None = None,
        graph_axis_state: str,
        meta_filtered_count: int = 0,
        semantic_dedup_rejected_count: int = 0,
        content_floor: dict[str, Any] | None = None,
        withholding: dict[str, Any] | None = None,
        advisories_matched: int | None = None,
        advisories_explored: list[str] | None = None,
        advisories_filtered_legacy: int | None = None,
        class_prior: dict[str, Any],
        authority_rank: dict[str, Any] | None = None,
        relevance_cutoff: dict[str, Any] | None = None,
        feedback_prior: dict[str, Any] | None = None,
        nearby: dict[str, Any] | None = None,
        withheld_from: SectionedPack | None = None,
        retrieval_phase: str | None = None,
        refresh: bool = False,
        parent_verdict_degraded: bool = False,
    ) -> None:
        """Emit telemetry event for a sectioned pack.

        ``retrieval_phase`` and ``refresh`` are passed as explicit kwargs,
        outside the swappable ``telemetry`` dict, so they survive the
        holdout branch unchanged (the same posture ``index_mode`` takes on
        the flat path) — see ``retrieval_phase`` / ``refresh`` in
        :meth:`_emit_telemetry` for the full rationale.

        ``graph_axis_state`` (#961) mirrors the flat path's key of the same
        name and rides the same way: ``"ran"``, ``"failed"``,
        ``"unseeded_fallback_off"`` or ``"absent"``, one value for the whole
        pack because all sections share one build. It reads from the build,
        not from a section's report, so it is present even when the request
        named no section.

        ``holdout`` / ``holdout_rate`` and, on a withheld pack's row,
        ``holdout_sections`` / ``holdout_advisory_ids`` follow the flat
        path (see :meth:`_emit_telemetry`); ``holdout_sections`` rows have
        the shape of ``sections``.

        ``semantic_dedup_rejected_count`` (#259) mirrors the flat path's
        ``semantic_dedup_rejected`` payload field so near-duplicate
        suppression is observable on both pack kinds. Additive field —
        consumers ``payload.get(...)`` with a default. ``content_floor``
        mirrors the flat path's field of the same name, and so does
        ``withholding`` (#404) — emitted even when nothing was withheld, so
        a consumer can tell an empty summary from a missing one.

        ``class_prior`` (:func:`trellis.retrieve.class_prior.class_prior_telemetry`)
        is the ``{mode, forms, axes}`` configuration the class-prior gate
        ran with for this build — a required kwarg, never defaulted, so a
        caller cannot forget it; emitted even when ``mode == "off"``, the
        same posture ``withholding`` takes, so a reader can tell the gate
        was off from the gate never having run at all.

        ``advisories_matched`` (#392) is how many advisories matched the
        pack's scope *before* ``_ADVISORY_MAX_COUNT`` cut them, so an
        operator can see that a cap bound without inferring it from which
        build was deployed. Equal to ``len(advisory_ids)`` whenever the
        cap did not bind.

        ``advisories_filtered_legacy`` (decision-ledger D-4, option B) is how
        many matching advisories were withheld for predating the #394
        generator repair — rows ``_is_legacy_advisory`` identifies by a
        missing ``evidence_confidence``, dropped before ranking/capping so
        one can never occupy an explore or cap slot. ``0`` when the
        ``TRELLIS_FILTER_LEGACY_ADVISORIES`` knob is off, since nothing is
        withheld in that case.
        """
        per_item_estimates = [
            item.estimated_tokens or self._token_counter.count(item.excerpt)
            for section in pack.sections
            for item in section.items
        ]
        total_budget = sum(section.budget.max_tokens for section in pack.sections)
        token_budget_fields = self._build_token_budget_payload(
            total_budget,
            excerpts=lambda: [
                item.excerpt for section in pack.sections for item in section.items
            ],
            per_item_estimates=per_item_estimates,
        )
        holdout: dict[str, Any] = {
            HOLDOUT_KEY: withheld_from is not None,
            HOLDOUT_RATE_KEY: self._holdout_rate,
        }
        if withheld_from is not None:
            holdout[HOLDOUT_SECTIONS_KEY] = self._section_rows(withheld_from.sections)
            holdout[HOLDOUT_ADVISORY_IDS_KEY] = [
                a.advisory_id for a in withheld_from.advisories
            ]
        self._event_log.emit(  # type: ignore[union-attr]
            EventType.PACK_ASSEMBLED,
            source="pack_builder",
            entity_id=pack.pack_id,
            entity_type="sectioned_pack",
            payload={
                "intent": pack.intent,
                "domain": pack.domain,
                # How ``domain`` resolves, beside it and never instead of it.
                DOMAIN_RESOLUTION_KEY: self._domain_resolution_record(pack.domain),
                "agent_id": pack.agent_id,
                "session_id": pack.session_id,
                # Symmetric with the flat payload (see _emit_telemetry).
                "run_id": pack.run_id,
                "intent_family": pack.intent_family,
                "project": self._project,
                "section_count": len(pack.sections),
                "graph_axis_state": graph_axis_state,
                **self._seed_namespaces_payload(),
                "total_items": pack.total_items,
                # All sections share one build, so one timing: see
                # ``_emit_telemetry``'s ``duration_ms`` note for what it
                # measures. ``0`` only when the request named no sections.
                "duration_ms": (
                    pack.sections[0].retrieval_report.duration_ms
                    if pack.sections
                    else 0
                ),
                # Per-item content hashes (issue #258), flattened across
                # sections. Symmetric with the flat pack payload so the
                # served-set reader consults one field for both pack kinds.
                "injected_item_hashes": {
                    item.item_id: content_hash(item.excerpt or "")
                    for section in pack.sections
                    for item in section.items
                },
                "sections": self._section_rows(pack.sections),
                # The per-item rows the learning join reads (#958), one per
                # served item across every section: see
                # :meth:`_sectioned_injected_item_rows` for the order, the
                # section-local ``rank`` and the ``section`` key. No
                # ``injected_item_ids`` rides beside it, deliberately (that
                # list gates ``analyze_effectiveness``'s noise pass).
                "injected_items": self._sectioned_injected_item_rows(pack.sections),
                "advisory_ids": [a.advisory_id for a in pack.advisories],
                "advisories_matched": (
                    len(pack.advisories)
                    if advisories_matched is None
                    else advisories_matched
                ),
                # Which of the served advisories rode the explore slot
                # (#502). Emitted unconditionally, so "exploration is
                # running and found nothing to explore" is
                # distinguishable from a build that has no slot at all.
                "advisories_explored": list(advisories_explored or []),
                "advisories_filtered_legacy": (
                    0
                    if advisories_filtered_legacy is None
                    else advisories_filtered_legacy
                ),
                "reranker": self._reranker.name if self._reranker else None,
                "semantic_dedup_enabled": self._semantic_dedup is not None,
                "semantic_dedup_rejected": semantic_dedup_rejected_count,
                "content_floor": content_floor or {},
                "withholding": withholding or {},
                "strategy_failures": [
                    sf.to_audit_event_payload() for sf in (strategy_failures or [])
                ],
                "malformed_row_skips": dict(malformed_row_skips or {}),
                "meta_filtered_count": meta_filtered_count,
                "retrieval_phase": retrieval_phase,
                "refresh": refresh,
                "class_prior": class_prior,
                "parent_verdict_degraded": parent_verdict_degraded,
                # Only when the boost was on: an off build adds no key.
                **({"authority_rank": authority_rank} if authority_rank else {}),
                # Only when the cutoff is not off: an off build adds no key.
                **(
                    {"relevance_cutoff": relevance_cutoff}
                    if relevance_cutoff is not None
                    else {}
                ),
                **({"feedback_prior": feedback_prior} if feedback_prior else {}),
                # Only when the nearby section rendered (trellis.retrieve.nearby).
                **({NEARBY_KEY: nearby} if nearby else {}),
                **holdout,
                VARIANTS_KEY: active_variants(
                    holdout_rate=self._holdout_rate,
                    held_out=withheld_from is not None,
                ),
                **token_budget_fields,
            },
        )

    def _domain_resolution_record(self, domain: str | None) -> dict[str, Any] | None:
        """The ``domain_resolution`` record for ``domain``, or ``None``.

        ``None`` when the request named no domain, no resolver was wired, or
        the resolver raised: it is telemetry and must never fail the pack.
        """
        if domain is None or self._domain_resolver is None:
            return None
        try:
            return self._domain_resolver(domain)
        except Exception:  # advisory; never fail a pack
            logger.warning("pack_domain_resolution_failed", exc_info=True)
            return None

    @staticmethod
    def _section_rows(sections: Iterable[PackSection]) -> list[dict[str, Any]]:
        """Per-section ``PACK_ASSEMBLED`` rows: name, count and item ids."""
        return [
            {
                "name": s.name,
                "items_count": len(s.items),
                "item_ids": [i.item_id for i in s.items],
                "injected_advisory_ids": [
                    list(i.injected_advisory_ids) for i in s.items
                ],
            }
            for s in sections
        ]

    def _attach_quality_report(self, pack: Pack) -> None:
        """Run the optional evaluator and attach its report to the pack.

        Fail-soft: exceptions are logged and swallowed. An evaluator must
        never block pack assembly. When the evaluator returns ``None`` the
        pack is left untouched — consumers decide per-pack whether to score.

        When an ``event_log`` is configured and the evaluator returned a
        report, a :attr:`~EventType.PACK_QUALITY_SCORED` event is emitted
        with ``pack_id`` as the join key to ``PACK_ASSEMBLED`` and
        ``FEEDBACK_RECORDED``.
        """
        if self._evaluator is None:
            return
        try:
            report = self._evaluator(pack)
        except Exception:
            # GRACEFUL-DEGRADATION: assembly-time evaluation is a
            # diagnostics hook, not part of the retrieval contract. A
            # broken evaluator must not prevent the agent from receiving
            # a pack. The exception is logged in full and the pack is
            # returned without a quality report.
            logger.exception("pack_evaluator_failed", pack_id=pack.pack_id)
            return
        if report is None:
            return
        pack.metadata["quality_report"] = report.model_dump(mode="json")
        logger.debug(
            "pack_quality_attached",
            pack_id=pack.pack_id,
            weighted_score=report.weighted_score,
            profile=report.profile_name,
        )
        if self._event_log is not None:
            try:
                self._event_log.emit(
                    EventType.PACK_QUALITY_SCORED,
                    source="pack_builder",
                    entity_id=pack.pack_id,
                    entity_type="pack",
                    payload={
                        "pack_id": pack.pack_id,
                        "intent": pack.intent,
                        "domain": pack.domain,
                        "agent_id": pack.agent_id,
                        "session_id": pack.session_id,
                        "scenario_name": report.scenario_name,
                        "profile_name": report.profile_name,
                        "dimensions": report.dimensions,
                        "weighted_score": report.weighted_score,
                        "missing_coverage_count": len(report.missing_coverage),
                        "findings_count": len(report.findings),
                    },
                )
            except Exception:
                # GRACEFUL-DEGRADATION: a failed telemetry emit must not
                # invalidate a successfully assembled pack. The pack
                # itself is already attached to ``pack.metadata``; the
                # event is best-effort observability and is logged on
                # failure so an operator can investigate.
                logger.exception("pack_quality_event_emit_failed", pack_id=pack.pack_id)

    def _emit_telemetry(
        self,
        pack: Pack,
        *,
        strategy_failures: list[StrategyFailure] | None = None,
        malformed_row_skips: dict[str, int] | None = None,
        seed_entity_ids: list[str] | None = None,
        graph_axis_state: str,
        meta_filtered_count: int = 0,
        content_floor: dict[str, Any] | None = None,
        disclosure: dict[str, Any] | None = None,
        parent_concentration: dict[str, Any] | None = None,
        withholding: dict[str, Any] | None = None,
        index_mode: bool = False,
        advisories_matched: int | None = None,
        advisories_explored: list[str] | None = None,
        advisories_filtered_legacy: int | None = None,
        class_prior: dict[str, Any],
        authority_rank: dict[str, Any] | None = None,
        relevance_cutoff: dict[str, Any] | None = None,
        feedback_prior: dict[str, Any] | None = None,
        nearby: dict[str, Any] | None = None,
        withheld_from: Pack | None = None,
        retrieval_phase: str | None = None,
        refresh: bool = False,
        parent_verdict_degraded: bool = False,
        pointer_content_hashes: Mapping[str, str] | None = None,
    ) -> None:
        """Emit a ContextRetrievalEvent for observability.

        ``pointer_content_hashes`` maps each item served as a disclosure
        pointer to the hash of the excerpt the pointer replaced, and that is
        what ``injected_item_hashes`` records for it (#1426): the hash session
        dedup compares a later candidate against, whatever form the item was
        served in. Every other item's entry hashes its served excerpt.

        ``holdout`` and ``holdout_rate`` ride every row: whether the
        pack-effect holdout withheld this pack, and the rate in force
        (:mod:`trellis.core.pack_holdout`), so a row from a build without
        the flag reads apart from a served one. ``pack`` is what the caller
        received, so a withheld row's standard keys describe an empty pack
        and ``injected_items`` is empty: no reader counts a withheld item
        as served. ``withheld_from``, the pack as built, is recorded under
        ``holdout_items`` (rows shaped like ``injected_items``) and
        ``holdout_advisory_ids``.

        ``strategy_failures`` (C2 Phase 4) records each strategy that
        raised during this build but did not block assembly because a
        sibling strategy succeeded. Empty list when all strategies
        succeeded — kept in the payload for schema consistency so
        downstream consumers can ``payload.get("strategy_failures", [])``
        without a key check.

        ``meta_filtered_count`` (Item 6 Phase 2) records how many graph
        nodes were dropped by the default meta-Activity filter. ``0``
        when the build had no candidates of that shape, or was called with
        ``include_meta=True`` — **or, since #375/#436, when the candidates
        never arrived.** The recorder now mints its ``Activity``
        ``node_role="structural"`` and ``GraphSearch`` drops structural
        rows inside the strategy, before the candidate slice, so a
        post-#436 meta-Activity is suppressed without ever reaching this
        gate. Read the field as "rows that reached ``PackBuilder`` and were
        dropped here", never as "meta-Activities suppressed"; the same
        caveat applies to ``rejected_items[].reason == "meta_activity_filter"``
        and to the ``withholding`` summary computed from it. See
        :mod:`trellis.retrieve.withholding` for the boundary and why it was
        left where it is.

        ``content_floor`` carries the substance-floor decision summary
        (mode, threshold, and the item ids penalised or excluded) so a
        demoted item is attributable in telemetry rather than just
        appearing lower in the ranking. Per-item detail also rides
        ``injected_items[].score_breakdown``.

        ``disclosure`` carries the graduated-disclosure summary (mode,
        body-item cut, the ids demoted to pointers, and the pack's excerpt
        cost either side of the pass) so the saving is attributable per
        pack. A demoted item is still a served item: it keeps its id, its
        rank and its row in ``injected_items[]``, and its
        ``estimated_tokens`` is the pointer's cost, not the withheld
        body's.

        ``parent_concentration`` (B2) records how many servings this pack
        drew from repeat source documents — the quantity a chunk rollup
        would have merged away. Measurement only: production numbers
        refused the rollup (see
        :mod:`trellis.retrieve.concentration`), and this field is what
        lets that refusal be re-checked at a larger ``n`` instead of being
        re-derived by string-matching ``item_id``.

        ``withholding`` (#404) records what this build removed and did not
        serve, grouped by reason, with the withheld ids. Emitted **even
        when nothing was withheld**, so a consumer can tell "the summary
        ran and found nothing" from "the summary never ran" — the same
        posture ``content_floor`` takes. Unlike the rendered pack note it
        carries the ids: the event log is a different access path with a
        different audience.

        ``class_prior`` (:func:`trellis.retrieve.class_prior.class_prior_telemetry`)
        is the ``{mode, forms, axes}`` configuration the class-prior gate
        ran with for this build — a required kwarg, never defaulted, so a
        caller cannot forget it; emitted even when ``mode == "off"``, the
        same posture ``withholding`` takes above, so a reader can tell the
        gate was off from the gate never having run at all.

        ``index_mode`` (#305) marks a pack assembled for the one-line-per-
        item index rendering. Additive — consumers ``payload.get(...)``
        with a ``False`` default. When set, ``budget_trace`` /
        ``token_total_estimated`` reflect index-line charges (what was
        actually served) while ``injected_items[].estimated_tokens``
        stays the excerpt read cost.

        ``advisories_matched`` (#392) is how many advisories matched the
        pack's scope *before* ``_ADVISORY_MAX_COUNT`` cut them, so an
        operator can see that a cap bound without inferring it from which
        build was deployed. Equal to ``len(advisory_ids)`` whenever the
        cap did not bind.

        ``advisories_filtered_legacy`` (decision-ledger D-4, option B) is how
        many matching advisories were withheld for predating the #394
        generator repair — rows ``_is_legacy_advisory`` identifies by a
        missing ``evidence_confidence``, dropped before ranking/capping so
        one can never occupy an explore or cap slot. ``0`` when the
        ``TRELLIS_FILTER_LEGACY_ADVISORIES`` knob is off, since nothing is
        withheld in that case.

        ``duration_ms`` is wall-clock time for this build, from entry to
        the point the :class:`RetrievalReport` is constructed (strategy
        search through budget application). Health reporting had no
        latency signal before this: every build hard-coded ``0``.

        ``retrieval_phase`` (default ``None``) and ``refresh`` (default
        ``False``, always present) are passed as explicit kwargs, outside
        the swappable ``telemetry`` dict the holdout branch replaces, so
        they survive it unchanged — the same posture ``index_mode`` takes.
        ``retrieval_phase`` says when in the task this pack was fetched
        (unstated when ``None``); ``refresh`` records whether the caller
        bypassed session dedup for this call, so an unchanged re-serve is
        distinguishable from a dedup miss.

        ``parent_verdict_degraded`` (default ``False``) is ``True`` when a
        chunk's parent lookup at the collect seam
        (:class:`trellis.retrieve.parent_verdicts.ParentVerdictCache`)
        raised during this build — the chunk is still served, this is only
        the visible record that the parent-scoped archived/noise check
        could not run for at least one parent.

        ``graph_axis_state`` (#961) is ``"ran"``, ``"failed"``,
        ``"unseeded_fallback_off"`` or ``"absent"`` (#985): the same value the
        response's ``axes["graph"]`` carries, from the same
        :func:`~trellis.retrieve.strategies.resolve_graph_axis_state`, because
        an empty ``injected_items`` cannot tell a graph axis withheld for want
        of a seed from one that found nothing. A required kwarg, outside the
        swappable ``telemetry`` dict like ``retrieval_phase``, so a withheld
        (holdout) row carries it unchanged: the state describes the build,
        not the pack the caller received. Additive; readers ``.get`` it.

        ``seed_entity_ids`` is the graph axis's resolved seed set for this
        build, read off the graph items that passed the collect gates and
        recorded whether or not one of them survived the budget into the
        pack: the learning loop attaches a promoted precedent to *the
        entities the pack was seeded from*, and an item served from another
        axis (a document) is exactly the case where no graph item need have
        made the cut. ``[]`` — always present — means the axis ran the recency
        window, was withheld unseeded (#961) or no graph strategy ran; no seed
        is ever invented. Only the flat payload carries it: the sectioned
        payload has no per-item rows for the learning join to read, so a seed
        there would be inert.
        """
        report = pack.retrieval_report
        pointer_hashes = pointer_content_hashes or {}
        token_budget_fields = self._build_token_budget_payload(
            pack.budget.max_tokens,
            # The validator's second pass must count the same text the
            # primary count charged, or its drift delta measures the two
            # renderings against each other instead of the two counters.
            excerpts=(
                (lambda: [self._index_line_text(item) for item in pack.items])
                if index_mode
                else (lambda: [item.excerpt for item in pack.items])
            ),
            per_item_estimates=[
                b.item_tokens for b in report.budget_trace if b.included
            ],
        )
        holdout: dict[str, Any] = {
            HOLDOUT_KEY: withheld_from is not None,
            HOLDOUT_RATE_KEY: self._holdout_rate,
        }
        if withheld_from is not None:
            holdout[HOLDOUT_ITEMS_KEY] = self._injected_item_rows(withheld_from.items)
            holdout[HOLDOUT_ADVISORY_IDS_KEY] = [
                a.advisory_id for a in withheld_from.advisories
            ]
        self._event_log.emit(  # type: ignore[union-attr]
            EventType.PACK_ASSEMBLED,
            source="pack_builder",
            entity_id=pack.pack_id,
            entity_type="pack",
            payload={
                "intent": pack.intent,
                "domain": pack.domain,
                # How ``domain`` resolves, beside it and never instead of it.
                DOMAIN_RESOLUTION_KEY: self._domain_resolution_record(pack.domain),
                "agent_id": pack.agent_id,
                "session_id": pack.session_id,
                # Request-scoped attribution for the learning join. Both
                # follow the ``domain`` idiom above: the key is always
                # present, its value is ``None`` when unknown.
                "run_id": pack.run_id,
                "intent_family": pack.intent_family,
                "project": self._project,
                "items_count": len(pack.items),
                "injected_item_ids": [item.item_id for item in pack.items],
                # Per-item content hashes (issue #258): lets a later build in
                # the same session re-serve an item whose content changed
                # since it was served. Additive — thin/older events without
                # this field fall back to id-only suppression in the reader.
                # A pointer's entry is its underlying content's hash (#1426).
                "injected_item_hashes": {
                    item.item_id: pointer_hashes.get(item.item_id)
                    or content_hash(item.excerpt or "")
                    for item in pack.items
                },
                "injected_items": self._injected_item_rows(pack.items),
                "seed_entity_ids": list(seed_entity_ids or []),
                "graph_axis_state": graph_axis_state,
                **self._seed_namespaces_payload(),
                "strategies_used": report.strategies_used,
                "candidates_found": report.candidates_found,
                "duration_ms": report.duration_ms,
                "budget_max_items": pack.budget.max_items,
                "budget_max_tokens": pack.budget.max_tokens,
                "rejected_items": [
                    {
                        "item_id": r.item_id,
                        "item_type": r.item_type,
                        "relevance_score": r.relevance_score,
                        "reason": r.reason,
                        "strategy_source": r.strategy_source,
                        "estimated_tokens": r.estimated_tokens,
                        # Only when the candidate carried native scores.
                        **(
                            {"native_scores": r.native_scores}
                            if r.native_scores is not None
                            else {}
                        ),
                    }
                    for r in report.rejected_items
                ],
                "content_floor": content_floor or {},
                "disclosure": disclosure or {},
                "parent_concentration": parent_concentration or {},
                "withholding": withholding or {},
                "budget_trace": [
                    {
                        "item_id": b.item_id,
                        "item_tokens": b.item_tokens,
                        "running_total": b.running_total,
                        "included": b.included,
                        # Only when the step was re-priced; absent reads as
                        # "item_tokens is the walk's charge" (see BudgetStep).
                        **(
                            {"walk_tokens": b.walk_tokens}
                            if b.walk_tokens is not None
                            else {}
                        ),
                        # Only on a step a post-walk gate withheld (#1426).
                        **({"withheld": b.withheld} if b.withheld else {}),
                    }
                    for b in report.budget_trace
                ],
                "advisory_ids": [a.advisory_id for a in pack.advisories],
                "advisories_matched": (
                    len(pack.advisories)
                    if advisories_matched is None
                    else advisories_matched
                ),
                # Which of the served advisories rode the explore slot
                # (#502). Emitted unconditionally, so "exploration is
                # running and found nothing to explore" is
                # distinguishable from a build that has no slot at all.
                "advisories_explored": list(advisories_explored or []),
                "advisories_filtered_legacy": (
                    0
                    if advisories_filtered_legacy is None
                    else advisories_filtered_legacy
                ),
                "reranker": self._reranker.name if self._reranker else None,
                "semantic_dedup_enabled": self._semantic_dedup is not None,
                "semantic_dedup_rejected": sum(
                    1 for r in report.rejected_items if r.reason == "semantic_dedup"
                ),
                "strategy_failures": [
                    sf.to_audit_event_payload() for sf in (strategy_failures or [])
                ],
                "malformed_row_skips": dict(malformed_row_skips or {}),
                "meta_filtered_count": meta_filtered_count,
                "index_mode": index_mode,
                "retrieval_phase": retrieval_phase,
                "refresh": refresh,
                "class_prior": class_prior,
                "parent_verdict_degraded": parent_verdict_degraded,
                # Only when the boost was on: an off build adds no key.
                **({"authority_rank": authority_rank} if authority_rank else {}),
                # Only when the cutoff is not off: an off build adds no key.
                **(
                    {"relevance_cutoff": relevance_cutoff}
                    if relevance_cutoff is not None
                    else {}
                ),
                **({"feedback_prior": feedback_prior} if feedback_prior else {}),
                # Only when the nearby section rendered (trellis.retrieve.nearby).
                **({NEARBY_KEY: nearby} if nearby else {}),
                **holdout,
                VARIANTS_KEY: active_variants(
                    holdout_rate=self._holdout_rate,
                    held_out=withheld_from is not None,
                ),
                **token_budget_fields,
            },
        )

    @staticmethod
    def _injected_item_rows(items: Iterable[PackItem]) -> list[dict[str, Any]]:
        """Per-item ``PACK_ASSEMBLED`` rows, the shape the learning join reads."""
        return [
            {
                "item_id": item.item_id,
                "item_type": item.item_type,
                "rank": item.rank,
                "selection_reason": item.selection_reason,
                "score_breakdown": item.score_breakdown,
                "estimated_tokens": item.estimated_tokens,
                "strategy_source": item.strategy_source,
                "injected_advisory_ids": list(item.injected_advisory_ids),
                # title / category / domain_system for the learning
                # join — see :func:`_item_attribution`.
                **_item_attribution(item),
            }
            for item in items
        ]

    @classmethod
    def _sectioned_injected_item_rows(
        cls, sections: Iterable[PackSection]
    ) -> list[dict[str, Any]]:
        """``injected_items[]`` for a sectioned pack: the flat row plus ``section``.

        Each row is exactly what :meth:`_injected_item_rows` builds, so every
        reader of the flat list reads this one unchanged, and carries the name
        of the section that served it under ``section``.

        **Order:** sections in the order the request named them, and within a
        section the order the section served its items. **Rank:** ``rank``
        is the item's 1-based position *within its section*, because each
        section is ranked and budgeted on its own (a pack with three sections
        has three rank-1 rows). Read it with ``section``; it is not a
        pack-wide position and nothing here invents one. **Identity:**
        ``item_id`` is unique across the pack, so ``(pack_id, item_id)``
        keys a serving exactly as it does on a flat pack. Cross-section
        dedup in :meth:`build_sectioned` already leaves an item in one
        section only; the first-wins dedupe here makes the invariant
        structural rather than a property of that loop, because a repeated
        row would join as a repeated judgement (``unhelpful_count=2`` from
        one citation) and pass the demotion gate's repeat-citation floor.
        """
        rows: list[dict[str, Any]] = []
        seen: set[str] = set()
        for section in sections:
            for row in cls._injected_item_rows(section.items):
                if row["item_id"] in seen:
                    continue
                seen.add(row["item_id"])
                rows.append({**row, "section": section.name})
        return rows

    def _build_token_budget_payload(
        self,
        max_tokens: int,
        *,
        excerpts: Callable[[], list[str]],
        per_item_estimates: list[int],
    ) -> dict[str, Any]:
        """Token-budget telemetry fields shared across flat/sectioned packs.

        Exposes the counter identity, the margin, the effective budget,
        and the pack's total estimated tokens. When a ``token_budget_validator``
        is configured, runs a second-pass count and adds the real total
        plus the delta (absolute + percent) so downstream analysis can
        track estimator drift — directly addressing the "no post-hoc
        validation" half of Gap 3.1.

        ``excerpts`` is passed as a thunk so callers don't materialize a
        potentially-large list on the pack-assembly hot path when no
        validator is configured (the default case).
        """
        payload: dict[str, Any] = {
            "token_counter": self._token_counter.name,
            "token_budget_safety_margin": self._token_budget_safety_margin,
            "token_budget_effective": self._effective_token_budget(max_tokens),
            "token_total_estimated": sum(per_item_estimates),
        }
        if self._token_budget_validator is not None:
            try:
                validated_per_item = [
                    self._token_budget_validator.count(text) for text in excerpts()
                ]
                validated_total = sum(validated_per_item)
                payload["token_counter_validator"] = self._token_budget_validator.name
                payload["token_total_validated"] = validated_total
                delta = validated_total - payload["token_total_estimated"]
                payload["token_count_delta"] = delta
                payload["token_count_delta_pct"] = (
                    delta / payload["token_total_estimated"]
                    if payload["token_total_estimated"] > 0
                    else 0.0
                )
                if validated_total > max_tokens:
                    logger.warning(
                        "token_budget_overrun_detected",
                        validator=self._token_budget_validator.name,
                        validated_total=validated_total,
                        budget_max_tokens=max_tokens,
                        delta=delta,
                    )
            except Exception:
                # GRACEFUL-DEGRADATION: the validator is an optional
                # second-pass tokenizer used for telemetry drift
                # detection. A failed validator should not block pack
                # delivery — the primary tokenizer already produced an
                # estimate and the pack is already assembled.
                logger.exception("token_budget_validator_failed")
        return payload

    def _recently_served(
        self,
        session_id: str,
        *,
        window_minutes: int = DEFAULT_SESSION_DEDUP_WINDOW_MINUTES,
    ) -> _ServedSet:
        """Return the served-set for this session within the bounded window.

        Reads ``PACK_ASSEMBLED`` events for ``session_id`` and aggregates
        the item_ids they served — ``injected_item_ids`` (flat packs) and
        section ``item_ids`` (sectioned packs) — plus any per-item
        ``injected_item_hashes`` recorded (issue #258). See
        :class:`_ServedSet` for how the two feed the suppression rule.

        The scan is bounded on both axes documented at module scope:

        * **time** — only events newer than ``window_minutes`` (SQL
          ``since``);
        * **count** — at most :data:`DEFAULT_SESSION_DEDUP_EVENT_LIMIT`
          events. The ``session_id`` predicate is pushed SQL-side via
          ``payload_filters`` so that cap counts only this session's own
          packs (a neighbouring session cannot crowd the window), and
          ``order="desc"`` fetches newest-first so hitting the cap drops
          the oldest packs, never the recent end.

        Returns an empty served-set when no event log is configured or
        nothing matches — the caller treats this as "no dedup applied".
        """
        if self._event_log is None:
            return _ServedSet(ids=frozenset(), hashes={})
        try:
            since = datetime.now(UTC) - timedelta(minutes=window_minutes)
            events = self._event_log.get_events(
                event_type=EventType.PACK_ASSEMBLED,
                since=since,
                limit=DEFAULT_SESSION_DEDUP_EVENT_LIMIT,
                order="desc",
                payload_filters={"session_id": session_id},
            )
        except Exception:
            # GRACEFUL-DEGRADATION: session dedup is a duplicate-
            # suppression optimization. A failed event-log query means
            # the agent may receive a previously-served item again,
            # which is undesirable but not incorrect. Raising here would
            # turn a transient observability outage into a hard
            # retrieval failure.
            logger.exception("session_dedup_event_query_failed")
            return _ServedSet(ids=frozenset(), hashes={})

        ids: set[str] = set()
        hashes: dict[str, set[str]] = {}
        body_hashes: dict[str, set[str]] = {}
        for event in events:
            payload = event.payload or {}
            # Defense-in-depth: ``payload_filters`` already scopes the query
            # to this session SQL-side, but keep the guard so a backend that
            # ignored the predicate cannot leak another session's items.
            if payload.get("session_id") != session_id:
                continue
            # Item ids served — flat packs and sectioned packs.
            for iid in payload.get("injected_item_ids", []) or []:
                ids.add(iid)
            for section in payload.get("sections", []) or []:
                for iid in section.get("item_ids", []) or []:
                    ids.add(iid)
            # Per-item content hashes (issue #258). Absent on thin/older
            # events — those ids stay hash-less and suppress by id alone.
            # The form each was served in (#1426) comes from the same
            # payload's disclosure block; a row without one served bodies.
            pointer_ids = _served_pointer_ids(payload)
            for iid, chash in (payload.get("injected_item_hashes") or {}).items():
                ids.add(iid)
                if chash:
                    hashes.setdefault(iid, set()).add(chash)
                    if iid not in pointer_ids:
                        body_hashes.setdefault(iid, set()).add(chash)
        return _ServedSet(ids=frozenset(ids), hashes=hashes, body_hashes=body_hashes)

    @staticmethod
    def _is_suppressed(item: PackItem, served: _ServedSet) -> bool:
        """Return ``True`` when ``item`` should be dropped by session dedup.

        The content-hash re-serve rule (issue #258):

        * ``item_id`` never served in the window → keep (not suppressed).
        * ``item_id`` served but with no known content hash (only thin /
          pre-hashing events) → suppress by id, the historical behavior.
        * ``item_id`` served *with* known hashes → suppress only when the
          candidate's current content matches one already served with a
          body; a hash miss means the content changed since serving →
          re-serve.
        * a match served only as a disclosure pointer (#1426) → keep here;
          :meth:`_is_pointer_repeat` withholds it after disclosure if it
          would be a pointer again, so it returns at most once, with a body.
        """
        if item.item_id not in served.ids:
            return False
        known = served.hashes.get(item.item_id)
        if not known:
            # No content knowledge for this id (thin events only): treat a
            # missing hash as "unchanged" and suppress, exactly as before
            # content hashing existed. Never a KeyError.
            return True
        return content_hash(item.excerpt or "") in served.body_hashes.get(
            item.item_id, ()
        )

    @classmethod
    def _pointer_repeat_ids(
        cls,
        selected: list[PackItem],
        disclosure_result: DisclosureResult,
        served: _ServedSet | None,
    ) -> frozenset[str]:
        """Ids disclosure made pointers that the session already had as one.

        ``selected`` is the item set disclosure ran on, so each id's
        pre-disclosure excerpt is the one hashed. Empty without a served-set
        (no ``session_id``, ``refresh=True``, or no event log).
        """
        if served is None or not disclosure_result.pointer_item_ids:
            return frozenset()
        by_id = {item.item_id: item for item in selected}
        return frozenset(
            iid
            for iid in disclosure_result.pointer_item_ids
            if cls._is_pointer_repeat(by_id[iid], served)
        )

    @staticmethod
    def _is_pointer_repeat(item: PackItem, served: _ServedSet) -> bool:
        """Whether ``item`` is unchanged and was served only as a pointer.

        ``item`` is the candidate *before* disclosure rewrote its excerpt.
        Asked only of items disclosure is about to serve as pointers: such an
        item has had its pointer, and serving another buys the caller nothing
        (#1426). An item :meth:`_is_suppressed` suppressed never gets here.
        """
        chash = content_hash(item.excerpt or "")
        return chash in served.hashes.get(
            item.item_id, ()
        ) and chash not in served.body_hashes.get(item.item_id, ())

    # Advisories below this confidence are suppressed from delivery
    _ADVISORY_MIN_CONFIDENCE = 0.1

    #: At most this many advisories ride a pack. See
    #: :meth:`_select_advisories` for the measurement behind the number.
    _ADVISORY_MAX_COUNT = 5

    #: How many of :attr:`_ADVISORY_MAX_COUNT` are reserved for advisories
    #: the fitness loop can no longer reach (#502). Reserved *within* the
    #: cap, never added to it, so #392's measured token budget is
    #: unchanged: five advisories still ride the pack.
    _ADVISORY_EXPLORE_SLOTS = 1

    #: An advisory whose fitness stamp is older than this (or absent) can
    #: no longer be re-scored, so it is eligible for the explore slot.
    #: Matches ``run_advisory_fitness_loop``'s default 30-day event
    #: window: presentations outside that window are invisible to the
    #: loop, so a row withheld for longer can never reach
    #: ``min_presentations`` no matter how long it waits.
    _ADVISORY_EXPLORE_STALE_DAYS = 30

    def _get_matching_advisories(self, domain: str | None) -> list[Any]:
        """Retrieve advisories matching the pack's domain scope.

        Only advisories with confidence >= ``_ADVISORY_MIN_CONFIDENCE``
        are surfaced.  This ensures the fitness loop can suppress weak
        advisories by lowering their confidence below threshold.

        This is the *match*, not the delivery set — it is deliberately
        uncapped, so :meth:`_select_advisories` can report how many
        findings a pack's cap held back. Callers assembling a pack want
        that method, not this one.
        """
        if self._advisory_store is None:
            return []
        try:
            all_advisories = self._advisory_store.list(
                min_confidence=self._ADVISORY_MIN_CONFIDENCE,
            )
            return [a for a in all_advisories if a.scope in {"global", domain}]
        except Exception:
            # GRACEFUL-DEGRADATION: advisories are auxiliary guidance
            # attached to packs, not core retrieval payload. A failed
            # advisory store query must not block the primary pack from
            # being delivered; the agent gets the pack without
            # advisories and the failure is logged for follow-up.
            logger.exception("advisory_retrieval_failed")
            return []

    def _select_advisories(
        self, domain: str | None
    ) -> tuple[list[Any], int, list[str], int]:
        """Rank the matching advisories and cut them to the delivery cap.

        Returns ``(served, matched, explored, filtered_legacy)`` — the
        advisories that ride the pack, how many matched before the cap, the
        ids among the served that took the explore slot, and how many
        pre-#394 rows (decision-ledger D-4, option B) were withheld by
        :data:`FILTER_LEGACY_ADVISORIES_ENV` before ranking. The first two
        make the cap's effect a property of the served record
        (``PACK_ASSEMBLED.payload["advisories_matched"]``) rather than an
        inference about which build was deployed; the third does the same
        for the slot, and the fourth for the legacy filter — a withheld
        legacy row has no ``RejectedItem`` to carry it (that schema is
        ``PackItem``-only), so a counter in telemetry is the record.
        Filtered *before* ranking and the cap, so a legacy row can never
        occupy a slot a post-repair finding would have won.

        **The cap is self-reinforcing without a reserved slot** (#502).
        Selection reads ``confidence``; ``confidence`` is only ever moved
        by ``run_advisory_fitness_loop``; and that loop scores an advisory
        only after ``min_presentations`` presentations, counted from
        ``PACK_ASSEMBLED.advisory_ids`` — the *served* set. So an advisory
        below the cut is never served, therefore never presented,
        therefore never scored, therefore never moves, therefore stays
        below the cut. #392 made that permanent rather than merely likely:
        the total ordering it added to stop a coin flip means the same
        rows win every time, and on 2026-09-21 the reference deployment's
        cut landed on a **three-way tie at 0.442** across ranks 4-6, so
        rank 6 was withheld forever on ``advisory_id`` ordering alone.

        **Re-measured 2026-09-23: ties stay dense around the cut, but
        which side they fall on moves — nightly, and sometimes within
        the hour.** At 03:22 UTC the cut again straddled a three-way tie,
        at 0.559 across ranks 4-6. The 03:30 ``curate-nightly`` pass
        re-scored the store and twelve minutes later the geometry had
        changed: ranks 2-4 tie at 0.651 and ranks 5-7 tie at 0.648, so
        the cut now falls **between** two ties rather than inside one and
        no row is withheld on ``advisory_id`` alone this hour. Do not
        read either snapshot as the shape of this store. What is stable
        across all three readings is that the cut sits inside a band a
        few thousandths wide — so a tie straddling it is one re-score
        away at any time, which is what makes the total order
        load-bearing rather than defensive.

        One slot is reserved *within* the cap, never added to it, so the
        token budget below is unchanged. The slot is **self-extinguishing**
        — a row leaves the explore pool as soon as the loop scores it —
        and needs no new state and no write on the read path.

        Why the slot holds one row rather than rotating: the loop needs
        ``min_presentations`` (3) presentations *inside its 30-day event
        window*, and when #615 landed on 2026-09-21 the reference
        deployment assembled ~3.2 packs/day (~96 per window).
        Round-robin over the 63 rows withheld then yields ~1.5
        presentations each per window — below the threshold, forever, so
        the slot would be decorative. Holding it until the row is scored
        costs 3 packs per row and cycles that pool in ~59 days.

        **Re-measured 2026-09-23 — two days later — and it does not hold
        today.** Both of its inputs were wrong, in the same direction.

        ~3.2/day was an *all-time* average and still is (250 packs over
        the 79 days from 2026-07-07, 3.16/day), but assembly is bursty:
        the trailing 30 days run 7.50/day, the trailing 14 run 11.86 and
        the trailing 7 run 3.71 — a 3.2x swing between adjacent weeks.

        And the withheld pool is **68 rows**, not the 63-and-rising the
        paragraph assumed. The cap selects from the *matching* set, and
        :meth:`_get_matching_advisories` floors that at
        ``_ADVISORY_MIN_CONFIDENCE`` as well as filtering on scope; the
        fitness loop has since driven 59 of the store's 132 rows under
        that floor, leaving 73 matching and 68 withheld. **Counting the
        withheld pool by scope alone over-states it by ~1.8x** — which
        is how this paragraph came to be re-derived wrong once already
        before being written down.

        Round-robin over 68 rows therefore needs only **6.8 packs/day**
        to reach ``min_presentations``, and both recent rates clear it:
        7.50/day gives 3.31 presentations per row per window, 11.86/day
        gives 5.23. So a rotating slot would **not** be decorative on
        this deployment today. Holding one row is now a choice about
        which row is worth the presentations rather than the only
        arrangement that reaches the threshold at all — a live question,
        tracked on #503, and deliberately not changed here.

        **Why a cap at all, and why five** (#392). Nothing between the
        generator and the pack bounded this set. Three of the generator's
        five analyses key on an unbounded subject — ``ENTITY`` and
        ``ANTI_PATTERN`` on ``item_id``, ``QUERY`` on intent keywords — so
        the population grows with the corpus, not with the number of
        things worth saying. Measured on the reference deployment
        (2026-09-03): the store held **56** rows, **44** of which matched
        an undomained pack, and the flat path shipped all 44 through
        ``POST /api/v1/packs`` as full objects — **31,530 bytes ≈ 7,882
        tokens per response**. Rendered as markdown they are **7,181
        chars ≈ 1,795 tokens** against a default ``max_tokens`` of 2,000:
        ~90% of a default pack, for a block that is auxiliary guidance.

        Five is chosen against three numbers, not taste:

        * **Cost.** Post-#392 rendering, five advisories are ~191 tokens —
          **9.6%** of a default 2,000-token pack. Eight is 14.8% and ten
          is 18.4%; a fifth of the pack is not an affordable price for a
          hint block.
        * **Information.** Those 44 rows carried **3 distinct subjects**
          (the ``semantic`` / ``graph`` / ``keyword`` strategies) and 26
          distinct message strings that differ only in their numbers. All
          56 rows carried **7** distinct subjects. Five sat above the
          deliverable population of a healthy, deduplicated store and far
          below the failure mode.
        * **Ranking.** Confidence stopped separating almost immediately:
          rank 1 was 0.229 and ranks 2-16 were *all* 0.206. Past the top
          few the order carried no signal, so extra rows bought tokens
          and no information.

        **Two of those three have moved since, and in opposite
        directions** (re-measured 2026-09-23: **132** rows, **73** of
        them matching an undomained pack — the store has more than
        doubled while the *servable* population has grown by two thirds,
        because :meth:`_get_matching_advisories` floors on
        ``_ADVISORY_MIN_CONFIDENCE`` as well as filtering on scope: 56
        rows now sit under that floor, all 56 of them scored, and 3 more
        are scoped to a domain).

        *Cost* is untouched and cannot rot: per-advisory render cost is a
        property of the formatter, not of the store, so five is still
        ~191 tokens and ~9.6% of a default pack.

        *Information* has **inverted as an argument for five while
        confirming the argument for a cap.** The bullet above predicted
        that the three analyses keying on an unbounded subject would grow
        with the corpus and implied the bounded one would not; 20 days
        later, both halves held. ``approach`` is still exactly **3**
        distinct subjects across its 44 rows — the strategy triple,
        unchanged — while ``entity`` is 33 across 33, ``anti_pattern`` 33
        across 41 and ``query`` 14 across 14: **83 distinct subjects over
        132 rows**, up from 7 over 56.

        But the premise five rested on is gone. #392 chose five partly
        because the 44 rows it would have withheld carried 3 subjects and
        26 messages "that differ only in their numbers" — the cap was
        discarding near-duplicate phrasings. Today's **73 matching rows
        carry 73 distinct subjects and 73 distinct message strings, with
        no repeats at all**, because every ``approach`` row — the one
        analysis that produces duplicates — now sits under the
        confidence floor. So the cap withholds 68 *distinct findings*,
        not 68 restatements of five, and "five sits above the deliverable
        population of a healthy, deduplicated store" is no longer a
        description of this store.

        *Ranking* is **false as written**. Confidence separates across
        the whole cap window now: the top of the matching set runs 0.679,
        0.651 (x3), 0.648 (x3), 0.632, 0.596 (x2), over **36** distinct
        confidences within the matching set and 38 across the store. The
        big ties survive but have migrated *below the floor* — 40 rows at
        0.001 and 16 at 0.051, where no cap reaches them and no ordering
        rule is consulted. Ordering therefore carries real signal inside
        the cap today, so this bullet no longer supports five. It does
        not argue for a larger five either: the separation is a few
        thousandths per rank (see the tie discussion above), and Cost is
        the binding bound regardless.

        Net: the cap is still right and **five is now held up by Cost
        alone**. That is a thinner footing than #392 shipped with, and
        the open question it raises — which advisories are worth a pack's
        tokens once the servable population is 73 distinct findings wide
        rather than 3 — is tracked on #503, not answered here.

        The cut is therefore applied **at assembly**, not at render. The
        REST DTO is the surface actually bleeding tokens today, and
        ``pack.advisories`` is the one field both surfaces read — capping
        at render would leave REST uncapped and let the two disagree
        about what the pack contains.

        Ordering is made total on purpose. ``AdvisoryStore.list`` sorts by
        confidence descending only, and on 2026-09-03 15 live rows tied
        at 0.206 — a cap over that is a coin flip between runs. The
        tiebreak prefers the larger ``sample_size`` (more evidence behind
        the same confidence) and settles the remainder on
        ``advisory_id``, which is stable per finding since #394. That
        particular tie is gone (0 rows at 0.206 on 2026-09-23) and the
        need for the tiebreak is not: the cut still lands inside one, and
        the ties are now larger, just lower down.
        """
        matching = self._get_matching_advisories(domain)
        filtered_legacy = 0
        effective_filter = self._filter_legacy_advisories
        if effective_filter is None:
            effective_filter = _filter_legacy_advisories_enabled()
        if effective_filter:
            before = len(matching)
            matching = [a for a in matching if not self._is_legacy_advisory(a)]
            filtered_legacy = before - len(matching)
        matching.sort(key=self._advisory_rank)
        cap = self._ADVISORY_MAX_COUNT
        if len(matching) <= cap:
            return matching, len(matching), [], filtered_legacy

        slots = self._ADVISORY_EXPLORE_SLOTS
        exploit = matching[: cap - slots]
        tail = matching[cap - slots :]

        now = datetime.now(tz=UTC)
        explore = [a for a in tail if self._advisory_is_explorable(a, now=now)][:slots]

        served = [*exploit, *explore]
        # Backfill from the tail in rank order when the explore pool is
        # short. With an empty pool this restores the pre-#502 top-``cap``
        # exactly, so the slot costs nothing on a store whose advisories
        # are all being scored.
        if len(served) < cap:
            chosen = {a.advisory_id for a in served}
            for candidate in tail:
                if candidate.advisory_id in chosen:
                    continue
                served.append(candidate)
                chosen.add(candidate.advisory_id)
                if len(served) == cap:
                    break

        served.sort(key=self._advisory_rank)
        return served, len(matching), [a.advisory_id for a in explore], filtered_legacy

    @staticmethod
    def _advisory_rank(advisory: Any) -> tuple[float, int, str]:
        """Total order over advisories: confidence, evidence, then id."""
        return (
            -advisory.confidence,
            -advisory.evidence.sample_size,
            advisory.advisory_id,
        )

    @staticmethod
    def _is_legacy_advisory(advisory: Any) -> bool:
        """True for a row minted before the #394 generator repair.

        The repaired generator is the only writer that populates
        ``AdvisoryEvidence.evidence_confidence`` — every one of its five
        analysis methods sets it, four through the shared ``_evidence``
        helper and ``_scope_analysis`` directly. The field did not exist
        before #394, so a pre-repair row's stored JSON never carries it and
        it loads as ``None``. It can never become populated afterwards
        either: #394 also moved ``advisory_id`` from a fresh ULID per run to
        a hash stable per finding, so a legacy ULID id never collides with
        a regenerated one and ``AdvisoryStore.put_many`` can never replace
        it in place (decision-ledger D-4). Measured against the live store
        2026-10-10: exactly the 51 rows this predicate selects are also the
        51 whose ``advisory_id`` does not start with ``"adv-"`` — either
        discriminator alone is sufficient; this one is used because it is a
        field the schema already carries, not a string convention on an id.
        """
        return advisory.evidence.evidence_confidence is None

    @classmethod
    def _advisory_is_explorable(cls, advisory: Any, *, now: datetime) -> bool:
        """Is this advisory one the fitness loop can no longer reach?

        True when it has never been scored, or was last scored longer ago
        than the loop's event window. Both cases mean the same thing: the
        presentations it would need are either absent or have aged out, so
        its confidence is frozen wherever it happens to sit.

        Reading the *stamp* rather than ``fitness_scored_at is None`` is
        the load-bearing choice (#502). On a store that has run uncapped,
        every row carries a fresh stamp — on 2026-09-21 the reference
        deployment had **120 of 127** scored, and only **4** of the 63
        rows below the cap unscored — so an ``is None`` key selects
        almost nothing, drains to empty after one pass and never refills.
        Staleness refills on its own: a withheld row's stamp ages past
        the window, and a row the slot has served is re-scored and drops
        back out.

        Alone among the numbers in this module, that one has held:
        re-measured 2026-09-23 the store is **124 of 132** scored, and
        all **5** unscored rows in the matching set sit below the cap
        (the remaining 3 are domain-scoped and never matched an
        undomained pack). It is also the shape that
        makes the pool *refill* rather than drain — the count went up,
        not down, over the two days — so the ``is None`` reading would
        still be selecting from a pool of 5 against a withheld set of
        68.
        """
        stamp = getattr(advisory, "fitness_scored_at", None)
        if stamp is None:
            return True
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=UTC)
        return bool((now - stamp).days > cls._ADVISORY_EXPLORE_STALE_DAYS)

    def _blind_advisories_for_empty_pack(
        self, pack: _PackT, *, has_items: bool
    ) -> _PackT:
        """Drop advisories from a served, item-less pack while the holdout
        is live.

        R1 (#844): ``_withhold_flat``/``_withhold_sectioned`` always empty
        ``advisories`` on a withheld pack, so once a pack with no items can
        carry an advisory block, "no items, no advisories" becomes the one
        tell that separates a withheld empty pack from a merely empty one
        — exactly the asymmetry the holdout exists to hide. Applying the
        rule here, at assembly, keeps both ``PackBuilder.build`` and
        ``build_sectioned`` blind the same way and keeps
        ``PACK_ASSEMBLED.advisory_ids`` truthful: the ids reported are
        always the ones actually served.

        Call this only on the pack about to be returned, *after* the
        holdout draw has already copied a would-be-held-out pack apart
        (``withheld_from``) — that copy must keep the true matched
        advisories for the audit trail, never this blinded view.

        Inert at the default ``holdout_rate`` of 0, and inert whenever the
        pack has items — advisory selection does not depend on item count
        (:meth:`_select_advisories`), and that stays true here too.

        The nearby section (:mod:`trellis.retrieve.nearby`) is the same
        tell: a held-out pack never carries one, so an item-less served
        pack (session dedup can empty it) drops ``metadata["nearby"]`` here
        too, and the caller drops ``PACK_ASSEMBLED.nearby`` with it.
        """
        if self._holdout_rate <= 0 or has_items:
            return pack
        update: dict[str, Any] = {}
        if pack.advisories:
            update["advisories"] = []
        if NEARBY_KEY in pack.metadata:
            update["metadata"] = {
                k: v for k, v in pack.metadata.items() if k != NEARBY_KEY
            }
        return pack.model_copy(update=update) if update else pack

    @staticmethod
    def _attach_advisory_provenance(
        items: list[PackItem],
        advisories: list[Advisory],
    ) -> list[PackItem]:
        """Stamp ``injected_advisory_ids`` on items influenced by an advisory.

        Foundation for D1 (axis C semantic tightening): records which
        advisory (by ``advisory_id``) influenced each item's presence in
        the pack so downstream analyzers can join
        ``advisory_id -> outcome`` per-item instead of relying on the
        coarser domain-scope proxy.

        Influence rule (Unit C1): an advisory influences ``PackItem`` X
        when ``advisory.entity_id == X.item_id``. This covers the two
        item-scoped advisory categories — :attr:`AdvisoryCategory.ENTITY`
        and :attr:`AdvisoryCategory.ANTI_PATTERN` — which carry an
        ``entity_id`` field. The remaining categories (APPROACH, SCOPE,
        QUERY) are pack-scoped and stay on ``pack.advisories``; they
        deliberately do not stamp individual items.

        Multiple advisories can target the same item; the IDs are
        appended in the order ``advisories`` was iterated (typically
        descending confidence from the store). The list is left empty
        when no advisory matched — the default state preserves prior
        behavior for callers that don't ship advisories at all.
        """
        if not advisories or not items:
            return items

        # Build item_id -> [advisory_id] index.
        per_item: dict[str, list[str]] = {}
        for advisory in advisories:
            entity_id = advisory.entity_id
            if entity_id is None:
                # Pack-scoped advisory; no per-item stamping.
                continue
            per_item.setdefault(entity_id, []).append(advisory.advisory_id)

        if not per_item:
            return items

        annotated: list[PackItem] = []
        for item in items:
            advisory_ids = per_item.get(item.item_id)
            if not advisory_ids:
                annotated.append(item)
                continue
            # Preserve any IDs the strategy stamped pre-build; dedup
            # while keeping insertion order so the audit trail is stable.
            existing = list(item.injected_advisory_ids)
            for aid in advisory_ids:
                if aid not in existing:
                    existing.append(aid)
            annotated.append(
                item.model_copy(update={"injected_advisory_ids": existing})
            )
        return annotated

    @staticmethod
    def _is_structural(item: PackItem) -> bool:
        """Whether the item's metadata marks its graph row structural.

        Read off ``metadata["node_role"]``, which
        :class:`~trellis.retrieve.strategies.GraphSearch` stamps *after* the
        property spread precisely so a stored property cannot forge it
        (#433). Non-graph items carry no ``node_role`` and are never
        structural.
        """
        return (item.metadata or {}).get("node_role") == "structural"

    @staticmethod
    def _is_meta_activity(item: PackItem) -> bool:
        """Return ``True`` when this item is a Trellis-internal meta-Activity.

        Meta-Activities are recorded by
        :func:`trellis.meta.record_meta_analysis` and have two signatures:

        * ``metadata["node_type"]`` equals :data:`trellis.schemas.well_known.ACTIVITY`
          (GraphSearch stamps the raw node_type into metadata).
        * ``metadata["agent_id"]`` (the Activity's analyzer agent) starts with
          :data:`trellis.meta.agents.META_AGENT_PREFIX` (``trellis_meta_``).

        Both signals must be present — a user-authored Activity node with a
        non-synthetic ``agent_id`` is *not* a meta-Activity and stays in the
        pack. This is the post-strategy filter applied when
        ``include_meta=False`` (the default).
        """
        meta = item.metadata or {}
        node_type = meta.get("node_type")
        agent_id = meta.get("agent_id")
        if node_type != ACTIVITY:
            return False
        if not isinstance(agent_id, str):
            return False
        return agent_id.startswith(META_AGENT_PREFIX)

    @staticmethod
    def _apply_class_prior_pool(
        items: list[PackItem],
        *,
        config: ClassPriorConfig,
        parent_verdict_cache: ParentVerdictCache | None = None,
    ) -> tuple[list[PackItem], list[RejectedItem], dict[str, str]]:
        """Apply the class-level serving prior over the merged, de-superseded pool.

        Runs once per strategy represented in ``items`` rather than inside
        the per-strategy collection loop, because this gate must see the
        outcome of :func:`~trellis.retrieve.lifecycle.partition_superseded`:
        applying it earlier let a withheld successor un-supersede its own
        loser (the loser looked kept, from the loop's point of view, since
        nothing had rejected the successor yet).

        Each item is grouped by its own ``strategy_source``, which
        :meth:`_stamp_collecting_strategy` set in the collection loop
        (``config.mode != "off"`` is what makes it run). The strategy rides
        on the item, so it survives every ``model_copy`` between collection
        and here, and two copies of one ``item_id`` collected by different
        strategies are each judged under their own strategy's rule. It is
        deliberately not a side map keyed on ``id(item)``: a key outlives
        its object, so a map built before ``_promote_strategy_source``
        swapped the items for copies could answer for whichever object
        later reused the freed address. An item that arrives with no
        ``strategy_source`` (one that never passed through the collection
        loop) groups under ``""``, which is on no axis and so is never
        withheld.

        ``items`` itself is never mutated; ``config.mode == "off"`` returns
        it unchanged (same object, not a copy), matching
        :func:`~trellis.retrieve.class_prior.apply_class_prior`'s own
        off-is-a-no-op contract at the per-strategy level.

        The third return value, ``class_prior_forms``, maps the id of each
        item :func:`~trellis.retrieve.class_prior.apply_class_prior` rejected
        to its ``document_form`` — read here, from the source
        :class:`PackItem`, because :class:`RejectedItem` itself never
        carries one. It feeds
        :func:`~trellis.retrieve.withholding.summarize_withheld`'s
        ``class_prior_forms`` so the withholding note can name the form a
        withheld item belonged to, not just the ``class_prior`` reason
        code. Harmless to compute even when some of these ids are later
        excluded from ``summarize_withheld``'s own attribution (served
        anyway, or claimed by an earlier reason) — an unused entry is
        simply never read.

        ``parent_verdict_cache`` is the build's own cache. It backs the
        parent-form resolver ``apply_class_prior`` is handed, and only when
        ``config.scope`` is ``"parents_and_chunks"`` — under the default
        scope no resolver exists and the parents-only path is unchanged. The
        archived and noise gates have already put every chunk parent in the
        pool into that cache, so the chunk scope adds no document-store read
        for a chunk. Without a cache (a caller that has none), chunks have no
        resolvable parent and are served.
        """
        if config.mode == "off":
            return items, [], {}
        parent_form_of: ParentFormResolver | None = None
        if (
            config.scope == PARENTS_AND_CHUNKS_SCOPE
            and parent_verdict_cache is not None
        ):
            parent_form_of = partial(parent_document_form, cache=parent_verdict_cache)

        # ``order`` is the one ``id()`` key left, and is safe: it lives only
        # inside this call, ``items`` keeps every keyed object alive for all
        # of it, and ``apply_class_prior`` returns the objects it was given.
        order = {id(item): idx for idx, item in enumerate(items)}
        groups: dict[str, list[PackItem]] = {}
        for item in items:
            groups.setdefault(item.strategy_source or "", []).append(item)
        kept: list[PackItem] = []
        rejected: list[RejectedItem] = []
        class_prior_forms: dict[str, str] = {}
        for name, group in groups.items():
            group_kept, group_rejected = apply_class_prior(
                group,
                config=config,
                strategy_name=name,
                parent_form_of=parent_form_of,
            )
            kept.extend(group_kept)
            rejected.extend(group_rejected)
            if group_rejected:
                by_id = {it.item_id: it for it in group}
                for rejected_item in group_rejected:
                    if rejected_item.reason != CLASS_PRIOR_REJECTION_REASON:
                        continue
                    source = by_id.get(rejected_item.item_id)
                    if source is None:
                        continue
                    form = effective_form(
                        source, config=config, parent_form_of=parent_form_of
                    )
                    if form is not None:
                        class_prior_forms[rejected_item.item_id] = form
        kept.sort(key=lambda it: order[id(it)])
        return kept, rejected, class_prior_forms

    @staticmethod
    def _promote_strategy_source(
        items: list[PackItem], *, collected_by: str | None = None
    ) -> list[PackItem]:
        """Promote metadata source_strategy to the first-class field.

        ``collected_by`` names the strategy that collected ``items``. When
        given, an item that still has no source after the promotion is
        stamped with it; left ``None`` this is exactly the promotion alone.
        """
        result: list[PackItem] = []
        for item in items:
            metadata = item.metadata or {}
            if item.strategy_source is None and (
                "source_strategy" in metadata or collected_by is not None
            ):
                declared = metadata.get("source_strategy")
                promoted = item.model_copy(
                    update={
                        "strategy_source": (
                            declared if declared is not None else collected_by
                        ),
                    }
                )
                result.append(promoted)
            else:
                result.append(item)
        return result

    @classmethod
    def _stamp_collecting_strategy(
        cls,
        items: list[PackItem],
        strategy_name: str,
        *,
        config: ClassPriorConfig,
    ) -> list[PackItem]:
        """Record on each collected item which strategy collected it.

        The class prior judges an item under the strategy that collected it
        (:meth:`_apply_class_prior_pool`), and the collection loop is the
        only place that is known: later the pool is a merged list. The
        answer is written onto the item's own ``strategy_source``, which
        every ``model_copy`` carries along, rather than into a side table
        keyed on ``id(item)``. An item's own declaration wins
        (``strategy_source``, else ``metadata["source_strategy"]``, exactly
        what :meth:`_promote_strategy_source` would have promoted later), so
        what a built-in strategy already stamps is unchanged and the
        sectioned path, which never promotes before the prior, groups too.

        Stamps only when the prior is on. ``mode == "off"`` returns
        ``items`` unchanged, the same objects, so the shipped default pack is
        byte-identical and pays for no copies. The copy is by
        ``model_copy``: a strategy may hand the same objects back on every
        call, so they are never mutated in place.
        """
        if config.mode == "off":
            return items
        return cls._promote_strategy_source(items, collected_by=strategy_name)

    @staticmethod
    def _partition(
        items: Iterable[PackItem],
        drop_if: Callable[[PackItem], bool],
    ) -> tuple[list[PackItem], list[PackItem]]:
        """Split ``items`` into ``(kept, dropped)`` on ``drop_if``.

        The shape every removal gate in this class had written out by hand,
        twice over — once in :meth:`build` and once in
        :meth:`build_sectioned`, under six different accumulator names.

        Item order is preserved in **both** halves. ``kept`` is obvious — it
        is the ranked candidate list. ``dropped`` is subtler and the reason
        is *not* first-reason attribution: these gates run in sequence and a
        dropped item leaves ``deduped``, so an item reaches at most one of
        them and ``summarize_withheld``'s first-wins ``setdefault`` never
        sees a within-gate ordering question. What ``dropped`` order actually
        decides is the order of ``rejected_items`` and hence of
        ``PACK_ASSEMBLED.payload["withholding"]["withheld_item_ids"]`` — a
        served record that should be stable across builds and diffable across
        packs, the same commitment ``WithholdingSummary.groups`` makes by
        sorting. Pinned by ``test_partition_preserves_order_in_both_halves``;
        an earlier draft of this docstring claimed the attribution rationale
        and a reversed-``dropped`` mutant passed all 937 retrieval tests,
        which is how the wrong justification was caught.
        """
        kept: list[PackItem] = []
        dropped: list[PackItem] = []
        for item in items:
            (dropped if drop_if(item) else kept).append(item)
        return kept, dropped

    @classmethod
    def _record_skipped_rows(
        cls,
        strategy_name: str,
        skipped: list[PackItem],
        candidates: CandidateIndex,
        rejected: list[RejectedItem],
        malformed_row_skips: dict[str, int],
    ) -> None:
        """Record the rows a strategy skipped as malformed (#1050).

        Outside :meth:`_apply_collect_gates` and apart from ``all_items``, so
        supersession never sees a placeholder: a loser whose successor was
        skipped is still served, and the successor's id is listed here as
        ``malformed_metadata``. The placeholder joins ``candidates`` first,
        because the clearance rules judge a rejected id only through a
        candidate they were given. Both build loops call this, so they cannot
        drift. It runs before the collect gates, and the withholding summary
        is first-reason-wins, so an id also rejected on another axis counts as
        ``malformed_metadata``.
        """
        if not skipped:
            return
        candidates.add(strip_non_servable(skipped))
        rejected.extend(
            cls._reject(
                skipped,
                MALFORMED_METADATA_REJECTION_REASON,
                strategy_source=strategy_name,
            )
        )
        malformed_row_skips[strategy_name] = malformed_row_skips.get(
            strategy_name, 0
        ) + len(skipped)

    def _apply_precedent_source_gate(
        self, items: list[PackItem], clearance: Sensitivity
    ) -> tuple[list[PackItem], list[RejectedItem]]:
        """Withhold a promoted precedent the caller cannot read the source of.

        :class:`~trellis.retrieve.precedents.PrecedentClearance` is the one
        predicate the listings, the by-id reads and search ask as well (#1080).
        A precedent whose source (or own row) is above ``clearance`` is rejected
        under :data:`SENSITIVITY_REJECTION_REASON`, and one whose lookup failed
        under :data:`SENSITIVITY_UNREADABLE_REJECTION_REASON`, so an outage is
        counted apart from a label that said no. Nothing is rewritten. A
        ``restricted`` caller and a pool with no precedent in it pass through
        untouched. A builder with no document store cannot judge a precedent's
        own row or its source, so it withholds one as unreadable (#1080).
        """
        if clearance == "restricted":
            return items, []
        if not any(is_promoted_precedent_document(i.item_id) for i in items):
            return items, []
        gate = PrecedentClearance(self._document_store, clearance, self._graph_store)
        kept: list[PackItem] = []
        labelled: list[PackItem] = []
        unreadable: list[PackItem] = []
        for item in items:
            reason = (
                gate.verdict_of(item.item_id)
                if is_promoted_precedent_document(item.item_id)
                else None
            )
            if reason is None:
                kept.append(item)
            elif reason == PRECEDENT_WITHHELD_UNREADABLE:
                unreadable.append(item)
            else:
                labelled.append(item)
        rejected = self._reject(labelled, SENSITIVITY_REJECTION_REASON)
        rejected.extend(
            self._reject(unreadable, SENSITIVITY_UNREADABLE_REJECTION_REASON)
        )
        return kept, rejected

    @staticmethod
    def _reject(
        items: Iterable[PackItem],
        reason: str,
        *,
        strategy_source: str | None = None,
        price: Callable[[PackItem], int] | None = None,
    ) -> list[RejectedItem]:
        """Record ``items`` as rejected under ``reason``.

        The plural form of :meth:`RejectedItem.from_pack_item`, which is
        where the field copying actually lives — see its docstring for why
        the one constructor sits on the schema rather than here. This
        wrapper stays because most gates reject a whole slice at once and
        ``self._reject(deduped[budget.max_items :], "max_items")`` *is* the
        gate; the gates that reject one item at a time inside a loop call
        ``from_pack_item`` directly instead of wrapping it in a list.

        ``price`` maps an item to the tokens the budget walk charges it. Pass
        it only for a budget cut, where the row records that cost
        (:attr:`RejectedItem.estimated_tokens`); every other gate leaves the
        row unpriced.
        """
        return [
            RejectedItem.from_pack_item(
                item,
                reason,
                strategy_source=strategy_source,
                estimated_tokens=price(item) if price is not None else None,
            )
            for item in items
        ]

    @classmethod
    def _apply_collect_gates(
        cls,
        items: list[PackItem],
        *,
        signal_quality_spec: dict[str, Any],
        strategy_name: str,
        parent_verdict_cache: ParentVerdictCache,
    ) -> tuple[list[PackItem], list[RejectedItem]]:
        """The three collect-seam gates, with what they removed handed back.

        Replaces ``exclude_noise(exclude_archived(...))``. Behaviour is
        unchanged — the same items are dropped, in the same order — but the
        drops are now *recorded*. Before #404 these gates' only observable
        was a ``logger.debug`` line, a no-op under the CLI's ``WARNING``
        default and under the MCP server's own configuration, so an
        archived, noise-demoted or precedent-demoted item vanished from the
        pack, from the ``PACK_ASSEMBLED`` payload and from the log at once.

        Order is load-bearing: archived is evaluated first, matching the
        call nesting it replaces, then noise, then demoted — because
        :func:`~trellis.retrieve.withholding.summarize_withheld` attributes
        an item to the *first* gate that rejected it, and demoted joins
        alongside (not ahead of or scrambled with) the other two. The
        parent-scoped checks (:mod:`trellis.retrieve.parent_verdicts`) run
        immediately after each item-scoped check, over that check's
        survivors, so a chunk is withheld under ``archived`` if *either*
        its own or its parent's stamp says so, before ``noise`` ever sees
        it — the item's own verdict still applies, this only adds a second
        way to fail the same two gates.

        ``strategy_source`` is stamped from the running strategy rather
        than read off the item: ``_promote_strategy_source`` has not run
        yet at this seam, so the field would otherwise be ``None`` on every
        collect-gate rejection and
        :func:`~trellis.retrieve.telemetry.analyze_pack_telemetry` would
        bucket all of them under ``"unknown"``.

        :func:`~trellis.retrieve.class_prior.apply_class_prior` is a fourth,
        default-off collect-seam gate kept in its own module rather than
        folded in here, since it is a class-level prior rather than a
        per-item judgment like the three above. Both call sites apply it
        later, over the merged pool via :meth:`_apply_class_prior_pool`,
        after :func:`~trellis.retrieve.lifecycle.partition_superseded` —
        not immediately after this method — so a withheld successor cannot
        un-supersede its own loser.
        """
        kept, archived = partition_archived(items)
        kept, archived_via_parent = partition_by_parent_archived(
            kept, parent_verdict_cache
        )
        archived = archived + archived_via_parent
        kept, noisy = partition_by_signal_quality(kept, signal_quality_spec)
        kept, noisy_via_parent = partition_by_parent_signal_quality(
            kept, signal_quality_spec, parent_verdict_cache
        )
        noisy = noisy + noisy_via_parent
        kept, demoted = partition_demoted(kept)
        rejected = cls._reject(
            archived, ARCHIVED_REJECTION_REASON, strategy_source=strategy_name
        )
        rejected.extend(
            cls._reject(noisy, NOISE_REJECTION_REASON, strategy_source=strategy_name)
        )
        rejected.extend(
            cls._reject(
                demoted, DEMOTED_REJECTION_REASON, strategy_source=strategy_name
            )
        )
        return kept, rejected

    def _deduplicate(self, items: list[PackItem]) -> list[PackItem]:
        """Deduplicate by item_id, keeping the entry with highest relevance_score."""
        seen: dict[str, PackItem] = {}
        for item in items:
            existing = seen.get(item.item_id)
            if existing is None:
                seen[item.item_id] = item
            elif item.relevance_score > existing.relevance_score:
                seen[item.item_id] = merge_native_scores(item, existing)
            else:
                seen[item.item_id] = merge_native_scores(existing, item)
        return list(seen.values())

    @staticmethod
    def _semantic_dedup_tracked(
        items: list[PackItem],
        config: SemanticDedupConfig,
    ) -> tuple[list[PackItem], list[RejectedItem]]:
        """Collapse near-duplicates via MinHash/LSH.

        Processes items in descending ``relevance_score`` order so the
        winner of a duplicate cluster is always the highest-scoring one.
        Subsequent items that match an already-kept one above threshold
        are rejected with ``reason="semantic_dedup"``.

        Items below the entropy threshold (``min_shingles``) are kept
        unchanged — MinHash can't meaningfully compare them, and
        erroneously dropping short excerpts ("see README", citation
        stubs) would be worse than letting them through. Matches the
        same conservative posture used in ``save_memory``.
        """
        # A single item cannot duplicate itself; skip the index build.
        min_items_for_comparison = 2
        if len(items) < min_items_for_comparison:
            return list(items), []

        index = MinHashIndex(
            num_perm=config.num_perm,
            num_bands=config.num_bands,
            threshold=config.threshold,
            shingle_size=config.shingle_size,
            min_shingles=config.min_shingles,
        )

        ordered = sorted(items, key=lambda i: i.relevance_score, reverse=True)
        kept: list[PackItem] = []
        rejected: list[RejectedItem] = []

        for item in ordered:
            # Normalize the comparison text only (the served excerpt is
            # untouched): strip a leading YAML frontmatter block so a corpus
            # copy wrapped in frontmatter still matches its raw save_memory
            # twin at the default threshold (F14).
            excerpt = _strip_dedup_frontmatter(item.excerpt or "")
            match = index.find_duplicate(excerpt)
            if match is not None:
                matched_id, similarity = match
                rejected.append(RejectedItem.from_pack_item(item, "semantic_dedup"))
                logger.debug(
                    "semantic_dedup_match",
                    rejected_id=item.item_id,
                    matched_id=matched_id,
                    similarity=round(similarity, 3),
                )
                continue
            # add() returns False when entropy-filtered; keep the item
            # either way — we just can't index it for future comparisons.
            index.add(item.item_id, excerpt)
            kept.append(item)

        return kept, rejected

    def _deduplicate_tracked(
        self, items: list[PackItem]
    ) -> tuple[list[PackItem], list[RejectedItem]]:
        """Deduplicate by item_id, tracking rejected duplicates."""
        seen: dict[str, PackItem] = {}
        rejected: list[RejectedItem] = []
        for item in items:
            existing = seen.get(item.item_id)
            if existing is None:
                seen[item.item_id] = item
            elif item.relevance_score > existing.relevance_score:
                # The existing one is the loser. The row describes the copy
                # that lost, not the id — the two copies can differ in type,
                # score and axis, and it is the loser's fields that say what
                # was dropped.
                rejected.append(RejectedItem.from_pack_item(existing, "dedup"))
                # The winner carries every axis's native score.
                seen[item.item_id] = merge_native_scores(item, existing)
            else:
                # The new one is the loser
                rejected.append(RejectedItem.from_pack_item(item, "dedup"))
                seen[item.item_id] = merge_native_scores(existing, item)
        return list(seen.values()), rejected

    def _effective_token_budget(self, max_tokens: int) -> int:
        """Apply the safety margin to ``max_tokens``.

        Subtracts ``ceil(max_tokens * safety_margin)`` so the greedy walk
        leaves headroom for tokenizer under-counting. Always returns at
        least 1 to avoid pathological zero-budget behavior on small
        budgets.
        """
        if self._token_budget_safety_margin <= 0.0:
            return max_tokens
        reserved = int(max_tokens * self._token_budget_safety_margin + 0.5)
        effective = max_tokens - reserved
        return max(effective, 1)

    def _apply_token_budget(
        self, items: list[PackItem], max_tokens: int
    ) -> list[PackItem]:
        """Trim items to fit within token budget.

        Uses :attr:`_token_counter` (default: 4-chars-per-token heuristic)
        and applies :attr:`_token_budget_safety_margin` to the budget.
        """
        effective = self._effective_token_budget(max_tokens)
        result: list[PackItem] = []
        total_tokens = 0
        for item in items:
            item_tokens = self._token_counter.count(item.excerpt)
            if total_tokens + item_tokens > effective:
                break
            result.append(item)
            total_tokens += item_tokens
        return result

    def _index_line_text(self, item: PackItem) -> str:
        """The index line this item will be rendered as (#305).

        Built from the same fields the response renderer reads, and with
        the same ``estimated_tokens`` expression
        :meth:`_annotate_selected_items` stamps on the item, so the line
        the builder charges for is byte-identical to the line the agent
        is shown.
        """
        return format_index_line(
            {
                "item_id": item.item_id,
                "item_type": item.item_type,
                "excerpt": item.excerpt,
                "metadata": item.metadata,
                "estimated_tokens": item.estimated_tokens
                or self._token_counter.count(item.excerpt),
            }
        )

    def _item_budget_tokens(self, item: PackItem, *, index_mode: bool) -> int:
        """Tokens this item charges against the pack budget.

        Excerpt cost normally; in index mode (#305) the cost of its
        :meth:`_index_line_text` rendering — the builder charges what the
        index response will actually serve, so the existing ``max_tokens``
        budget composes unchanged while admitting many more items. The
        caller owns the response-level overhead: an index renderer's
        heading is not free, so callers subtract
        :func:`~trellis.retrieve.formatters.index_render_overhead_tokens`
        before handing this budget over.
        """
        if not index_mode:
            return self._token_counter.count(item.excerpt)
        return self._token_counter.count(self._index_line_text(item))

    def _apply_token_budget_tracked(
        self, items: list[PackItem], max_tokens: int, *, index_mode: bool = False
    ) -> tuple[list[PackItem], list[RejectedItem], list[BudgetStep]]:
        """Trim items to fit token budget, tracking rejections.

        ``index_mode`` switches the per-item charge — see
        :meth:`_item_budget_tokens`. ``BudgetStep.item_tokens`` records
        whichever cost was charged, so the trace explains the walk that
        actually ran.
        """
        effective = self._effective_token_budget(max_tokens)
        result: list[PackItem] = []
        rejected: list[RejectedItem] = []
        budget_trace: list[BudgetStep] = []
        total_tokens = 0
        budget_exceeded = False

        for item in items:
            item_tokens = self._item_budget_tokens(item, index_mode=index_mode)
            if not budget_exceeded and total_tokens + item_tokens <= effective:
                result.append(item)
                total_tokens += item_tokens
                budget_trace.append(
                    BudgetStep(
                        item_id=item.item_id,
                        item_tokens=item_tokens,
                        running_total=total_tokens,
                        included=True,
                    )
                )
            else:
                budget_exceeded = True
                budget_trace.append(
                    BudgetStep(
                        item_id=item.item_id,
                        item_tokens=item_tokens,
                        running_total=total_tokens,
                        included=False,
                    )
                )
                rejected.append(
                    RejectedItem.from_pack_item(
                        item, "token_budget", estimated_tokens=item_tokens
                    )
                )

        return result, rejected, budget_trace

    @staticmethod
    def _apply_domain_scope(
        domain: str | None,
        filters: dict[str, Any] | None,
        tag_filters: dict[str, Any] | None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Translate the ``domain`` scope into per-store filter dialects (#262).

        A single ``domain=`` argument must scope every retrieval axis without
        hard-excluding domain-less items (the #254 default-pass contract). The
        stores speak different filter dialects, so ``domain`` is expressed
        twice and each strategy keeps only the form its store understands:

        * the document store speaks the ``content_tags.domain`` facet with
          default-pass semantics → injected into ``tag_filters``
          (:class:`KeywordSearch` forwards it and strips the scalar);
        * the graph match-boost and the semantic-axis default-pass post-filter
          read the scalar ``domain`` key
          (:class:`GraphSearch` / :class:`SemanticSearch` strip it from their
          store calls).

        Caller-supplied domain filters win (``setdefault``) so an explicit
        ``filters`` / ``tag_filters`` from the caller is never overridden.
        Returns ``(filters, tag_filters)`` unchanged when ``domain`` is falsy.
        """
        if not domain:
            return filters, tag_filters
        scoped_tags = dict(tag_filters or {})
        scoped_tags.setdefault("domain", {"in": [domain]})
        scoped_filters = dict(filters or {})
        scoped_filters.setdefault("domain", domain)
        return scoped_filters, scoped_tags

    @staticmethod
    def _build_filters(
        filters: dict[str, Any] | None,
        tag_filters: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Merge user filters and tag_filters into a single filters dict.

        Each facet under ``tag_filters`` is a single-key operator dict:
        ``{"in": [...]}``, ``{"not_in": [...]}``, ``{"eq": x}``, or
        ``{"ne": x}``. Bare lists and bare scalars are rejected
        downstream by the document store's filter parser — the
        operator must be explicit so silent no-ops can't happen.

        When ``tag_filters`` is provided but does not include
        ``signal_quality``, the default ``{"not_in": ["noise"]}`` is
        applied — express the negation directly instead of enumerating
        the inverse allowlist (which would silently miss any new
        ``signal_quality`` value added later).

        **This is the pushdown, not the guarantee.** It reaches only the
        axes whose store speaks the facet, and only when ``tag_filters``
        is not ``None`` (the early return below) — neither of which held
        on the semantic axis or on MCP's calling convention. The noise
        boundary is enforced at the collect seam by
        :func:`~trellis.retrieve.noise.exclude_noise`, which resolves the
        same default through
        :func:`~trellis.retrieve.noise.resolve_signal_quality_spec`. What
        survives here is the cheap half: a row filtered in SQL never
        spends a strategy's ``limit`` budget.
        """
        if tag_filters is None:
            return filters

        effective_tags = dict(tag_filters)
        if "signal_quality" not in effective_tags:
            effective_tags["signal_quality"] = {"not_in": ["noise"]}

        merged = dict(filters) if filters else {}
        merged["content_tags"] = effective_tags
        return merged

    def _recharge_budget_trace(
        self,
        budget_trace: list[BudgetStep],
        items: list[PackItem],
        *,
        index_mode: bool,
        demoted: frozenset[str] = frozenset(),
        withheld: Mapping[str, str] | None = None,
    ) -> list[BudgetStep]:
        """Re-price the included steps against the text actually served.

        Graduated disclosure rewrites tail excerpts after the walk has
        run, so the walk's charges describe bodies the pack no longer
        carries. Left alone, three consumers would read a cost that was
        never paid: ``budget_trace`` itself, the token-total validator
        (which counts the rendered excerpts and would report the
        difference as estimator drift), and any analysis joining the two.

        Only *included* steps are re-priced. An excluded step records why
        an item did not make the pack, and it did not make the pack on the
        pre-disclosure arithmetic — rewriting its charge would claim the
        walk had rejected it at a price it was never offered at.

        The walk's own charge is not thrown away: every included step of a
        rewritten trace keeps it as ``walk_tokens``. A ``max_items``-cut row
        is priced at the walk's charge, never a pointer's, so a replay that
        re-spends freed budget has to walk the same prices. ``demoted`` is
        the set of ids disclosure turned into pointers; a pack with any gets
        the stamp even when a pointer happens to cost the same tokens as the
        body, so "a demoted step has no ``walk_tokens``" can only mean an
        event written before the field.

        ``withheld`` maps an id the walk admitted but a later gate withheld
        (#1426, ``session_dedup_pointer_repeat``) to that gate's reason. Its
        step stays where the walk put it, as ``included=False`` with
        ``withheld`` set and ``item_tokens`` at the walk's charge, because the
        walk spent that charge: dropping the step would let a re-run of the
        walk admit a candidate the real one turned away. The pack paid
        nothing for it, so the served ``running_total`` does not grow.

        Returns the trace unchanged when nothing was demoted or withheld, so
        the common path allocates nothing.
        """
        served = {item.item_id: item for item in items}
        withheld = withheld or {}

        def repriced(step: BudgetStep) -> bool:
            item = served.get(step.item_id)
            if not step.included or item is None:
                return False
            charge = self._item_budget_tokens(item, index_mode=index_mode)
            return charge != step.item_tokens

        if (
            not demoted
            and not withheld
            and not any(repriced(step) for step in budget_trace)
        ):
            return budget_trace

        recharged: list[BudgetStep] = []
        running = 0
        for step in budget_trace:
            item = served.get(step.item_id)
            reason = withheld.get(step.item_id)
            if step.included and reason is not None:
                recharged.append(
                    BudgetStep(
                        item_id=step.item_id,
                        item_tokens=step.item_tokens,
                        running_total=running,
                        included=False,
                        withheld=reason,
                    )
                )
                continue
            if not step.included or item is None:
                recharged.append(step)
                continue
            tokens = self._item_budget_tokens(item, index_mode=index_mode)
            running += tokens
            recharged.append(
                BudgetStep(
                    item_id=step.item_id,
                    item_tokens=tokens,
                    running_total=running,
                    included=True,
                    walk_tokens=step.item_tokens,
                )
            )
        return recharged

    def _annotate_selected_items(self, items: list[PackItem]) -> list[PackItem]:
        """Attach deterministic observability fields to selected items."""
        annotated: list[PackItem] = []
        for index, item in enumerate(items, start=1):
            estimated_tokens = self._token_counter.count(item.excerpt)
            update: dict[str, Any] = {
                "included": True,
                "rank": index,
                "selection_reason": item.selection_reason or "selected_by_relevance",
                # Native scores alone do not count as a breakdown, so a pack
                # built without a reranker keeps its ``relevance_score`` key.
                "score_breakdown": (
                    item.score_breakdown
                    if len(item.score_breakdown) > len(native_scores_of(item))
                    else {
                        "relevance_score": item.relevance_score,
                        **item.score_breakdown,
                    }
                ),
                "estimated_tokens": item.estimated_tokens or estimated_tokens,
            }
            # Promote strategy_source from metadata if not already set
            if item.strategy_source is None and "source_strategy" in (
                item.metadata or {}
            ):
                update["strategy_source"] = item.metadata["source_strategy"]
            annotated.append(item.model_copy(update=update))
        return annotated
