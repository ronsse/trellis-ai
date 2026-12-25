"""Write-behaviour configuration — one home for the ingest-time knobs.

The knobs below each grew up next to the code path they gate, so the
semantics a given write received depended on which wrapper on which host
performed it — and nothing recorded that.  Two documents written a minute
apart could get entirely different enrichment with no way to tell them
apart afterwards.

This module is the single place that reads them.  Each feature module
keeps its public reader (:func:`trellis.classify.ingest.classify_on_ingest_enabled`
and friends) as the call-site-facing name, but the reader now delegates
here, so there is exactly one parsing rule per knob and one place to add
the next one.

**Consolidation, not a behaviour change** — with one visible exception.
Every environment variable name, every default, and every parsing quirk
(unset-and-blank both mean "off"; an out-of-range confidence floor
degrades to "no gate" with a warning rather than to ``0.0``) is what
shipped before, because deployments already depend on them.  What did
change is where the malformed-value warnings surface: they now carry this
module's logger name rather than ``trellis.extract.trace_ingest_hook``,
and they are emitted once per distinct value per process rather than once
per read (see :func:`_parse_min_confidence`).

Reads stay live against :data:`os.environ` — no caching — so a test that
monkeypatches a variable still sees the change, exactly as before.  The
*stamp* written onto events is snapshotted once per process; see
:mod:`trellis.core.write_provenance`.
"""

from __future__ import annotations

import functools
import math
import os
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

import structlog

from trellis.errors import ConfigError

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

#: Spellings that read as "on".  Shared by every boolean knob below —
#: the five feature modules each had their own identical copy.
TRUTHY = frozenset({"1", "true", "yes", "on"})

# ---------------------------------------------------------------------------
# Environment variable names.  These are the live contract — they are set in
# deployed wrappers and compose files, so the strings never change; the
# feature modules import them from here so there is one spelling of each.
# ---------------------------------------------------------------------------

#: Classify documents at write time (``trellis.classify.ingest``).
CLASSIFY_ON_INGEST_FLAG = "TRELLIS_ENABLE_CLASSIFY_ON_INGEST"

#: Embed documents at write time (``trellis.retrieve.embed_ingest_hook``).
EMBED_ON_INGEST_FLAG = "TRELLIS_ENABLE_EMBED_ON_INGEST"

#: Mine entities out of saved memories (``trellis.extract.memory_ingest_hook``).
MEMORY_EXTRACTION_FLAG = "TRELLIS_ENABLE_MEMORY_EXTRACTION"

#: Model-judged ADD/UPDATE/SUPERSEDE/NOOP verdict at capture
#: (``trellis.mcp.reconcile``).
RECONCILE_FLAG_ENV = "TRELLIS_ENABLE_RECONCILE_ON_WRITE"

#: Extract entities from ingested traces (``trellis.extract.trace_ingest_hook``).
TRACE_EXTRACTION_FLAG = "TRELLIS_ENABLE_TRACE_EXTRACTION"

#: Optional confidence floor applied to trace-extraction drafts.
TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG = "TRELLIS_TRACE_EXTRACTION_MIN_CONFIDENCE"

#: Override for the verdict model identifier labelled on reconcile events.
RECONCILE_MODEL_ENV = "TRELLIS_RECONCILE_MODEL"

#: Per-verdict timeout, in seconds, for the reconcile tier.
RECONCILE_TIMEOUT_ENV = "TRELLIS_RECONCILE_TIMEOUT_S"

#: Require element attribution on pack-targeted feedback
#: (``trellis.mcp.tools.feedback.record_feedback``).  **Default off**, and off is
#: the shipped behaviour: a caller that names a ``pack_id`` and cites no
#: items still records a rating.  Turned on, that call is rejected and the
#: rejection hands back the ids the pack actually served, so the retry is
#: a selection rather than a recollection.
#:
#: A cross-lab model panel split on whether this should be the default
#: (2026-08-26): one panelist argued refusal is the only thing that
#: converts an uncited call into a joinable one without emitting a second
#: event for the same pack; the other argued the citation rate *given a
#: pack was named* is already ~0.92 on the reference deployment, so the
#: enforcement ceiling is roughly one event and the cost of a lost rating
#: is not obviously worth it.  Both agreed the dominant loss is feedback
#: on work no pack informed, which no feedback-surface change can reach.
#: The knob exists so that decision is an environment variable rather
#: than another pull request, and it defaults to today's behaviour
#: because changing production posture is the operator's call.
REQUIRE_PACK_ATTRIBUTION_FLAG = "TRELLIS_REQUIRE_PACK_ATTRIBUTION"

#: Require a verdict on every **bodied** item of a pack-targeted feedback
#: call (``trellis.mcp.tools.feedback.record_feedback``).  **Default off.**
#: Stricter than :data:`REQUIRE_PACK_ATTRIBUTION_FLAG`, which asks for one
#: citation: this asks the caller to account for each item the pack put an
#: excerpt in front of them, in ``helpful_item_ids``,
#: ``unhelpful_item_ids`` or ``ignored_item_ids``.
#:
#: **The denominator is the measured half of the ask.**  Graduated
#: disclosure (#359) serves the first ``body_items`` excerpts and demotes
#: the rest to one-line pointers, and on the reference deployment over 365
#: days (n=59 attributed packs) a bodied item drew *any* verdict at 0.502
#: against a pointer's 0.256, and a *helpful* verdict at 0.143 against
#: 0.023.  Asking about pointers spends the ask on items the caller never
#: read; asking about bodies asks a question they can answer.
#:
#: **It is not free, and the arithmetic is worth having before switching
#: it on.**  On that same window graders already supply ~8.9 verdicts per
#: attributed call (~6.4 bodied, ~2.5 pointer) against a median 13 bodied
#: items per pack, of which a median 6 carry no verdict.  So this asks for
#: roughly six more verdicts per call — ~13 in total, a ~46% increase over
#: what callers demonstrably volunteer today.  That ceiling is the reason
#: it ships off: the failure mode of asking too much of a grading surface
#: is the surface going quiet, and a lost rating is worse than an
#: incomplete one.
#:
#: The two knobs compose and neither implies the other.  This one fires
#: on any unjudged bodied item, so it subsumes "cite at least one"; the
#: other keeps its own trigger because its message is about joinability
#: rather than coverage.  One interaction is worth stating: an
#: ``ignored``-only call satisfies *this* gate and is still refused by the
#: other, because an ignored verdict contributes no rows to the learning
#: join — see :attr:`trellis.feedback.models.PackFeedback.ignored_item_ids`.
REQUIRE_BODIED_ATTRIBUTION_FLAG = "TRELLIS_REQUIRE_BODIED_ATTRIBUTION"

#: How many stored documents to load into the MCP fuzzy-dedup index at
#: first use (``trellis.mcp.wiring._get_minhash_index``).  **Default 0,
#: which seeds nothing** — so ``save_memory``'s MinHash stage keeps
#: comparing only against memories written by the same process.
#:
#: One number is deliberately both the switch and the bound, because on
#: this knob they cannot honestly be separated.  Seeding is O(corpus): a
#: MinHash signature costs ~32 ms per document at the shipped 128
#: permutations, so the reference deployment's 735 whole documents take
#: **~24 s of blocking CPU** on the first ``save_memory`` of a process,
#: growing linearly with the corpus.  Under the ``stdio`` transport that
#: is one process per session, in every repository the server is wired
#: into.  A bare on/off flag would hide that cost behind a word; a bound
#: with a separate enable flag would admit a meaningless state (enabled,
#: seed nothing).  The operator therefore names the number, and the
#: number is the bill.
#:
#: What the number buys, measured on the reference deployment (1,475
#: rows, 735 whole documents, 8 weeks): a complete seed would have
#: rejected **13** of those 735 writes as fuzzy duplicates (1.8%), every
#: one of them verified a genuine near-duplicate (exact Jaccard 0.80-1.00
#: over character trigrams, length ratios within 5%).  Newest-first
#: ordering means a bound below the corpus size misses old duplicates:
#: 500 covers 68% of that corpus and misses 8 of the 17 near-duplicate
#: pairs in it.  See #402.
MINHASH_SEED_MAX_DOCS_ENV = "TRELLIS_MINHASH_SEED_MAX_DOCS"

#: Share of assembled packs withheld from the caller, in ``[0, 1]``
#: (``trellis.retrieve.pack_builder.PackBuilder``).  **Default 0, which
#: withholds nothing.**  A withheld pack reaches the agent as an ordinary
#: empty pack and its ``PACK_ASSEMBLED`` row keeps the would-be items
#: apart, so pack effect can be measured against a randomised arm; the
#: assignment is a hash of the pack id (:mod:`trellis.core.pack_holdout`).
#:
#: The one read-path knob in this module, and here on purpose: the
#: measurement needs the rate in force on every ``PACK_ASSEMBLED`` row's
#: ``write_provenance.env_flags``, in ``trellis admin write-config`` and
#: in ``GET /api/version``, which is what this module feeds.  Unparseable
#: and out-of-range values degrade to ``0`` with a warning, so a typo can
#: never start withholding packs.
PACK_HOLDOUT_RATE_ENV = "TRELLIS_PACK_HOLDOUT_RATE"

#: Record one ``access.key_read`` event per authenticated read by an API key
#: (REST and MCP; :mod:`trellis.core.access_log`).  **Default off**, like the
#: other behaviour-adding flags above, and read with the shared ``TRUTHY``
#: spellings (``1``/``true``/``yes``/``on``): an unset, blank or unrecognised
#: value leaves it off, so a typo can never start writing rows.  It adds one
#: event per keyed read and changes nothing a caller is served, but **those
#: rows have no retention path** -- the event log has no prune or delete --
#: which is why it is opt-in.  Off writes no row at all and the step reads
#: nothing.
ACCESS_LOG_ENV = "TRELLIS_ACCESS_LOG"

#: Link-or-mint on ``save_knowledge`` and alias binding on extraction
#: (:mod:`trellis.mcp.knowledge_links`,
#: :func:`trellis.extract.commands.result_to_batch`).
#: **Default off, because turning it on is a serving change**: turned
#: on, ``save_knowledge`` mints a ``domain:<slug>`` node for a domain that has
#: none, attaches to an existing same-named node instead of creating a
#: duplicate, resolves ``relates_to`` through external-system aliases and
#: reports an unresolvable value by count and position; extraction binds each
#: draft's external identity as an ``EntityAlias``.  A minted domain node is
#: something ``NamespaceSeedExtractor`` resolves, so enabling this changes
#: which packs seed the graph axis.  Read with the shared ``TRUTHY``
#: spellings; unset, blank or unrecognised leaves it off, and off writes
#: exactly what the code wrote before the knob existed.  See
#: ``docs/design/adr-knowledge-link-or-mint.md``.
KNOWLEDGE_LINK_OR_MINT_ENV = "TRELLIS_KNOWLEDGE_LINK_OR_MINT"

#: Opt-in: end every MCP retrieval reply that names a pack (``get_context``,
#: ``search`` and the sectioned tools, ``get_items`` when given a pack id) with
#: one line saying how to grade it, from
#: :func:`trellis_wire.loop_text.grading_trailer`.  **Default off, because the
#: line is added text in a reply an agent reads**: turning it on changes what
#: every reader of a pack sees, a pack holdout's subjects included, so a
#: deployment enables it deliberately.  Read with the shared
#: ``TRUTHY`` spellings; unset, blank or unrecognised leaves it off, and off
#: every reply is byte-identical to a build without the knob.
GRADING_TRAILER_ENV = "TRELLIS_GRADING_TRAILER"

#: Completion budget (``max_tokens``) of the one LLM call memory extraction
#: makes per document, on the MCP ``save_memory`` path and the ingest hook
#: alike (:func:`trellis.extract.save_memory.build_save_memory_extractor`).
#: Unset means :data:`DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS`, so an
#: unset deployment sends exactly the request it sent before the knob
#: existed.  Raise it for a model that reasons before it answers: the cap
#: covers the reasoning as well as the JSON, and a reply cut off at it is
#: the ``max_tokens_reached`` failure kind rather than a ``parse_error``.
#:
#: Unlike the sibling numeric knobs, a set value that is not a positive
#: integer is **refused at the extractor build**, not degraded to the
#: default, following ``TRELLIS_CAPTURE_COMPLETION_TOKENS``: an operator who
#: raised the budget and silently got the old one would read truncated
#: replies as the model's.  :meth:`WriteBehaviourConfig.from_env` still
#: never raises (it runs on every event's provenance stamp), so it reports
#: such a value as ``None`` and :func:`memory_extraction_completion_tokens`
#: raises ``ConfigError`` where the budget is used.  The MCP server builds
#: its extractor once, so it reads the value at that build.
MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV = "TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS"

#: Completion budget of the reconcile judge's one call per verdict
#: (:func:`trellis.mcp.reconcile.judge_reconcile`).  Unset means
#: :data:`DEFAULT_RECONCILE_COMPLETION_TOKENS`.  Read per verdict, and
#: validated like :data:`MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV`: a set
#: value outside 1..:data:`MAX_COMPLETION_TOKENS` is reported as ``None`` and refused
#: by :func:`reconcile_completion_tokens`, which the judge's caller turns
#: into a fallback ADD rather than a judged verdict.
RECONCILE_COMPLETION_TOKENS_ENV = "TRELLIS_RECONCILE_COMPLETION_TOKENS"

# ---------------------------------------------------------------------------
# Defaults.  Unchanged from the per-module values they were lifted from.
# ---------------------------------------------------------------------------

#: Default verdict model — a small local model over an OpenAI-compatible
#: endpoint (Ollama), per the guide's north-star ladder.
DEFAULT_RECONCILE_MODEL = "hermes3:8b"

#: Default verdict timeout in seconds.
DEFAULT_RECONCILE_TIMEOUT_S = 20.0

#: Default memory-extraction completion budget.  400 truncated a reply on an
#: entity-dense memory (a complete one needed ~420); the cap is a ceiling,
#: not a spend, since a short memory's reply stays short.
DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS = 1000

#: Default reconcile-judge completion budget: the verdict is one small JSON
#: object.
DEFAULT_RECONCILE_COMPLETION_TOKENS = 200

#: The largest completion budget either knob accepts, on every path (the
#: environment here, the settings PUT through the ``SettingSpec`` maximum).
#: A sanity cap against a typo, not an operational ceiling.
MAX_COMPLETION_TOKENS = 1_000_000


def _truthy(env: Mapping[str, str], name: str) -> bool:
    """``True`` iff ``name`` is set to a truthy spelling."""
    return env.get(name, "").strip().lower() in TRUTHY


def parse_finite_float(raw: Any) -> float:
    """Parse *raw* (a string, int or float) to a ``float``, or raise.

    The one shared conversion step behind both float-typed sides of a
    write-behaviour knob: this module's own environment parsers
    (:func:`_parse_min_confidence`, :func:`_parse_pack_holdout_rate`,
    :func:`_reconcile_timeout`) and
    :func:`trellis.core.settings_registry.validate_value`'s settings-store
    coercion. A value neither side can make sense of fails the same way
    through either entry point, as ``ValueError`` — including a value
    plain ``float()`` cannot even raise ``ValueError`` for: an int (or a
    numeric string parsing to one) outside float range, such as
    ``10**400``, raises ``OverflowError`` instead, which is not a
    ``ValueError`` and so would otherwise pass an ``except ValueError``
    uncaught.

    Deliberately does **not** reject a non-finite result (``inf``,
    ``nan``): ``float("nan")``/``float("inf")`` succeed, and each caller
    already has its own policy for what to do with one — the two
    ``[0, 1]``-bounded knobs fold it into their existing out-of-range
    warning via a plain range comparison (``nan`` compares ``False``
    against any bound), and :mod:`trellis.core.settings_registry` checks
    ``math.isfinite`` explicitly where a raw value may be a bare Python
    ``int``/``float`` rather than a string. Collapsing that here would
    have turned an "out of range" warning into an "unparseable" one.
    """
    try:
        return float(raw)
    except (ValueError, OverflowError) as exc:
        msg = f"not a number: {raw!r}"
        raise ValueError(msg) from exc


def parse_finite_int(raw: Any) -> int:
    """Parse *raw* to a finite ``int`` via ``float``, or raise ``ValueError``.

    For an env-var knob that is logically an integer but, like every other
    numeric env value in this module, arrives as a string someone may have
    typed a decimal or scientific-notation value into (``"30.0"``,
    ``"3e1"``) — hence the ``float`` round-trip rather than a bare
    ``int(raw)``.

    Unlike :func:`parse_finite_float`, this function *does* reject a
    non-finite result. ``int(raw)`` has no non-finite case, but
    ``int(float(raw))`` does, and the two failure modes are easy to
    under-catch: ``int(float("nan"))`` raises ``ValueError`` (caught by
    the obvious ``except ValueError``), but ``int(float("inf"))`` — and
    the same for the literal string ``"1e999"``, which overflows ``float``
    to ``inf`` — raises ``OverflowError`` instead, which an
    ``except ValueError`` does not catch. A caller that wrote
    ``int(float(raw))`` inline and wrapped only ``ValueError`` would 500 on
    a settings-route read or crash a worker's startup on exactly the
    ``inf``/``1e999`` input, while the ``nan`` sibling degraded cleanly —
    an inconsistency with no good reason to preserve. This collapses both
    into one ``ValueError``, mirroring :func:`parse_finite_float`'s own
    ``OverflowError``-into-``ValueError`` normalization for the float-parse
    step itself.
    """
    value = parse_finite_float(raw)
    if not math.isfinite(value):
        msg = f"must be a finite number, got {raw!r}"
        raise ValueError(msg)
    try:
        return int(value)
    except OverflowError as exc:  # pragma: no cover - defensive; value is
        # already known finite above, so int() cannot overflow in
        # practice, but a bare `except ValueError` upstream must never be
        # the only thing standing between this and an uncaught OverflowError.
        msg = f"not a valid integer: {raw!r}"
        raise ValueError(msg) from exc


@functools.lru_cache(maxsize=8)
def _parse_min_confidence(raw: str) -> float | None:
    """Parse one confidence-floor spelling, warning at most once for it.

    Cached on the raw string, not on "have I run yet": a test that
    monkeypatches the variable still gets a fresh parse, but a deployment
    with one typo'd value logs one warning per process instead of one per
    ingested document.  Every write-behaviour reader now goes through
    :meth:`WriteBehaviourConfig.from_env`, so an uncached warning here
    would fire on flag reads that have nothing to do with this knob.
    """
    try:
        value = parse_finite_float(raw)
    except ValueError:
        logger.warning(
            "trace_extraction_min_confidence_unparseable",
            flag=TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG,
            value=raw,
        )
        return None
    if not 0.0 <= value <= 1.0:
        logger.warning(
            "trace_extraction_min_confidence_out_of_range",
            flag=TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG,
            value=value,
        )
        return None
    return value


def _min_confidence(env: Mapping[str, str]) -> float | None:
    """Confidence floor from the environment, or ``None`` for no gate.

    Unset / blank means **off**: every draft the extractor produced is
    submitted, which is what an existing deployment already gets.  A gate
    that silently drops extraction output has to be asked for.

    An unparseable or out-of-range value is treated as unset (with a
    warning) rather than as ``0.0`` — misreading "0.85" as "drop nothing"
    is recoverable, misreading it as "drop everything" is not.
    """
    raw = env.get(TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG, "").strip()
    return _parse_min_confidence(raw) if raw else None


@functools.lru_cache(maxsize=8)
def _parse_seed_max_docs(raw: str) -> int:
    """Parse one seed-bound spelling, warning at most once for it.

    Cached on the raw string for the same reason
    :func:`_parse_min_confidence` is: every write-behaviour reader goes
    through :meth:`WriteBehaviourConfig.from_env`, so an uncached warning
    would fire on flag reads that have nothing to do with this knob.

    Unparseable and negative both degrade to ``0`` — *seed nothing*, which
    is the shipped behaviour.  A typo must not silently enable a rejection
    path, and it must not silently enable an unbounded one either.
    """
    try:
        value = int(raw)
    except ValueError:
        logger.warning(
            "minhash_seed_max_docs_unparseable",
            flag=MINHASH_SEED_MAX_DOCS_ENV,
            value=raw,
        )
        return 0
    if value < 0:
        logger.warning(
            "minhash_seed_max_docs_negative",
            flag=MINHASH_SEED_MAX_DOCS_ENV,
            value=value,
        )
        return 0
    return value


def _seed_max_docs(env: Mapping[str, str]) -> int:
    """Fuzzy-dedup seed bound from the environment; ``0`` means seed none."""
    raw = env.get(MINHASH_SEED_MAX_DOCS_ENV, "").strip()
    return _parse_seed_max_docs(raw) if raw else 0


@functools.lru_cache(maxsize=8)
def _parse_pack_holdout_rate(raw: str) -> float:
    """Parse one holdout-rate spelling, warning at most once for it.

    Cached on the raw string for the same reason
    :func:`_parse_min_confidence` is.  Unparseable and out-of-range values
    (NaN and the infinities included) degrade to ``0.0`` — *withhold
    nothing*, the shipped behaviour — because a typo must never start
    withholding packs from agents.
    """
    try:
        value = parse_finite_float(raw)
    except ValueError:
        logger.warning(
            "pack_holdout_rate_unparseable",
            flag=PACK_HOLDOUT_RATE_ENV,
            value=raw,
        )
        return 0.0
    if not 0.0 <= value <= 1.0:
        logger.warning(
            "pack_holdout_rate_out_of_range",
            flag=PACK_HOLDOUT_RATE_ENV,
            value=value,
        )
        return 0.0
    # ``-0`` passes the range check as ``-0.0``: equal to ``0.0``, but
    # recorded with its sign in ``env_flags`` and on every row.
    return 0.0 if value == 0.0 else value


def _pack_holdout_rate(env: Mapping[str, str]) -> float:
    """Pack holdout rate from the environment; ``0.0`` withholds nothing."""
    raw = env.get(PACK_HOLDOUT_RATE_ENV, "").strip()
    return _parse_pack_holdout_rate(raw) if raw else 0.0


def _reconcile_timeout(env: Mapping[str, str]) -> float:
    """Per-verdict timeout, defaulting on absent / invalid / non-positive."""
    raw = env.get(RECONCILE_TIMEOUT_ENV, "").strip()
    if not raw:
        return DEFAULT_RECONCILE_TIMEOUT_S
    try:
        value = parse_finite_float(raw)
    except ValueError:
        return DEFAULT_RECONCILE_TIMEOUT_S
    return value if value > 0 else DEFAULT_RECONCILE_TIMEOUT_S


@functools.lru_cache(maxsize=16)
def _parse_completion_tokens(flag: str, raw: str) -> int | None:
    """Parse one completion-budget spelling, warning at most once for it.

    ``None`` for anything but an integer from 1 to
    :data:`MAX_COMPLETION_TOKENS` (``int(raw)``, so ``"1e3"``
    and ``"1000.5"`` are refused as the capture judge's budget refuses
    them).  ``None`` is not a default: the enforcement-site readers
    (:func:`memory_extraction_completion_tokens`,
    :func:`reconcile_completion_tokens`) raise on it, and the operator
    surfaces report it as the value in force.  Cached on the raw string for
    the same reason :func:`_parse_min_confidence` is.
    """
    try:
        value = int(raw)
    except ValueError:
        reason = "not_an_integer"
    else:
        if value <= 0:
            reason = "not_positive"
        elif value > MAX_COMPLETION_TOKENS:
            reason = "above_maximum"
        else:
            return value
    # The variable and why, never the value: the ConfigError, the event
    # payload and the settings reason refuse to echo it too.
    logger.warning("completion_tokens_invalid", flag=flag, reason=reason)
    return None


def _completion_tokens(env: Mapping[str, str], flag: str, default: int) -> int | None:
    """A completion budget from the environment; unset or blank is ``default``."""
    raw = env.get(flag, "").strip()
    return _parse_completion_tokens(flag, raw) if raw else default


@dataclass(frozen=True, slots=True)
class WriteBehaviourConfig:
    """The write semantics a process is applying, as one value.

    Field defaults are the *no environment set at all* configuration, so
    ``WriteBehaviourConfig()`` is by construction the shipped default —
    a test can assert against it without restating eight literals.
    """

    classify_on_ingest: bool = False
    embed_on_ingest: bool = False
    memory_extraction: bool = False
    reconcile_on_write: bool = False
    trace_extraction: bool = False
    trace_extraction_min_confidence: float | None = None
    require_pack_attribution: bool = False
    require_bodied_attribution: bool = False
    minhash_seed_max_docs: int = 0
    pack_holdout_rate: float = 0.0
    reconcile_model: str = DEFAULT_RECONCILE_MODEL
    reconcile_timeout_s: float = DEFAULT_RECONCILE_TIMEOUT_S
    access_log: bool = False
    knowledge_link_or_mint: bool = False
    grading_trailer: bool = False
    memory_extraction_completion_tokens: int | None = (
        DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS
    )
    reconcile_completion_tokens: int | None = DEFAULT_RECONCILE_COMPLETION_TOKENS

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> WriteBehaviourConfig:
        """Read the effective configuration from ``env`` (default ``os.environ``)."""
        src: Mapping[str, str] = os.environ if env is None else env
        return cls(
            classify_on_ingest=_truthy(src, CLASSIFY_ON_INGEST_FLAG),
            embed_on_ingest=_truthy(src, EMBED_ON_INGEST_FLAG),
            memory_extraction=_truthy(src, MEMORY_EXTRACTION_FLAG),
            reconcile_on_write=_truthy(src, RECONCILE_FLAG_ENV),
            trace_extraction=_truthy(src, TRACE_EXTRACTION_FLAG),
            trace_extraction_min_confidence=_min_confidence(src),
            require_pack_attribution=_truthy(src, REQUIRE_PACK_ATTRIBUTION_FLAG),
            require_bodied_attribution=_truthy(src, REQUIRE_BODIED_ATTRIBUTION_FLAG),
            minhash_seed_max_docs=_seed_max_docs(src),
            pack_holdout_rate=_pack_holdout_rate(src),
            reconcile_model=src.get(RECONCILE_MODEL_ENV, "").strip()
            or DEFAULT_RECONCILE_MODEL,
            reconcile_timeout_s=_reconcile_timeout(src),
            access_log=_truthy(src, ACCESS_LOG_ENV),
            knowledge_link_or_mint=_truthy(src, KNOWLEDGE_LINK_OR_MINT_ENV),
            grading_trailer=_truthy(src, GRADING_TRAILER_ENV),
            memory_extraction_completion_tokens=_completion_tokens(
                src,
                MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV,
                DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS,
            ),
            reconcile_completion_tokens=_completion_tokens(
                src,
                RECONCILE_COMPLETION_TOKENS_ENV,
                DEFAULT_RECONCILE_COMPLETION_TOKENS,
            ),
        )

    @classmethod
    def from_env_and_settings(
        cls,
        *,
        settings: Mapping[str, bool | int | float | str] | None = None,
        env: Mapping[str, str] | None = None,
    ) -> WriteBehaviourConfig:
        """Resolve with **env > settings > default** precedence.

        ``settings`` is a plain ``field name -> value`` mapping — typically
        :meth:`trellis.stores.settings_store.SettingsStore.as_values`,
        read by the caller so this function stays decoupled from the
        store: a caller that already has the values in hand pays no
        second file read, and this module never imports the store layer.

        Implemented as a layer under :meth:`from_env` rather than a
        parallel set of per-field branches: a real, non-blank environment
        variable is left untouched, a settings override is rendered into
        the same raw-string shape that variable would have held and used
        only where the environment is blank, and the merged mapping is
        then parsed by the exact same per-field helpers (``_truthy``,
        ``_min_confidence``, the clamps) that :meth:`from_env` uses. A
        typo'd or out-of-range *settings* value therefore degrades exactly
        as a typo'd or out-of-range *environment* value already does,
        rather than gaining a second, divergent validation rule.
        """
        src: Mapping[str, str] = os.environ if env is None else env
        merged = dict(src)
        for flag, rendered in _settings_as_env_strings(settings or {}).items():
            if not merged.get(flag, "").strip():
                merged[flag] = rendered
        return cls.from_env(merged)

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe mapping, field name → effective value."""
        return asdict(self)

    def describe(
        self, *, overridden_by: Mapping[str, str] | None = None
    ) -> list[dict[str, Any]]:
        """Per-knob report rows for the operator surface.

        Each row carries the field name, the environment variable that
        drives it, the effective value, the shipped default, whether the
        effective value differs from that default — which is the one
        column an operator comparing two hosts actually reads — and
        ``overridden_by``: ``"env"``, ``"settings"`` or ``"default"``.

        ``overridden_by`` (the parameter) is this config's provenance map,
        from :func:`resolve_overridden_by` against the same ``env`` /
        ``settings`` this config was resolved from — pass it whenever this
        config came from :meth:`from_env_and_settings`. Omitted, every row
        falls back to ``"env"`` or ``"default"`` from the ``overridden``
        boolean: a caller that still only calls :meth:`from_env` never put
        a settings file in the picture, so any override can only be env.
        """
        defaults = WriteBehaviourConfig()
        effective = self.as_dict()
        default_values = defaults.as_dict()
        provenance = overridden_by or {}
        return [
            {
                "name": name,
                "env_var": ENV_VAR_BY_FIELD[name],
                "value": effective[name],
                "default": default_values[name],
                "overridden": effective[name] != default_values[name],
                "overridden_by": provenance.get(
                    name,
                    "env" if effective[name] != default_values[name] else "default",
                ),
            }
            for name in effective
        ]


def _settings_as_env_strings(
    settings: Mapping[str, bool | int | float | str],
) -> dict[str, str]:
    """Render settings-store values as the raw strings ``from_env`` parses.

    Only fields :data:`ENV_VAR_BY_FIELD` knows about are rendered — a
    settings row for a tunable this module does not govern (``graph_seeding``
    lives in :mod:`trellis.retrieve.builder_factory` on purpose; see that
    module's own ``GRAPH_SEEDING_ENV`` comment) is silently skipped here
    rather than raising, so a caller can pass a whole
    :meth:`~trellis.stores.settings_store.SettingsStore.as_values` read to
    every precedence resolver without filtering it first.
    """
    rendered: dict[str, str] = {}
    for field, flag in ENV_VAR_BY_FIELD.items():
        if field not in settings:
            continue
        value = settings[field]
        if isinstance(value, bool):
            rendered[flag] = "true" if value else "false"
        elif isinstance(value, float) and value.is_integer():
            # "500.0" would defeat ``int("500.0")`` for an int-typed field
            # if a caller stored the override as a Python float; every
            # ``from_env`` parser accepts the plain-integer spelling.
            rendered[flag] = str(int(value))
        else:
            rendered[flag] = str(value)
    return rendered


def resolve_overridden_by(
    *,
    settings: Mapping[str, bool | int | float | str] | None = None,
    env: Mapping[str, str] | None = None,
) -> dict[str, str]:
    """Per-field ``"env" | "settings" | "default"``, for an operator report.

    Mirrors the precedence :meth:`WriteBehaviourConfig.from_env_and_settings`
    applies, as a separate function rather than folded into
    :meth:`~WriteBehaviourConfig.describe`: ``describe`` only has the
    *resolved* value in scope, never the environment or settings that
    produced it, so the "which" question has to be answered here, by the
    same two inputs, before the config is built.
    """
    src: Mapping[str, str] = os.environ if env is None else env
    settings_map = settings or {}
    return {
        field: (
            "env"
            if src.get(flag, "").strip()
            else "settings"
            if field in settings_map
            else "default"
        )
        for field, flag in ENV_VAR_BY_FIELD.items()
    }


def resolve_write_behaviour(
    registry: StoreRegistry | None = None,
) -> WriteBehaviourConfig:
    """The effective write-behaviour config for ``registry`` — env > settings > default.

    The one call every per-knob reader in :mod:`trellis.classify.ingest`,
    :mod:`trellis.extract.memory_ingest_hook`, :mod:`trellis.extract.trace_ingest_hook`,
    :mod:`trellis.mcp.reconcile`, :mod:`trellis.mcp.wiring` and
    :mod:`trellis.retrieve.embed_ingest_hook` delegates to, so a settings
    override for any of those knobs takes effect at the knob's real
    enforcement site rather than only in a reporting surface.

    ``registry is None`` (a caller with no store context, such as a
    process that never built one) resolves with no settings file in the
    picture — :meth:`WriteBehaviourConfig.from_env` alone, not a hard
    failure.  A ``registry`` whose ``stores_dir`` is also ``None`` (an
    in-memory deployment) takes the same path, since
    :func:`~trellis.stores.settings_store.load_settings_values` already
    answers ``{}`` for that.

    **Never raises.**  This sits on every memory/trace/document write's
    read path (classify-on-ingest, embed-on-ingest, reconcile-on-write,
    attribution gates, ...), so an unreadable or corrupt
    ``settings.json`` must degrade to the environment/default answer
    exactly as :func:`trellis.core.version.resolve_stamp_staleness`
    degrades an unreadable git tree — wrapped whole, not guarded by an
    enumerated exception list, because the settings store's own
    degrade-on-read contract (:mod:`trellis.stores.degradable_json_store`)
    is advisory, not a guarantee against every exotic I/O or JSON failure.
    """
    try:
        from trellis.stores.settings_store import load_settings_values  # noqa: PLC0415

        stores_dir = registry.stores_dir if registry is not None else None
        settings = load_settings_values(stores_dir)
        return WriteBehaviourConfig.from_env_and_settings(settings=settings)
    except Exception:  # advisory read; never fail a write
        logger.warning("write_behaviour_settings_read_failed", exc_info=True)
        return WriteBehaviourConfig.from_env()


#: Field name → the environment variable that drives it.  Declared after
#: the dataclass so :meth:`WriteBehaviourConfig.describe` can annotate its
#: rows, and so a new field without an env var fails loudly on first use
#: rather than silently reporting nothing.
ENV_VAR_BY_FIELD: dict[str, str] = {
    "classify_on_ingest": CLASSIFY_ON_INGEST_FLAG,
    "embed_on_ingest": EMBED_ON_INGEST_FLAG,
    "memory_extraction": MEMORY_EXTRACTION_FLAG,
    "reconcile_on_write": RECONCILE_FLAG_ENV,
    "trace_extraction": TRACE_EXTRACTION_FLAG,
    "trace_extraction_min_confidence": TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG,
    "require_pack_attribution": REQUIRE_PACK_ATTRIBUTION_FLAG,
    "require_bodied_attribution": REQUIRE_BODIED_ATTRIBUTION_FLAG,
    "minhash_seed_max_docs": MINHASH_SEED_MAX_DOCS_ENV,
    "pack_holdout_rate": PACK_HOLDOUT_RATE_ENV,
    "reconcile_model": RECONCILE_MODEL_ENV,
    "reconcile_timeout_s": RECONCILE_TIMEOUT_ENV,
    "access_log": ACCESS_LOG_ENV,
    "knowledge_link_or_mint": KNOWLEDGE_LINK_OR_MINT_ENV,
    "grading_trailer": GRADING_TRAILER_ENV,
    "memory_extraction_completion_tokens": MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV,
    "reconcile_completion_tokens": RECONCILE_COMPLETION_TOKENS_ENV,
}


def _require_completion_tokens(value: int | None, flag: str) -> int:
    """``value``, or ``ConfigError`` naming ``flag`` when it was refused.

    The message names the variable, never the value: a refused settings
    override reaches here too, and the raw value is already in the warning
    :func:`_parse_completion_tokens` logged.
    """
    if value is None:
        # Digit-free, like the value it never echoes.
        msg = f"{flag} must be a whole number from one to one million"
        raise ConfigError(msg, setting=flag)
    return value


def memory_extraction_completion_tokens(registry: StoreRegistry | None = None) -> int:
    """The memory-extraction completion budget, env > settings > default.

    Raises:
        ConfigError: the effective value is set and is not a positive
            integer. Both callers build the extractor inside a block that
            records the failure and skips extraction, so the document is
            still stored.
    """
    return _require_completion_tokens(
        resolve_write_behaviour(registry).memory_extraction_completion_tokens,
        MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV,
    )


def reconcile_completion_tokens(registry: StoreRegistry | None = None) -> int:
    """The reconcile judge's completion budget, env > settings > default.

    Raises:
        ConfigError: the effective value is set and is not a whole number
            from 1 to :data:`MAX_COMPLETION_TOKENS`.
    """
    return _require_completion_tokens(
        resolve_write_behaviour(registry).reconcile_completion_tokens,
        RECONCILE_COMPLETION_TOKENS_ENV,
    )


def knowledge_link_or_mint_enabled(registry: StoreRegistry | None = None) -> bool:
    """Whether link-or-mint and extractor alias binding are on for ``registry``.

    The one reader every call site uses, so the env > settings > default
    precedence and the never-raises guarantee of :func:`resolve_write_behaviour`
    apply to this knob like any other.
    """
    return resolve_write_behaviour(registry).knowledge_link_or_mint


__all__ = [
    "ACCESS_LOG_ENV",
    "CLASSIFY_ON_INGEST_FLAG",
    "DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS",
    "DEFAULT_RECONCILE_COMPLETION_TOKENS",
    "DEFAULT_RECONCILE_MODEL",
    "DEFAULT_RECONCILE_TIMEOUT_S",
    "EMBED_ON_INGEST_FLAG",
    "ENV_VAR_BY_FIELD",
    "GRADING_TRAILER_ENV",
    "KNOWLEDGE_LINK_OR_MINT_ENV",
    "MAX_COMPLETION_TOKENS",
    "MEMORY_EXTRACTION_COMPLETION_TOKENS_ENV",
    "MEMORY_EXTRACTION_FLAG",
    "MINHASH_SEED_MAX_DOCS_ENV",
    "PACK_HOLDOUT_RATE_ENV",
    "RECONCILE_COMPLETION_TOKENS_ENV",
    "RECONCILE_FLAG_ENV",
    "RECONCILE_MODEL_ENV",
    "RECONCILE_TIMEOUT_ENV",
    "REQUIRE_BODIED_ATTRIBUTION_FLAG",
    "REQUIRE_PACK_ATTRIBUTION_FLAG",
    "TRACE_EXTRACTION_FLAG",
    "TRACE_EXTRACTION_MIN_CONFIDENCE_FLAG",
    "TRUTHY",
    "WriteBehaviourConfig",
    "knowledge_link_or_mint_enabled",
    "memory_extraction_completion_tokens",
    "parse_finite_float",
    "reconcile_completion_tokens",
    "resolve_overridden_by",
    "resolve_write_behaviour",
]
