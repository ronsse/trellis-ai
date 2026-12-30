"""Shared flag-gated memory-extraction hook for bulk ingest paths.

Mirrors :func:`~trellis.retrieve.embed_ingest_hook.run_embed_on_ingest`:
an opt-in, fail-soft pass that mines entity/edge drafts out of stored
document text (the deterministic ``AliasMatchExtractor`` + an LLM residue
stage via :func:`~trellis.extract.save_memory.build_save_memory_extractor`)
and routes them through the governed ``MutationExecutor``. Used by the
``trellis ingest corpus`` / ``ingest conversations`` ``--extract`` flag so
prose (people, accounts, preferences buried in notes and chat) becomes
graph structure.

**Double-gated** per ADR §5 (``adr-corpus-ingestion.md``): the caller's
explicit ``--extract`` opt-in *and* the ``TRELLIS_ENABLE_MEMORY_EXTRACTION``
env flag must both be set — at corpus scale this is a per-run LLM-cost
decision, never a default. When either is off, or no LLM client is
configured, extraction is silently skipped and ingest is unaffected.

The MCP ``save_memory`` path and CLI bulk-ingest paths both call
:func:`run_memory_extraction`; MCP keeps only its cached extractor
construction in ``trellis.mcp.wiring``. This shared persistence seam keeps
draft policy, governed execution, and judged-operation emission aligned.

Mention resolution goes through
:func:`~trellis.extract.entity_resolution.build_name_alias_resolver`: an
indexed ``entity_aliases`` read, with a bounded scan only to bootstrap a
name the index has never seen. See that module for the matching rule and
its failure modes.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.write_config import (
    MEMORY_EXTRACTION_FLAG,
    memory_extraction_completion_tokens,
    resolve_write_behaviour,
)
from trellis.extract.entity_resolution import build_name_alias_resolver
from trellis.extract.save_memory import MEMORY_EXTRACT_MAX_TOKENS
from trellis.llm.routing import LLMConsumer, LLMRoutingError
from trellis.ops.memory_extraction_health import (
    EXTRACTOR_RAISED_KIND,
    PARTIAL_WRITE_KIND,
    POLICY_DENIED_KIND,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from trellis.extract.telemetry import ExtractionFailureKind
    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

__all__ = [
    "MEMORY_EXTRACTION_FLAG",
    "build_memory_extractor",
    "memory_extraction_env_enabled",
    "run_memory_extraction",
]

# ``MEMORY_EXTRACTION_FLAG`` — shared with the MCP ``save_memory``
# extraction path — is re-exported from :mod:`trellis.core.write_config`,
# which owns the name and the parsing for every write-behaviour knob.

# LLM budget per document — one call, short residue prompt. Matches the
# save_memory path so cost per extracted document is identical.
_MAX_LLM_CALLS = 1

#: ``source`` column of the ``EXTRACTION_SUCCEEDED`` row.
_EXTRACTION_SOURCE = "memory_extraction"
_MAX_EXTRACT_TOKENS = MEMORY_EXTRACT_MAX_TOKENS


def memory_extraction_env_enabled(registry: StoreRegistry | None = None) -> bool:
    """``True`` iff memory extraction is on, env > settings > default.

    ``TRELLIS_ENABLE_MEMORY_EXTRACTION`` still wins when set; a
    ``registry``-scoped settings override takes effect otherwise. The name
    (kept for the double-gate docstring below and existing call sites)
    predates settings-awareness; it now also resolves a settings override,
    not only the environment.
    """
    return resolve_write_behaviour(registry).memory_extraction


def build_memory_extractor(registry: StoreRegistry, *, opt_in: bool) -> Any | None:
    """Build the save-memory extractor, or ``None`` if extraction is off.

    Returns ``None`` — extraction silently skipped — unless **both** the
    caller's ``opt_in`` (the ``--extract`` flag) and the
    ``TRELLIS_ENABLE_MEMORY_EXTRACTION`` env flag are set, and an LLM
    client can be built from the registry. Never raises: a bulk ingest
    must not fail because the optional extractor could not be constructed.

    Note for anyone reading event provenance: the ``env_flags`` stamp
    (:mod:`trellis.core.write_provenance`) records only the env half of
    that conjunction, so ``memory_extraction: true`` on a row means the
    environment permitted extraction, not that this run performed it.
    """
    if not opt_in or not memory_extraction_env_enabled(registry):
        return None
    try:
        llm_client = registry.build_llm_client(consumer=LLMConsumer.MEMORY_EXTRACTION)
    except LLMRoutingError as exc:
        # A config defect, not a crash: name the YAML path, skip the traceback.
        logger.error(  # noqa: TRY400
            "memory_extractor_llm_routing_invalid",
            setting=exc.setting,
            error=str(exc),
        )
        return None
    except Exception:
        logger.exception("memory_extractor_llm_build_failed")
        return None
    if llm_client is None:
        logger.info("memory_extractor_skipped_no_llm_client")
        return None
    try:
        from trellis.extract.save_memory import (  # noqa: PLC0415
            build_save_memory_extractor,
        )

        extractor = build_save_memory_extractor(
            alias_resolver=_graph_alias_resolver(registry),
            llm_client=llm_client,
            max_tokens=memory_extraction_completion_tokens(registry),
            event_log=registry.operational.event_log,
        )
    except Exception:
        logger.exception("memory_extractor_build_failed")
        return None
    logger.info("memory_extractor_enabled")
    return extractor


def run_memory_extraction(
    registry: StoreRegistry,
    extractor: Any,
    doc_id: str,
    content: str,
    *,
    requested_by: str,
    participant_names: Iterable[str] = (),
) -> tuple[int, int]:
    """Mine drafts from *content* and route them through the executor.

    Every result passes through
    :func:`~trellis.extract.draft_policy.apply_memory_draft_policy`
    before conversion — participant drafts are dropped and fresh mints
    are stamped with their source ``document_ids`` plus the
    unconfirmed/mentioned claim floor (#299 / #300). ``participant_names``
    extends the built-in speaker labels for sources that know their
    speakers (the conversation reader passes its turn labels).

    Best-effort — returns ``(0, 0)`` on any failure or when *extractor*
    is ``None``. Returns ``(entities_created, edges_created)``.

    When drafts survive the draft policy and reach the governed write but no
    command in it succeeds, or the write raises, the pass writes one
    ``extraction.failed`` row of kind ``entities_not_written`` naming
    ``doc_id`` (#1424): the memory is stored with nothing extracted from it,
    and no other row says so. A pass with no drafts, or whose every draft the
    policy dropped, writes nothing to the graph by design and emits nothing;
    an extractor whose LLM call raised or whose reply failed has already
    written its own row (``model_error`` since #1439), and a pass that raised
    anywhere else before a draft reached the write gets one
    ``extractor_raised`` row here (:func:`_emit_extractor_raised`). When at least one
    command succeeds the pass writes one ``extraction.succeeded`` row naming
    ``doc_id`` instead, the only evidence that clears the document's loss in
    ``analyze health``; when some commands succeeded and others did not, it
    also writes an ``entities_partially_written`` row with both counts
    (#1438), which is reported beside the losses, not as one.
    """
    if extractor is None:
        return (0, 0)
    # The post-policy result once it has drafts to write, else ``None``.
    drafted: Any = None
    try:
        import asyncio  # noqa: PLC0415

        from trellis.extract.commands import result_to_batch  # noqa: PLC0415
        from trellis.extract.context import ExtractionContext  # noqa: PLC0415
        from trellis.extract.draft_policy import (  # noqa: PLC0415
            apply_memory_draft_policy,
        )
        from trellis.mutate import build_curate_executor  # noqa: PLC0415

        context = ExtractionContext(
            allow_llm_fallback=True,
            max_llm_calls=_MAX_LLM_CALLS,
            max_tokens=_MAX_EXTRACT_TOKENS,
        )
        result = asyncio.run(
            extractor.extract(
                {"doc_id": doc_id, "text": content},
                source_hint="save_memory",
                context=context,
            )
        )
        result = apply_memory_draft_policy(
            result, doc_id=doc_id, participant_names=participant_names
        )
        if not result.entities and not result.edges:
            return (0, 0)
        drafted = result

        batch = result_to_batch(result, requested_by=requested_by)
        results = build_curate_executor(
            registry,
            clearance="restricted",  # trusted: graph drafts, no document
        ).execute_batch(batch)
    except Exception as exc:
        # GRACEFUL-DEGRADATION: ingest's success contract is "the document
        # is stored + MEMORY_STORED emitted". Extraction is a bonus pass;
        # its failure must never roll back a successful document write.
        logger.exception("memory_extraction_failed", doc_id=doc_id)
        if drafted is not None:
            _emit_entities_not_written(
                registry,
                doc_id=doc_id,
                drafted=drafted,
                outcome="it raised",
                error_class=type(exc).__name__,
            )
        else:
            _emit_extractor_raised(
                registry, extractor=extractor, doc_id=doc_id, exc=exc
            )
        return (0, 0)
    try:
        _emit_judged_extractions(
            registry,
            result=result,
            batch=batch,
            results=results,
            doc_id=doc_id,
        )
    except Exception:
        # GRACEFUL-DEGRADATION: graph writes already committed. Correlation
        # telemetry cannot alter the extraction result reported to the caller.
        logger.exception("judged_op_emission_failed", doc_id=doc_id)
    _emit_if_nothing_written(registry, doc_id=doc_id, drafted=drafted, results=results)
    _emit_if_written(
        registry, doc_id=doc_id, requested_by=requested_by, results=results
    )
    return _count_created(results)


def _emit_if_written(
    registry: StoreRegistry,
    *,
    doc_id: str,
    requested_by: str,
    results: list[Any],
) -> None:
    """Write one ``EXTRACTION_SUCCEEDED`` row when a command of the batch succeeded.

    The mirror image of :func:`_emit_if_nothing_written`, and the only record
    that this document's own extraction did its job: ``analyze health``
    clears a document's loss only on this row (#1446). A batch whose only
    success upserts an entity that already existed counts. Counts and labels
    only, no draft name or memory text. Advisory, so wrapped whole, imports
    included: a broken event log must not fail the save it describes.
    """
    try:
        from trellis.mutate.commands import CommandStatus  # noqa: PLC0415
        from trellis.stores.base.event_log import EventType  # noqa: PLC0415

        succeeded = sum(1 for r in results if r.status is CommandStatus.SUCCESS)
        if not succeeded:
            return
        registry.operational.event_log.emit(
            EventType.EXTRACTION_SUCCEEDED,
            source=_EXTRACTION_SOURCE,
            entity_id=doc_id,
            entity_type="document",
            payload={
                "document_id": doc_id,
                "source_hint": "save_memory",
                "requested_by": requested_by,
                "commands_succeeded": succeeded,
                "commands_refused": len(results) - succeeded,
            },
        )
    except Exception:
        # GRACEFUL-DEGRADATION: telemetry about a landed write must not fail
        # the save it describes.
        logger.exception("extraction_succeeded_emit_failed", doc_id=doc_id)


def _emit_if_nothing_written(
    registry: StoreRegistry,
    *,
    doc_id: str,
    drafted: Any,
    results: list[Any],
) -> None:
    """Write a failure row when a command of the batch did not succeed.

    ``policy_violation`` when every command was refused by a policy gate
    (#1440): a decision, not a loss. Otherwise ``entities_not_written`` when
    no command succeeded; when some did and
    others did not, ``entities_partially_written`` with the counts of each
    (#1438), which ``analyze health`` reports beside the losses because the
    pass also wrote ``extraction.succeeded``. A batch whose every command
    succeeded writes nothing here.

    A FAILED or REJECTED result is what the executor makes of a store error
    or a refusal, so the batch returns normally. "No command reported
    success" is usually "nothing was written", but not always: the executor
    also reports FAILED when a handler's own event emit raises after its node
    landed. Counts and fixed reason codes only: the row carries no draft name
    and no memory text. Advisory, so wrapped whole, imports included.
    """
    try:
        from collections import Counter  # noqa: PLC0415

        from trellis.mutate.commands import CommandStatus  # noqa: PLC0415

        if drafted is None:
            return
        succeeded = sum(1 for r in results if r.status is CommandStatus.SUCCESS)
        if succeeded and succeeded == len(results):
            return
        statuses = Counter(str(r.status) for r in results)
        by_status = ", ".join(f"{name} {n}" for name, n in sorted(statuses.items()))
        outcome = f"{succeeded} of {len(results)} command(s) succeeded ({by_status})"
        reasons = _rejection_reasons(results)
        if reasons:
            outcome = f"{outcome}; rejection_reason {reasons}"
        if succeeded:
            _emit_entities_not_written(
                registry,
                doc_id=doc_id,
                drafted=drafted,
                outcome=outcome,
                error_class="EntitiesPartiallyWritten",
                failure_kind=PARTIAL_WRITE_KIND,
                commands=(succeeded, len(results) - succeeded),
            )
            return
        if _all_policy_denied(results):
            # A denial is a decision, not a loss (#1440): its own kind, kept
            # out of ``lost_extractions`` and the repair's ``--lost`` set.
            _emit_entities_not_written(
                registry,
                doc_id=doc_id,
                drafted=drafted,
                outcome=outcome,
                error_class="PolicyDenied",
                failure_kind=POLICY_DENIED_KIND,
                commands=(0, len(results)),
            )
            return
        _emit_entities_not_written(
            registry,
            doc_id=doc_id,
            drafted=drafted,
            outcome=outcome,
            error_class="EntitiesNotWritten",
        )
    except Exception:
        # GRACEFUL-DEGRADATION: telemetry about a lost write must not fail
        # the save it describes.
        logger.exception("entities_not_written_check_failed", doc_id=doc_id)


#: The tiers an ``extraction.failed`` row may name (``ExtractionTier``).
_TIERS: frozenset[str] = frozenset({"deterministic", "hybrid", "llm"})


def _emit_extractor_raised(
    registry: StoreRegistry,
    *,
    extractor: Any,
    doc_id: str,
    exc: Exception,
) -> None:
    """Write ``extractor_raised`` for a pass that raised before any draft was written.

    Only when no row already accounts for the raise
    (:func:`~trellis.extract.telemetry.failure_already_recorded`): an
    :class:`~trellis.extract.telemetry.ExtractionFailureError` and a
    ``model_error`` raise carry their own, so a pass never gets two. Counts as
    lost. The exception's class only, never its message, which can quote the
    memory or the request. Advisory and wrapped whole, imports included, so a
    telemetry fault can never fail the save.
    """
    try:
        from trellis.extract.telemetry import (  # noqa: PLC0415
            emit_extraction_failure,
            failure_already_recorded,
        )

        if failure_already_recorded(exc, doc_id):
            return
        tier = str(getattr(extractor, "tier", "") or "")
        name = getattr(extractor, "name", None)
        emit_extraction_failure(
            event_log=registry.operational.event_log,
            extractor_id=name
            if isinstance(name, str) and name
            else type(extractor).__name__,
            extractor_tier=tier if tier in _TIERS else "llm",  # type: ignore[arg-type]
            failure_kind=EXTRACTOR_RAISED_KIND,
            source_hint="save_memory",
            document_id=doc_id,
            error_class=type(exc).__name__,
            error_excerpt="the pass raised before any draft reached the write",
        )
    except Exception:
        # GRACEFUL-DEGRADATION: telemetry about a failed extraction must not
        # fail the save it describes.
        logger.exception("extractor_raised_emit_failed", doc_id=doc_id)


def _all_policy_denied(results: list[Any]) -> bool:
    """Whether every command was REJECTED by a policy gate, and there was one.

    A batch mixing a denial with any other outcome (a store failure, a
    validation refusal, a duplicate) is not a pure decision and stays
    ``entities_not_written``.
    """
    from trellis.mutate.commands import (  # noqa: PLC0415
        POLICY_REFUSAL_REASONS,
        CommandStatus,
    )

    return bool(results) and all(
        r.status is CommandStatus.REJECTED
        and (getattr(r, "metadata", None) or {}).get("rejection_reason")
        in POLICY_REFUSAL_REASONS
        for r in results
    )


#: A ``rejection_reason`` is printed only in this shape. The executor's
#: reasons are fixed codes (``policy_violation``, ``validate``,
#: ``immutable_core``, ``handler_validate``, a store refusal's lowered
#: ``code``), but a code comes from an exception attribute, so anything not
#: shaped like one is counted rather than printed.
_REASON_CODE_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


def _rejection_reasons(results: list[Any]) -> str:
    """Distinct ``metadata["rejection_reason"]`` codes, sorted, or ``""``."""
    codes: set[str] = set()
    other = 0
    for r in results:
        metadata = getattr(r, "metadata", None) or {}
        reason = metadata.get("rejection_reason")
        if reason is None:
            continue
        if isinstance(reason, str) and _REASON_CODE_RE.fullmatch(reason):
            codes.add(reason)
        else:
            other += 1
    parts = sorted(codes)
    if other:
        parts.append(f"(other) {other}")
    return ", ".join(parts)


def _emit_entities_not_written(
    registry: StoreRegistry,
    *,
    doc_id: str,
    drafted: Any,
    outcome: str,
    error_class: str,
    failure_kind: ExtractionFailureKind = "entities_not_written",
    commands: tuple[int, int] | None = None,
) -> None:
    """Emit the batch's failure row; advisory, wrapped whole.

    ``entities_not_written`` unless the caller names another kind; only a
    named kind carries ``commands`` (``(succeeded, refused)``), so the
    ``entities_not_written`` payload keeps the keys it always had.
    """
    try:
        from trellis.extract.telemetry import (  # noqa: PLC0415
            emit_extraction_failure,
        )

        entities, edges = len(drafted.entities), len(drafted.edges)
        logger.error(
            "memory_extraction_entities_not_written",
            doc_id=doc_id,
            failure_kind=failure_kind,
            entity_drafts=entities,
            edge_drafts=edges,
            error_class=error_class,
        )
        emit_extraction_failure(
            event_log=registry.operational.event_log,
            extractor_id=drafted.extractor_used,
            extractor_tier=drafted.tier,
            failure_kind=failure_kind,
            source_hint="save_memory",
            document_id=doc_id,
            error_class=error_class,
            error_excerpt=(
                f"{entities} entity and {edges} edge draft(s) reached the "
                f"write; {outcome}"
            ),
            commands=commands,
        )
    except Exception:
        # GRACEFUL-DEGRADATION: telemetry about a lost write must not fail
        # the save it describes.
        logger.exception("entities_not_written_emit_failed", doc_id=doc_id)


def _emit_judged_extractions(
    registry: StoreRegistry,
    *,
    result: Any,
    batch: Any,
    results: list[Any],
    doc_id: str,
) -> None:
    """Emit only LLM draft records proven to match successful fresh mints."""
    from collections import Counter  # noqa: PLC0415

    from trellis.core.memory_op_judged import emit_memory_op_judged  # noqa: PLC0415
    from trellis.extract.telemetry import emit_extraction_failure  # noqa: PLC0415
    from trellis.mutate.commands import CommandStatus, Operation  # noqa: PLC0415
    from trellis.schemas.memory_op import (  # noqa: PLC0415
        InputDigest,
        JudgedOpType,
        SubjectRef,
    )

    event_log = registry.operational.event_log
    record_counts = Counter(
        (record.entity_type, record.name) for record in result.judged_drafts
    )
    successful_mints: dict[tuple[str, str], list[str]] = {}
    for command, command_result in zip(batch.commands, results, strict=True):
        if (
            command.operation is not Operation.ENTITY_CREATE
            or command_result.status is not CommandStatus.SUCCESS
            or "entity_id" in command.args
            or not command_result.created_id
        ):
            continue
        entity_type = command.args.get("entity_type")
        name = command.args.get("name")
        if isinstance(entity_type, str) and isinstance(name, str):
            successful_mints.setdefault((entity_type, name), []).append(
                command_result.created_id
            )

    for record in result.judged_drafts:
        key = (record.entity_type, record.name)
        created_ids = successful_mints.get(key, [])
        if record_counts[key] != 1 or len(created_ids) != 1:
            logger.error(
                "judged_op_correlation_failed",
                doc_id=doc_id,
                entity_type=record.entity_type,
                entity_name=record.name,
                matching_records=record_counts[key],
                matching_successes=len(created_ids),
            )
            emit_extraction_failure(
                event_log=event_log,
                extractor_id=result.extractor_used,
                extractor_tier=result.tier,
                failure_kind="judged_op_correlation_failed",
                source_hint="save_memory",
                document_id=doc_id,
                source_excerpt_hash=record.input_hash,
                model=record.model_id,
                error_class="JudgedOpCorrelationFailed",
                error_excerpt=(
                    "LLM-judged draft did not map uniquely to a successful fresh mint"
                ),
            )
            continue

        entity_id = created_ids[0]
        emit_memory_op_judged(
            event_log,
            op_type=JudgedOpType.EXTRACTION,
            source="save_memory.extract",
            model_id=record.model_id,
            input_digest=InputDigest(
                hash=record.input_hash,
                length=record.input_length,
                source_refs=[doc_id],
            ),
            decision=record.entity_type,
            confidence=record.confidence,
            subject_ref=SubjectRef(ref_type="entity", ref_id=entity_id),
        )


def _count_created(results: list[Any]) -> tuple[int, int]:
    """Count SUCCESS ENTITY_CREATE / LINK_CREATE outcomes in a batch."""
    from trellis.mutate.commands import CommandStatus, Operation  # noqa: PLC0415

    entities = sum(
        1
        for r in results
        if r.operation == Operation.ENTITY_CREATE and r.status == CommandStatus.SUCCESS
    )
    edges = sum(
        1
        for r in results
        if r.operation == Operation.LINK_CREATE and r.status == CommandStatus.SUCCESS
    )
    return (entities, edges)


def _graph_alias_resolver(registry: StoreRegistry) -> Callable[[str], list[str]]:
    """Name→entity-id resolver over the graph store.

    Delegates to :func:`trellis.extract.entity_resolution.build_name_alias_resolver`,
    the same builder the MCP ``save_memory`` path uses: indexed
    ``entity_aliases`` lookup first, then a bounded read-only fallback scan.
    Governed entity writes and the governed backfill maintain the index.

    A store failure during the scan stays soft here — a bulk ingest must
    not die because one mention could not be resolved.
    """
    return build_name_alias_resolver(registry.knowledge.graph_store)
