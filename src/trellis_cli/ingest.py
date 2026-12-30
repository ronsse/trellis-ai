"""Ingest commands -- import traces, evidence, and external sources."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any, NoReturn

import structlog
import typer
from rich.markup import escape

from trellis.classify.ingest import classify_metadata_on_write
from trellis.core.document_write import (
    TOMBSTONE_OVERWRITE_CODE,
    RedactionTombstoneError,
    put_document,
)
from trellis.core.error_sanitize import (
    sanitize_error_message,
    sanitized_error_payload,
)
from trellis.core.path_presence import path_is_present
from trellis.core.precedent_document import (
    RESERVED_DOCUMENT_ID_CODE,
    is_promoted_precedent_document,
    reserved_document_id_message,
)
from trellis.core.reserved_doc_ids import (
    RESERVED_CAPTURE_ID_CODE,
    RESERVED_TRACE_SUMMARY_ID_CODE,
    is_capture_doc_id,
    is_trace_summary_doc_id,
    reserved_capture_id_message,
    reserved_trace_summary_id_message,
)
from trellis.core.vector_metadata import resolve_vector_store
from trellis.core.write_config import knowledge_link_or_mint_enabled
from trellis.extract.commands import result_to_batch
from trellis.extract.dispatcher import ExtractionDispatcher
from trellis.extract.registry import ExtractorRegistry
from trellis.extract.trace_ingest_hook import (
    run_trace_extraction,
    trace_already_ingested,
)
from trellis.ingest_corpus.models import (
    is_chunk_doc_id,
    reserved_chunk_doc_id_message,
)
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import (
    Command,
    CommandBatch,
    CommandStatus,
    Operation,
)
from trellis.ops.domain_resolution import stamp_domain_resolution
from trellis.retrieve.embed_ingest_hook import run_embed_on_ingest
from trellis.schemas.evidence import Evidence
from trellis.schemas.extraction import ExtractionResult
from trellis.schemas.trace_repair import (
    TraceRepair,
    describe_repairs,
    validate_trace_payload,
)
from trellis.stores.registry import StoreRegistry
from trellis_cli.exit_codes import (
    EXIT_VALIDATION,
    BatchOutcome,
    batch_outcome,
    exit_code_for,
    refusal_exit_code,
)
from trellis_cli.ingest_conversations import ingest_conversations
from trellis_cli.ingest_corpus import ingest_corpus
from trellis_cli.output import build_console, emit_json
from trellis_cli.stores import _get_registry

logger = structlog.get_logger(__name__)

ingest_app = typer.Typer(no_args_is_help=True)
console = build_console()


def _fail(
    message: str,
    output_format: str,
    *,
    error_type: str = "FileNotFoundError",
    code: str | None = None,
) -> NoReturn:
    """Report *message* on the caller's chosen surface, then exit ``EXIT_VALIDATION``.

    The JSON branch is not optional. ``--format json`` is documented as
    *the* machine surface, so an error delivered as Rich prose on stdout is
    a payload the consumer cannot parse — it gets a ``JSONDecodeError``
    where it expected a structured error it could act on (#403). Four
    commands in this module reported a missing input exactly that way while
    already emitting JSON for a *parse* failure a few lines below.

    One helper rather than the same four-line branch at each site: the
    duplicated form had pushed two commands past the branch limit, which is
    the linter noticing the same thing.

    ``error_type`` is carried so this envelope matches
    :func:`~trellis.core.error_sanitize.sanitized_error_payload`, which every
    *other* JSON error in these commands uses. Without it a consumer that
    branches on ``error_type`` gets a ``KeyError`` on exactly the paths this
    change added — two error shapes out of one command. ``FileNotFoundError``
    is the name the condition would have raised under, so the value is the
    one a caller would already be matching on.

    ``code`` is the refusal's stable identifier (the ``ValidationError.code`` a
    governed write would have raised); it is added to the JSON envelope only
    when given, so the existing missing-file envelope is unchanged.
    """
    if output_format == "json":
        envelope: dict[str, str] = {
            "status": "error",
            "error_type": error_type,
            "message": message,
        }
        if code is not None:
            envelope["code"] = code
        emit_json(envelope)
    else:
        console.print(f"[red]{escape(message)}[/red]", soft_wrap=True)
    raise typer.Exit(code=EXIT_VALIDATION)


ingest_app.command("corpus")(ingest_corpus)
ingest_app.command("conversations")(ingest_conversations)


def _print_repairs(repairs: list[TraceRepair]) -> None:
    """Say what the boundary repaired in an accepted trace; nothing if nothing."""
    if repairs:
        console.print(f"  {describe_repairs(repairs)}", markup=False)


@ingest_app.command("trace")
def ingest_trace(
    file: str = typer.Argument(None, help="Path to trace JSON file, or '-' for stdin"),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Ingest a trace from a JSON file or stdin."""
    # Read, parse and validate: a file that exists but cannot be read is
    # input the caller must fix, like one that does not parse.
    path = None if file == "-" or file is None else Path(file)
    if path is not None and not path_is_present(path):
        _fail(f"File not found: {file}", output_format)
    try:
        raw = sys.stdin.read() if path is None else path.read_text()
        data = json.loads(raw)
        trace, repairs = validate_trace_payload(data)
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]Invalid trace: {escape(str(exc))}[/red]", soft_wrap=True
            )
        raise typer.Exit(code=EXIT_VALIDATION) from None

    # Persist via the governed mutation pipeline
    registry = _get_registry()
    # Recording only: ``context.domain`` is stored as sent.
    trace, _ = stamp_domain_resolution(registry, trace)
    executor = build_curate_executor(
        registry,
        clearance="restricted",  # trusted: operator CLI
    )
    # Read before the write: the handler answers a stored trace_id as a
    # success that stores nothing, and only its message says which.
    already_ingested = trace_already_ingested(registry, trace.trace_id)
    result = executor.execute(
        Command(
            operation=Operation.TRACE_INGEST,
            args={"trace": trace},
            target_id=trace.trace_id,
            target_type="trace",
            requested_by="cli:ingest-trace",
        )
    )
    if result.status != CommandStatus.SUCCESS:
        if output_format == "json":
            error_payload = {
                "status": "error",
                "message": sanitize_error_message(result.message),
            }
            emit_json(error_payload)
        else:
            console.print(
                f"[red]Failed to ingest trace: {escape(result.message)}[/red]",
                soft_wrap=True,
            )
        raise typer.Exit(code=refusal_exit_code(result))

    # One health row for a trace the boundary repaired (advisory, wrapped
    # whole inside: the write has already landed). Imported here, not at module
    # level, so every other ``trellis`` command does not pay for write_health.
    from trellis.ops.write_health import record_trace_coercion  # noqa: PLC0415

    record_trace_coercion(
        registry,
        tool="cli:ingest-trace",
        repairs=repairs,
        trace_id=result.created_id or trace.trace_id,
    )

    # Feature-flagged post-ingest trace->graph extraction
    # (TRELLIS_ENABLE_TRACE_EXTRACTION=1). Runs the deterministic
    # TraceExtractor through the governed MutationExecutor, and not when the
    # read above found the trace_id stored: a duplicate's agent and artifacts
    # would land on the stored trace's node. Never blocks ingest success --
    # failures are logged and swallowed inside the hook.
    extraction = (
        None
        if already_ingested
        else run_trace_extraction(registry, trace, requested_by="cli:ingest-trace")
    )

    if output_format == "json":
        payload: dict[str, object] = {
            "status": "ingested",
            "trace_id": trace.trace_id,
            "source": trace.source,
            "intent": trace.intent,
            "already_ingested": already_ingested,
        }
        payload.update({"repairs": list(repairs)} if repairs else {})
        if extraction is not None:
            payload["extraction"] = extraction
        emit_json(payload)
    elif already_ingested:
        console.print(
            f"[yellow]Trace already ingested[/yellow]: {escape(trace.trace_id)}"
        )
        console.print("  Traces are immutable: nothing was stored or extracted.")
    else:
        console.print(f"[green]Trace ingested[/green]: {escape(trace.trace_id)}")
        _print_repairs(repairs)
        console.print(f"  Source: {trace.source}")
        console.print(f"  Intent: {trace.intent}", markup=False, highlight=False)
        if extraction is not None and extraction.get("executed"):
            console.print(
                f"  Extracted: {extraction['entities']} entities, "
                f"{extraction['edges']} edges"
            )


@ingest_app.command("evidence")
def ingest_evidence(
    file: str = typer.Argument(..., help="Path to evidence JSON file"),
    reingest_redacted: bool = typer.Option(
        False,
        "--reingest-redacted",
        help=(
            "Write over a document id that a redaction blanked. Without it "
            "the write is refused, so a redaction is not undone by accident."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Ingest evidence from a JSON file."""
    path = Path(file)
    if not path_is_present(path):
        _fail(f"File not found: {file}", output_format)

    try:
        data = json.loads(path.read_text())
        evidence = Evidence.model_validate(data)
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]Invalid evidence: {escape(str(exc))}[/red]", soft_wrap=True
            )
        raise typer.Exit(code=EXIT_VALIDATION) from None

    # The same refusal ``EvidenceIngestHandler`` makes: this command writes
    # through ``put_document`` directly, so without it a file could name a row
    # inside the reserved precedent namespace.
    if is_promoted_precedent_document(evidence.evidence_id):
        _fail(
            reserved_document_id_message("evidence_id", evidence.evidence_id),
            output_format,
            error_type="ValidationError",
            code=RESERVED_DOCUMENT_ID_CODE,
        )
    # And the one it makes for a minted chunk id (#1008).
    if is_chunk_doc_id(evidence.evidence_id):
        _fail(
            reserved_chunk_doc_id_message("evidence_id", evidence.evidence_id),
            output_format,
            error_type="ValidationError",
            code=RESERVED_DOCUMENT_ID_CODE,
        )
    # And the trace embed worker's summary namespace (#1054): a row there makes
    # the trace it names look already embedded.
    if is_trace_summary_doc_id(evidence.evidence_id):
        _fail(
            reserved_trace_summary_id_message("evidence_id", evidence.evidence_id),
            output_format,
            error_type="ValidationError",
            code=RESERVED_TRACE_SUMMARY_ID_CODE,
        )
    # And the session-capture sweep's (#1448). This command's write carries
    # no lifecycle, the one change the handler accepts there, so any id under
    # the prefix is refused, whether or not a row exists.
    if is_capture_doc_id(evidence.evidence_id):
        _fail(
            reserved_capture_id_message("evidence_id", evidence.evidence_id),
            output_format,
            error_type="ValidationError",
            code=RESERVED_CAPTURE_ID_CODE,
        )

    # Persist to document store
    registry = _get_registry()
    try:
        put_document(
            registry.knowledge.document_store,
            resolve_vector_store(registry),
            evidence.evidence_id,
            evidence.content or "",
            {
                "evidence_type": evidence.evidence_type,
                "source_origin": evidence.source_origin,
                # The link was accepted and never stored (#1250).
                **({"uri": evidence.uri} if evidence.uri else {}),
            },
            preserve_updated_at=False,
            reingest_redacted=reingest_redacted,
        )
    except RedactionTombstoneError as exc:
        # Refused before anything was written; the id is still a tombstone.
        _fail(
            exc.message,
            output_format,
            error_type="ValidationError",
            code=exc.code,
        )

    if output_format == "json":
        emit_json(
            {
                "status": "ingested",
                "evidence_id": evidence.evidence_id,
                "evidence_type": evidence.evidence_type,
            }
        )
    else:
        console.print(
            f"[green]Evidence ingested[/green]: {escape(evidence.evidence_id)}"
        )
        console.print(f"  Type: {evidence.evidence_type}")


# ---------------------------------------------------------------------------
# Extraction pipeline helpers
# ---------------------------------------------------------------------------


def _run_extraction(
    registry: StoreRegistry,
    *,
    extractor: object,
    raw_input: object,
    source_hint: str,
) -> ExtractionResult:
    """Register the extractor, dispatch, and return the result."""
    ext_registry = ExtractorRegistry()
    ext_registry.register(extractor)  # type: ignore[arg-type]
    dispatcher = ExtractionDispatcher(
        ext_registry, event_log=registry.operational.event_log
    )
    return asyncio.run(
        dispatcher.dispatch(raw_input, source_hint=source_hint),
    )


def _execute_batch(
    registry: StoreRegistry,
    batch: CommandBatch,
) -> tuple[int, int, BatchOutcome]:
    """Submit the batch and return ``(nodes_created, edges_created, outcome)``.

    ``outcome`` reads the results by :func:`batch_outcome`, so a partial
    refusal or an empty batch exits 0.
    """
    results = build_curate_executor(
        registry,
        clearance="restricted",  # trusted: operator CLI
    ).execute_batch(batch)
    nodes = sum(
        1
        for r in results
        if r.operation == Operation.ENTITY_CREATE and r.status == CommandStatus.SUCCESS
    )
    edges = sum(
        1
        for r in results
        if r.operation == Operation.LINK_CREATE and r.status == CommandStatus.SUCCESS
    )
    return nodes, edges, batch_outcome(results, done="ingested")


def _index_dbt_descriptions(
    registry: StoreRegistry,
    result: ExtractionResult,
) -> tuple[int, int | None, int]:
    """Index dbt model descriptions into the document store.

    A dbt-specific side-channel that used to live inside the worker's
    ``load()`` override. Returns ``(documents_written, embedded,
    skipped_redacted)``, where ``embedded`` is ``None`` when
    ``TRELLIS_ENABLE_EMBED_ON_INGEST`` is off — which is the default, and is
    not a fault.

    A description whose ``dbt:<id>`` row is a redaction tombstone is skipped
    and counted in ``skipped_redacted`` (#1034): ``put_document`` refuses the
    write, and a manifest that still describes a redacted model is a known
    state, not a failure. It never reaches the embed hook and is not in
    ``documents_written``. Only the overwrite refusal is skipped; any other
    error propagates.

    Tagged through the same seam the MCP / REST single-document writes use
    (#568, first half): deterministic, inline, flag-gated on
    ``TRELLIS_ENABLE_CLASSIFY_ON_INGEST`` and fail-soft, so the worst case is
    an untagged write rather than a failed ingest. ``source_system`` is what
    makes it worth doing at all and is written for that reason:
    ``SourceSystemClassifier`` maps ``"dbt"`` onto the ``technical_pattern`` /
    ``reference`` affinities that ``TierMapper`` reads *before* falling back
    to heuristics, and without that key the deterministic pipeline has almost
    nothing to say about a one-line model description — measured on four
    representative descriptions, dropping it leaves ``retrieval_affinity``
    empty and every other persisted facet unchanged. It is additive: the
    pre-existing ``"source"`` key stays, and ``source_system`` is the declared
    ``DocumentMetadata`` field the ad-hoc one was standing in for. The seam
    reads it off the mapping by documented default, so the key on the row and
    the key the classifiers see cannot drift apart.

    Embedding is the *other* half of #568, and the answer is to stop making
    this the one ingest path that decides for itself. Every other one calls
    ``run_embed_on_ingest``, which is gated on
    ``TRELLIS_ENABLE_EMBED_ON_INGEST`` and defaults **off** — so the cost
    objection this code used to record ("it would start charging this command
    for embeddings, which is a cost decision its callers have not opted
    into") is answered by the flag rather than by the call site, and
    answering it here made dbt the single ingest surface that ignores the knob
    governing exactly this decision. Routing through the hook *removes* a
    special case; it does not create one.

    Whether short, templated model descriptions belong on the semantic axis
    at all is a real question and is deliberately **not** answered here: it is
    unanswerable without a corpus (the reference deployment has ingested zero
    dbt documents, measured 2026-09-22), and if an adopter's answer is no, the
    lever is their flag. What is not defensible is the axis being unreachable
    by construction — ``KeywordSearch`` is the worst-measured axis on this
    deployment (``useful_token_fraction`` 0.0241 against the semantic axis's
    0.1069), so keyword-only is close to unreachable.
    """
    doc_store = registry.knowledge.document_store
    vector_store = resolve_vector_store(registry)
    doc_count = 0
    skipped_redacted = 0
    embedded_count = 0
    embed_ran = False
    for entity in result.entities:
        desc = entity.properties.get("description", "")
        if not desc:
            continue
        # Through ``put_document`` so the document and its vector row cannot
        # diverge (#360).
        doc_id = f"dbt:{entity.entity_id}"
        metadata: dict[str, Any] = {
            "source": "dbt",
            "source_system": "dbt",
            "node_type": entity.entity_type,
            "name": entity.properties.get("name", entity.name),
            "unique_id": entity.entity_id,
        }
        written_metadata = classify_metadata_on_write(
            metadata, desc, doc_id=doc_id, registry=registry
        )
        try:
            put_document(
                doc_store,
                vector_store,
                doc_id,
                desc,
                written_metadata,
                preserve_updated_at=False,
            )
        except RedactionTombstoneError as exc:
            if exc.code != TOMBSTONE_OVERWRITE_CODE:
                raise
            skipped_redacted += 1
            logger.warning("dbt_description_skipped_redacted", doc_id=doc_id)
            continue
        doc_count += 1
        # The same bag that was written, not one re-selected afterwards
        # (#360), and *after* the seam — the reference shape is
        # ``ingest_corpus.sync``. Fail-soft inside the hook: a broken embedder
        # never fails the ingest, and ``None`` means the flag is off rather
        # than that anything went wrong.
        outcome = run_embed_on_ingest(
            registry, doc_id, desc, written_metadata, source="cli:dbt-manifest"
        )
        if outcome is not None:
            embed_ran = True
            if outcome.get("embedded"):
                embedded_count += 1
    return doc_count, (embedded_count if embed_ran else None), skipped_redacted


def _print_dbt_counts(counts: dict[str, Any]) -> None:
    """The text-format count lines of ``ingest dbt-manifest``."""
    console.print(f"  Nodes: {counts['nodes']}")
    console.print(f"  Edges: {counts['edges']}")
    console.print(f"  Documents: {counts['documents']}")
    if counts["skipped_redacted"]:
        console.print(f"  Skipped (redacted): {counts['skipped_redacted']}")
    if counts["embedded"] is not None:
        console.print(f"  Embedded: {counts['embedded']}")
    elif counts["documents"]:
        console.print("  Embedded: not run (TRELLIS_ENABLE_EMBED_ON_INGEST is off)")


@ingest_app.command("dbt-manifest")
def ingest_dbt_manifest(
    manifest_path: str = typer.Argument(
        ..., help="Path to dbt manifest.json or project dir"
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Ingest a dbt manifest through the governed extraction pipeline."""
    path = Path(manifest_path)
    if not path_is_present(path):
        _fail(f"Path not found: {manifest_path}", output_format)

    try:
        manifest_file = path / "target" / "manifest.json" if path.is_dir() else path
        manifest = json.loads(manifest_file.read_text())
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]Could not read manifest: {escape(str(exc))}[/red]",
                soft_wrap=True,
            )
        raise typer.Exit(code=EXIT_VALIDATION) from None

    from trellis_workers.extract import DbtManifestExtractor  # noqa: PLC0415

    registry = _get_registry()
    try:
        result = _run_extraction(
            registry,
            extractor=DbtManifestExtractor(),
            raw_input=manifest,
            source_hint="dbt-manifest",
        )
        nodes, edges, outcome = _execute_batch(
            registry,
            result_to_batch(
                result,
                requested_by="cli:dbt-manifest",
                bind_identity=knowledge_link_or_mint_enabled(registry),
            ),
        )
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]dbt ingest failed: {escape(str(exc))}[/red]", soft_wrap=True
            )
        raise typer.Exit(code=exit_code_for(exc)) from None
    refusal = outcome.refusal

    doc_count, embedded, skipped_redacted = _index_dbt_descriptions(registry, result)

    # Reported, not absorbed (#410): "embedded 0 of 12" and "the embed never
    # ran" call for completely different actions, and a bare count cannot tell
    # them apart. ``embedded`` is ``None`` when the flag is off, which is the
    # default and is not a fault.
    counts: dict[str, Any] = {
        "nodes": nodes,
        "edges": edges,
        "documents": doc_count,
        "embedded": embedded,
        "skipped_redacted": skipped_redacted,
    }
    if output_format == "json":
        emit_json({**outcome.status, **counts})
    else:
        console.print(
            "[green]dbt manifest ingested[/green]"
            if refusal is None
            else f"[red]dbt ingest failed: {escape(refusal.message)}[/red]",
            soft_wrap=True,
        )
        _print_dbt_counts(counts)
    if refusal is not None:
        raise typer.Exit(code=refusal_exit_code(refusal))


def _explicit_scope_or_fail(value: str | None, output_format: str) -> str | None:
    """The normalised ``--unity-catalog-scope``, ``None`` when it was not given.

    A value that names nothing (blank, or a ``unitycatalog://`` with no host) is
    refused rather than read as the default scope: that would be the silent
    mismatch the option exists to prevent.
    """
    if value is None:
        return None
    from trellis_workers.extract.unity_catalog_identity import (  # noqa: PLC0415
        explicit_scope,
    )

    try:
        return explicit_scope(value)
    except ValueError as exc:
        _fail(
            f"--unity-catalog-scope {exc}.",
            output_format,
            error_type="ValidationError",
        )


@ingest_app.command("openlineage")
def ingest_openlineage(
    events_path: str = typer.Argument(..., help="Path to OpenLineage events JSON file"),
    unity_catalog_scope: str | None = typer.Option(
        None,
        "--unity-catalog-scope",
        help=(
            "Scope of a 'unity-catalog' symlink, which carries no host "
            "(default 'unity_catalog'). Must equal the Unity Catalog export's "
            "namespace, or the two write different ids."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Ingest OpenLineage events through the governed extraction pipeline."""
    path = Path(events_path)
    if not path_is_present(path):
        _fail(f"File not found: {events_path}", output_format)

    # Support JSON array and NDJSON — CLI owns file I/O.
    try:
        raw = path.read_text().strip()
        events: list[dict[str, object]]
        if raw.startswith("["):
            events = json.loads(raw)
        else:
            events = [json.loads(line) for line in raw.splitlines() if line.strip()]
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]Could not read events file: {escape(str(exc))}[/red]",
                soft_wrap=True,
            )
        raise typer.Exit(code=EXIT_VALIDATION) from None

    from trellis_workers.extract import OpenLineageExtractor  # noqa: PLC0415

    scope = _explicit_scope_or_fail(unity_catalog_scope, output_format)
    extractor = OpenLineageExtractor(unity_catalog_scope=scope)
    registry = _get_registry()
    try:
        result = _run_extraction(
            registry,
            extractor=extractor,
            raw_input=events,
            source_hint="openlineage",
        )
        nodes, edges, outcome = _execute_batch(
            registry,
            result_to_batch(
                result,
                requested_by="cli:openlineage",
                bind_identity=knowledge_link_or_mint_enabled(registry),
            ),
        )
    except Exception as exc:
        if output_format == "json":
            emit_json(sanitized_error_payload(exc))
        else:
            console.print(
                f"[red]OpenLineage ingest failed: {escape(str(exc))}[/red]",
                soft_wrap=True,
            )
        raise typer.Exit(code=exit_code_for(exc)) from None
    refusal = outcome.refusal

    counts = {
        "nodes": nodes,
        "edges": edges,
        "unity_catalog_scope": extractor.unity_catalog_scope,
    }
    if output_format == "json":
        emit_json({**outcome.status, **counts})
    else:
        console.print(
            "[green]OpenLineage events ingested[/green]"
            if refusal is None
            else f"[red]OpenLineage ingest failed: {escape(refusal.message)}[/red]",
            soft_wrap=True,
        )
        console.print(f"  Nodes: {counts['nodes']}")
        console.print(f"  Edges: {counts['edges']}")
        console.print(
            f"  Unity Catalog scope: {escape(extractor.unity_catalog_scope)}",
            soft_wrap=True,
        )
    if refusal is not None:
        raise typer.Exit(code=refusal_exit_code(refusal))
