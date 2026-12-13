"""``trellis extract refresh`` — re-run an extractor and diff vs prior state.

Two invocation forms:

* ``trellis extract refresh --source <name>`` looks up ``<name>`` in a
  ``sources.yaml`` registry and runs the matching extractor. The default
  registry location is ``./sources.yaml`` relative to the current working
  directory; override with ``--sources-file``.
* ``trellis extract refresh --type <type> --path <path>`` runs the
  extractor for ``--type`` directly against ``--path`` without consulting
  any registry. Useful for one-shot operator commands.

For each entity the refresh touches, the CLI computes a property-level
diff against the entity's state immediately before the refresh and emits
a :attr:`~trellis.stores.base.event_log.EventType.TAGS_REFRESHED` event
with the structured before/after payload. Agents watching the EventLog
read these events to know which cached pack content is stale.

Trellis is not an orchestrator — this CLI is invoked from your existing
scheduler (cron, GitHub Actions, Airflow, K8s CronJob). See
[freshness-and-curation.md](../../docs/agent-guide/freshness-and-curation.md).
"""

from __future__ import annotations

import asyncio
import json
import sys
from datetime import timedelta
from pathlib import Path
from typing import Any

import structlog
import typer
from rich.markup import escape

from trellis.core.base import utc_now
from trellis.core.error_sanitize import sanitized_error_payload
from trellis.core.write_config import knowledge_link_or_mint_enabled
from trellis.errors import TrellisError, ValidationError
from trellis.extract.commands import (
    batch_draft_counts,
    reconcile_node_roles,
    result_to_batch,
)
from trellis.extract.dispatcher import ExtractionDispatcher
from trellis.extract.registry import ExtractorRegistry
from trellis.extract.sources import SourceEntry, load_sources
from trellis.extract.trace_ingest_hook import extract_trace_batch
from trellis.logging import (
    configure_stderr_logging,
    install_asyncio_withholding,
    install_crash_withholding,
    write_withheld_crash_or_marker,
)
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import CommandResult, CommandStatus
from trellis.schemas.extraction import ExtractionResult
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.exit_codes import (
    EXIT_INTERNAL,
    BatchOutcome,
    batch_outcome,
    refusal_exit_code,
)
from trellis_cli.output import build_console, emit_json
from trellis_cli.stores import _get_registry

_logger = structlog.get_logger(__name__)

extract_app = typer.Typer(no_args_is_help=True)
console = build_console()


# Registry of built-in extractor types. Plugin-loaded extractors are
# resolved via the entry-points group ``trellis.extractors`` at runtime;
# this mapping handles the in-tree references the CLI ships with.
def _resolve_extractor(
    extractor_type: str,
    *,
    max_columns_per_table: int | None = None,
    unity_catalog_scope: str | None = None,
) -> object:
    """Instantiate the extractor whose ``supported_sources`` claims ``extractor_type``.

    Built-ins live in ``trellis_workers.extract`` and ``trellis.extract``;
    third-party extractors register themselves via ``trellis.extractors``
    entry points and are discovered automatically.

    ``max_columns_per_table`` is the Unity Catalog column cap and
    ``unity_catalog_scope`` the OpenLineage extractor's symlink scope; any other
    extractor refuses either rather than ignoring it.
    """
    registry = ExtractorRegistry()
    registry.load_entry_points()
    # Built-ins not yet entry-point-registered get added explicitly.
    try:
        from trellis_workers.extract import (  # noqa: PLC0415
            DbtManifestExtractor,
            OpenLineageExtractor,
            UnityCatalogExtractor,
        )

        for ext in (
            DbtManifestExtractor(),
            OpenLineageExtractor(),
            UnityCatalogExtractor(),
        ):
            if registry.get(ext.name) is None:
                registry.register(ext)  # type: ignore[arg-type]
    except ImportError as exc:
        # ``trellis_workers`` is an optional install (`pip install
        # trellis-ai[workers]`). Documented graceful degradation: the
        # CLI still resolves entry-point-registered extractors when
        # the workers extras aren't installed. Log at ``debug`` so
        # the missing-extras path is recoverable from structured logs
        # without raising on minimal installs.
        _logger.debug(
            "extract_refresh_workers_extras_missing",
            error=str(exc),
        )

    candidates = registry.candidates_for(extractor_type)
    if candidates:
        chosen = candidates[0]
        chosen_name = getattr(chosen, "name", None)
        if max_columns_per_table is not None and chosen_name != "unity_catalog":
            msg = "--max-columns-per-table applies only to the unity-catalog type."
            raise typer.BadParameter(msg)
        if unity_catalog_scope is not None and chosen_name != "openlineage":
            msg = "--unity-catalog-scope applies only to the openlineage type."
            raise typer.BadParameter(msg)
        if max_columns_per_table is not None:
            from trellis_workers.extract import UnityCatalogExtractor  # noqa: PLC0415

            return UnityCatalogExtractor(max_columns_per_table=max_columns_per_table)
        if unity_catalog_scope is not None:
            from trellis_workers.extract import OpenLineageExtractor  # noqa: PLC0415
            from trellis_workers.extract.unity_catalog_identity import (  # noqa: PLC0415
                explicit_scope,
            )

            try:
                scope = explicit_scope(unity_catalog_scope)
            except ValueError as exc:
                msg = f"--unity-catalog-scope {exc}."
                raise typer.BadParameter(msg) from None
            return OpenLineageExtractor(unity_catalog_scope=scope)
        return chosen
    available_sources = sorted(
        {s for name in registry.names() for s in registry.get(name).supported_sources}  # type: ignore[union-attr]
    )
    msg = (
        f"No extractor registered for type {extractor_type!r}. "
        f"Registered sources: {available_sources}"
    )
    raise typer.BadParameter(msg)


def _read_unity_catalog_json(path: Path) -> Any:
    """One Unity Catalog export file: a JSON document, else one object per line."""
    try:
        text = path.read_text(encoding="utf-8").strip()
    except (OSError, UnicodeDecodeError) as exc:
        msg = f"Cannot read {path}: {type(exc).__name__}"
        raise typer.BadParameter(msg) from None
    if not text:
        msg = f"Input file is empty: {path}"
        raise typer.BadParameter(msg)
    too_deep = f"{path} is nested too deeply to read"
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    except RecursionError:
        raise typer.BadParameter(too_deep) from None
    rows: list[Any] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            msg = f"{path} is not valid JSON (line {number} does not parse)"
            raise typer.BadParameter(msg) from None
        except RecursionError:
            msg = f"{too_deep} (line {number})"
            raise typer.BadParameter(msg) from None
    return rows


def _read_unity_catalog_input(path: Path) -> Any:
    """Read a Unity Catalog export: one file, or every ``*.json`` in a directory.

    A directory is read in file-name order into one list of documents.
    Anything unreadable, or readable but not a Unity Catalog export, is a
    typed refusal (``typer.BadParameter``) that names the path and a position,
    never the content.
    """
    from trellis_workers.extract.unity_catalog import check_input  # noqa: PLC0415

    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".json")
        if not files:
            msg = f"No .json files in directory: {path}"
            raise typer.BadParameter(msg)
        raw: Any = [_read_unity_catalog_json(p) for p in files]
    else:
        raw = _read_unity_catalog_json(path)
    try:
        check_input(raw)
    except ValidationError as exc:
        msg = f"{path}: {exc}"
        raise typer.BadParameter(msg) from None
    return raw


def _read_raw_input(path: Path, source_type: str) -> Any:
    """Parse an extractor input file based on the source type.

    dbt manifests are a single JSON object; OpenLineage events are either
    a JSON array or NDJSON. Other extractors are responsible for
    documenting their accepted input shapes — they receive the parsed
    JSON when the file is JSON-shaped, otherwise the raw text.
    """
    if source_type == "unity-catalog":
        return _read_unity_catalog_input(path)
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        msg = f"Input file is empty: {path}"
        raise typer.BadParameter(msg)
    if source_type == "openlineage":
        if text.startswith("["):
            return json.loads(text)
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def _snapshot_entities(
    registry: StoreRegistry, entity_ids: list[str]
) -> dict[str, dict[str, Any] | None]:
    """Read the current state of each entity_id from the graph store.

    Returns a dict mapping entity_id to the latest node row (or ``None``
    when the entity hasn't been ingested yet). Caller passes the post-
    snapshot through the same function to compute the diff.
    """
    graph = registry.knowledge.graph_store
    snapshot: dict[str, dict[str, Any] | None] = {}
    for entity_id in entity_ids:
        try:
            snapshot[entity_id] = graph.get_node(entity_id)
        except (RuntimeError, OSError, ValueError, KeyError, LookupError) as exc:
            # Backend errors are non-fatal for the diff path. We just
            # report missing snapshot for that id and continue. Log
            # at ``debug`` so the missing-snapshot signal is
            # recoverable from structured logs without spamming the
            # CLI summary. The catch tuple is enumerated (not bare
            # ``Exception``) so the silent-fallback audit treats
            # this as a guard.
            _logger.debug(
                "extract_refresh_snapshot_get_node_failed",
                entity_id=entity_id,
                error_type=type(exc).__name__,
                error=str(exc),
            )
            snapshot[entity_id] = None
    return snapshot


def _property_diff(
    before: dict[str, Any] | None,
    after: dict[str, Any] | None,
) -> dict[str, Any]:
    """Compute the property-level diff between two node snapshots.

    Returns ``{}`` when nothing changed. The diff structure:

    .. code-block:: python

        {
            "added": {"key": value, ...},      # keys only in after
            "removed": {"key": value, ...},    # keys only in before
            "changed": {"key": [before, after], ...},
            "new_entity": True,                # before snapshot was None
            "deleted_entity": True,            # after snapshot is None
        }
    """
    before_props = (before or {}).get("properties") or {}
    after_props = (after or {}).get("properties") or {}

    if before is None and after is not None:
        return {"new_entity": True, "added": dict(after_props)}
    if after is None and before is not None:
        return {"deleted_entity": True, "removed": dict(before_props)}
    if before is None and after is None:
        return {}

    added: dict[str, Any] = {}
    removed: dict[str, Any] = {}
    changed: dict[str, list[Any]] = {}

    for key, val in after_props.items():
        if key not in before_props:
            added[key] = val
        elif before_props[key] != val:
            changed[key] = [before_props[key], val]
    removed = {key: val for key, val in before_props.items() if key not in after_props}

    if not added and not removed and not changed:
        return {}
    diff: dict[str, Any] = {}
    if added:
        diff["added"] = added
    if removed:
        diff["removed"] = removed
    if changed:
        diff["changed"] = changed
    return diff


def _emit_refresh_event(
    registry: StoreRegistry,
    entity_id: str,
    entity_type: str,
    diff: dict[str, Any],
    *,
    source_name: str,
    extractor_used: str,
) -> None:
    """Fail-soft TAGS_REFRESHED emission with the structural diff payload."""
    try:
        registry.operational.event_log.emit(
            EventType.TAGS_REFRESHED,
            source=f"extract.refresh:{source_name}",
            entity_id=entity_id,
            entity_type=entity_type,
            payload={
                "extractor_used": extractor_used,
                "source_name": source_name,
                "diff": diff,
            },
        )
    except (RuntimeError, OSError, ValueError) as exc:
        # Documented graceful degradation: EventLog writes during a
        # refresh are best-effort — operators can still consume the
        # CLI summary if the audit channel is down (the structured
        # log below preserves the failure for forensic correlation).
        # The catch tuple is enumerated (not bare ``Exception``) so
        # the silent-fallback audit treats this as a guard.
        _logger.exception(
            "extract_refresh_emit_failed",
            entity_id=entity_id,
            source_name=source_name,
            error_type=type(exc).__name__,
        )


def _command_counts(results: list[CommandResult]) -> dict[str, int]:
    """Count a run's command results by status, under the REST extract route's names."""
    return {
        "succeeded": sum(1 for r in results if r.status == CommandStatus.SUCCESS),
        "failed": sum(1 for r in results if r.status == CommandStatus.FAILED),
        "rejected": sum(1 for r in results if r.status == CommandStatus.REJECTED),
        "duplicates": sum(1 for r in results if r.status == CommandStatus.DUPLICATE),
    }


def _print_results(
    results: list[CommandResult], first: CommandResult | None, *, width: int
) -> None:
    """Print a run's command counts, then *first*, its first failure, if any."""
    counts = _command_counts(results)
    console.print(
        f"  {'Commands:':<{width}}{counts['succeeded']} succeeded, "
        f"{counts['failed']} failed, {counts['rejected']} rejected, "
        f"{counts['duplicates']} duplicates"
    )
    if first is not None:
        console.print(
            f"  [yellow]{counts['failed'] + counts['rejected']} failed or "
            f"rejected; first: {escape(first.message)}[/yellow]",
            soft_wrap=True,
        )


def _run_refresh(
    registry: StoreRegistry,
    *,
    extractor: object,
    raw_input: Any,
    source_hint: str,
    source_name: str,
) -> tuple[dict[str, Any], list[CommandResult]]:
    """Core refresh logic: extract, snapshot, execute, diff, emit.

    Returns a summary dict suitable for direct JSON serialization, and the
    batch's command results.
    """
    ext_registry = ExtractorRegistry()
    ext_registry.register(extractor)  # type: ignore[arg-type]
    dispatcher = ExtractionDispatcher(
        ext_registry, event_log=registry.operational.event_log
    )

    result: ExtractionResult = asyncio.run(
        dispatcher.dispatch(raw_input, source_hint=source_hint),
    )
    entity_ids = [e.entity_id for e in result.entities if e.entity_id]
    entity_types = {e.entity_id: e.entity_type for e in result.entities if e.entity_id}

    before_snapshot = _snapshot_entities(registry, entity_ids)
    batch = result_to_batch(
        result,
        requested_by=f"cli:extract-refresh:{source_name}",
        bind_identity=knowledge_link_or_mint_enabled(registry),
    )
    executor = build_curate_executor(
        registry,
        clearance="restricted",  # trusted: operator CLI
    )
    results = executor.execute_batch(batch)
    after_snapshot = _snapshot_entities(registry, entity_ids)

    new_entities = 0
    changed_entities = 0
    unchanged_entities = 0
    diffs: list[dict[str, Any]] = []

    for entity_id in entity_ids:
        diff = _property_diff(
            before_snapshot.get(entity_id), after_snapshot.get(entity_id)
        )
        if not diff:
            unchanged_entities += 1
            continue
        if diff.get("new_entity"):
            new_entities += 1
        else:
            changed_entities += 1
        diffs.append(
            {
                "entity_id": entity_id,
                "entity_type": entity_types.get(entity_id, ""),
                "diff": diff,
            }
        )
        _emit_refresh_event(
            registry,
            entity_id,
            entity_types.get(entity_id, ""),
            diff,
            source_name=source_name,
            extractor_used=result.extractor_used,
        )

    summary: dict[str, Any] = {
        "source": source_name,
        "extractor_used": result.extractor_used,
        "tier": result.tier,
        "entities_scanned": len(entity_ids),
        "new_entities": new_entities,
        "changed_entities": changed_entities,
        "unchanged_entities": unchanged_entities,
        "edges_emitted": len(result.edges),
        # Input rows the extractor read and did not use, by reason; {} when it
        # reports none.  Not left to a log line the default CLI never prints.
        "skipped_rows": dict(result.skipped_rows),
        **_command_counts(results),
        "diffs": diffs,
    }
    # The scope an OpenLineage ``unity-catalog`` symlink was read in, so a run
    # that mismatches the catalog export's namespace can be seen in the output.
    scope = getattr(extractor, "unity_catalog_scope", None)
    if scope is not None:
        summary["unity_catalog_scope"] = scope
    return summary, results


def _refresh_entry(
    entry: SourceEntry,
    *,
    sources_root: Path,
    max_columns_per_table: int | None = None,
    unity_catalog_scope: str | None = None,
) -> tuple[dict[str, Any], list[CommandResult]]:
    """Run refresh for a single SourceEntry."""
    if entry.endpoint is not None:
        # Endpoint-form sources are pushed at the REST API, not pulled by
        # this CLI. Refusing here forces the operator to use the right
        # mechanism rather than failing silently with an empty diff.
        msg = (
            f"Source {entry.name!r} uses 'endpoint', not 'path'. "
            "Endpoint-form sources are push-driven via POST "
            "/api/v1/extract/drafts; trellis extract refresh only pulls "
            "from path-based sources."
        )
        raise typer.BadParameter(msg)
    if entry.path is None:  # pragma: no cover — XOR validator prevents this
        msg = f"Source {entry.name!r} has neither path nor endpoint."
        raise typer.BadParameter(msg)
    raw_path = Path(entry.path)
    if not raw_path.is_absolute():
        raw_path = (sources_root / raw_path).resolve()
    if not raw_path.exists():
        msg = f"Source {entry.name!r}: path {raw_path} does not exist."
        raise typer.BadParameter(msg)
    extractor = _resolve_extractor(
        entry.type,
        max_columns_per_table=max_columns_per_table,
        unity_catalog_scope=unity_catalog_scope,
    )
    raw_input = _read_raw_input(raw_path, entry.type)
    registry = _get_registry()
    return _run_refresh(
        registry,
        extractor=extractor,
        raw_input=raw_input,
        source_hint=entry.type,
        source_name=entry.name,
    )


def _refuse(
    output_format: str,
    message: str,
    *,
    style: str = "red",
    soft_wrap: bool = True,
) -> None:
    """Report a refused ``extract refresh`` on the caller's format.

    ``--format json`` gets the ``{"status": "error", "message": ...}`` object
    its neighbours emit; text keeps its Rich line. The exit stays at each call
    site, below this branch, so both formats reach it
    (``tests/unit/test_format_exit_parity_rule.py``).
    """
    if output_format == "json":
        emit_json({"status": "error", "message": message})
    else:
        console.print(f"[{style}]{escape(message)}[/{style}]", soft_wrap=soft_wrap)


@extract_app.command("refresh")
def refresh(  # noqa: PLR0912, PLR0915 - CLI dispatch with explicit branching by intent
    source: str | None = typer.Option(
        None,
        "--source",
        help="Source name from sources.yaml. Mutually exclusive with --type.",
    ),
    extractor_type: str | None = typer.Option(
        None,
        "--type",
        help=(
            "Extractor type for one-shot invocation (e.g., 'dbt-manifest'). "
            "Requires --path. Mutually exclusive with --source."
        ),
    ),
    path: str | None = typer.Option(
        None,
        "--path",
        help="Input file path. Required with --type; ignored with --source.",
    ),
    sources_file: str = typer.Option(
        "sources.yaml",
        "--sources-file",
        help="Path to sources.yaml registry. Defaults to ./sources.yaml.",
    ),
    max_columns_per_table: int | None = typer.Option(
        None,
        "--max-columns-per-table",
        help=(
            "unity-catalog only: most column nodes minted per table "
            "(default 200). Columns past it are counted in the result as "
            "columns_over_cap."
        ),
    ),
    unity_catalog_scope: str | None = typer.Option(
        None,
        "--unity-catalog-scope",
        help=(
            "openlineage only: the scope of a 'unity-catalog' symlink, which "
            "carries no host (default 'unity_catalog'). Must equal the Unity "
            "Catalog export's namespace, or the two write different ids."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json."
    ),
) -> None:
    """Re-run an extractor and emit a diff vs prior state.

    For each entity touched by the refresh, a TAGS_REFRESHED event is
    emitted into the EventLog with the structured property diff.
    """
    if max_columns_per_table is not None and max_columns_per_table < 1:
        _refuse(
            output_format,
            "--max-columns-per-table must be at least 1.",
            soft_wrap=False,
        )
        raise typer.Exit(code=EXIT_INTERNAL)

    if (source is None) == (extractor_type is None):
        _refuse(
            output_format,
            "Specify exactly one of --source or --type.",
            soft_wrap=False,
        )
        raise typer.Exit(code=EXIT_INTERNAL)

    if extractor_type is not None and path is None:
        _refuse(output_format, "--type requires --path.", soft_wrap=False)
        raise typer.Exit(code=EXIT_INTERNAL)

    summary: dict[str, Any]
    results: list[CommandResult]
    if source is not None:
        sources_path = Path(sources_file)
        if not sources_path.exists():
            _refuse(output_format, f"sources.yaml not found: {sources_path}")
            raise typer.Exit(code=EXIT_INTERNAL)
        config = load_sources(sources_path)
        entry = config.find(source)
        if entry is None:
            _refuse(output_format, f"Source {source!r} not declared in {sources_path}")
            raise typer.Exit(code=EXIT_INTERNAL)
        if not entry.enabled:
            _refuse(
                output_format,
                f"Source {source!r} is disabled in {sources_path} — "
                "refusing to refresh. Remove enabled: false to proceed.",
                style="yellow",
            )
            raise typer.Exit(code=EXIT_INTERNAL)
        try:
            summary, results = _refresh_entry(
                entry,
                sources_root=sources_path.parent.resolve(),
                max_columns_per_table=max_columns_per_table,
                unity_catalog_scope=unity_catalog_scope,
            )
        except typer.Exit:
            raise
        except typer.BadParameter as exc:
            _refuse(output_format, str(exc))
            raise typer.Exit(code=EXIT_INTERNAL) from None
        except Exception as exc:
            if output_format == "json":
                print(json.dumps(sanitized_error_payload(exc)))
            else:
                console.print(
                    f"[red]Refresh failed: {escape(str(exc))}[/red]", soft_wrap=True
                )
            raise typer.Exit(code=EXIT_INTERNAL) from None
    else:
        # --type path
        # Expose the option relationship established by the guards to mypy.
        assert extractor_type is not None
        assert path is not None
        type_path = Path(path)
        if not type_path.exists():
            # ``_refuse`` escapes the message and soft-wraps it: Rich hard-wraps
            # at the console width, so a path under a deep temp directory would
            # otherwise come out as ``nope.jso\nn`` and the operator would copy
            # a filename with a newline in it.
            _refuse(output_format, f"Path not found: {type_path}")
            raise typer.Exit(code=EXIT_INTERNAL)
        try:
            extractor = _resolve_extractor(
                extractor_type,
                max_columns_per_table=max_columns_per_table,
                unity_catalog_scope=unity_catalog_scope,
            )
            raw_input = _read_raw_input(type_path, extractor_type)
            registry = _get_registry()
            summary, results = _run_refresh(
                registry,
                extractor=extractor,
                raw_input=raw_input,
                source_hint=extractor_type,  # type: ignore[arg-type]
                source_name=f"<adhoc:{extractor_type}>",
            )
        except typer.Exit:
            raise
        except typer.BadParameter as exc:
            _refuse(output_format, str(exc))
            raise typer.Exit(code=EXIT_INTERNAL) from None
        except Exception as exc:
            if output_format == "json":
                print(json.dumps(sanitized_error_payload(exc)))
            else:
                console.print(
                    f"[red]Refresh failed: {escape(str(exc))}[/red]", soft_wrap=True
                )
            raise typer.Exit(code=EXIT_INTERNAL) from None

    # A batch whose every command was refused or failed is a failed refresh,
    # not an "unchanged" one. A partial one names its first failure.
    outcome = batch_outcome(results, done="refreshed", name_partial=True)
    refusal = outcome.refusal
    if output_format == "json":
        # Use plain print to avoid Rich's word-wrapping on long JSON, which
        # injects newlines mid-value and breaks downstream parsers.
        print(json.dumps({**outcome.status, **summary}))
    else:
        source_name = escape(summary["source"])
        console.print(
            f"[green]Refreshed {source_name}[/green]"
            if refusal is None
            else f"[red]Refresh of {source_name} failed[/red]",
            soft_wrap=True,
        )
        console.print(f"  Extractor: {summary['extractor_used']} ({summary['tier']})")
        console.print(f"  Entities scanned:  {summary['entities_scanned']}")
        console.print(f"  New:               {summary['new_entities']}")
        console.print(f"  Changed:           {summary['changed_entities']}")
        console.print(f"  Unchanged:         {summary['unchanged_entities']}")
        console.print(f"  Edges emitted:     {summary['edges_emitted']}")
        if "unity_catalog_scope" in summary:
            console.print(
                f"  UC symlink scope:  {escape(summary['unity_catalog_scope'])}",
                soft_wrap=True,
            )
        # Counts by reason with no total: the uc_storage_* reasons count written
        # rows, not skips, and one mention can count under two reasons.
        skipped = summary["skipped_rows"]
        if skipped:
            reasons = ", ".join(f"{name}={count}" for name, count in skipped.items())
            console.print(
                f"  Skipped rows:      {escape(reasons)}",
                soft_wrap=True,
            )
        _print_results(results, outcome.first_failure, width=19)
        if summary["diffs"]:
            console.print()
            console.print("  Per-entity diffs:")
            for d in summary["diffs"]:
                console.print(
                    f"    - {escape(d['entity_id'])} ({escape(d['entity_type'])})"
                )
                diff = d["diff"]
                if diff.get("new_entity"):
                    console.print("      [cyan]new entity[/cyan]")
                for key in diff.get("added", {}):
                    console.print(f"      [green]+[/green] {escape(key)}")
                for key in diff.get("removed", {}):
                    console.print(f"      [red]-[/red] {escape(key)}", soft_wrap=True)
                for key, (b, a) in (diff.get("changed") or {}).items():
                    console.print(
                        f"      [yellow]~[/yellow] {escape(key)}: "
                        f"{escape(repr(b))} -> {escape(repr(a))}",
                        soft_wrap=True,
                    )
    if refusal is not None:
        raise typer.Exit(code=refusal_exit_code(refusal))


def _print_backfill(
    summary: dict[str, Any],
    results: list[CommandResult],
    outcome: BatchOutcome,
    *,
    since: int,
) -> None:
    """Print ``extract traces`` text output: drafts, then what the writes answered."""
    console.print(
        f"[red]Trace backfill failed ({since} days)[/red]"
        if outcome.refusal is not None
        else f"[green]Trace backfill ({since} days)[/green]",
        soft_wrap=True,
    )
    console.print(f"  Traces scanned:  {summary['traces_scanned']}")
    drafts = f"{summary['total_entities']} entities, {summary['total_edges']} edges"
    if summary["dry_run"]:
        console.print(f"  Would extract:        {drafts}")
        console.print("  [yellow]dry-run -- no mutations executed[/yellow]")
    else:
        console.print(f"  Drafts:          {drafts}")
        _print_results(results, outcome.first_failure, width=17)
    for row in summary["per_trace"]:
        if row["entities"] or row["edges"]:
            console.print(
                f"    - {escape(row['trace_id'])} ({escape(row['domain'] or '-')}): "
                f"{row['entities']} entities, {row['edges']} edges",
                soft_wrap=True,
            )


@extract_app.command("traces")
def traces(  # noqa: PLR0912 - per-format failure report, as in refresh
    since: int = typer.Option(
        7,
        "--since",
        help="Backfill traces ingested within the last N days.",
    ),
    domain: str = typer.Option(
        None,
        "--domain",
        help="Optional domain filter (matches TraceContext.domain).",
    ),
    limit: int = typer.Option(
        1000,
        "--limit",
        help="Maximum number of traces to scan.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Print drafts without executing the governed mutation batch.",
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json."
    ),
) -> None:
    """Backfill the graph from already-ingested traces.

    Iterates traces from the TraceStore (filtered by ``--since`` days and
    optional ``--domain``) and runs each through
    :func:`trellis.extract.trace_ingest_hook.extract_trace_batch` — the
    same extraction core the live ingest hook uses — then executes the
    governed batch. Reports per-trace draft counts and the batches' command
    results by status. A run whose every command was refused or failed exits
    by the first such result, as ``trellis ingest dbt-manifest`` does.

    With ``--dry-run`` the drafts are tallied and printed but no batch is
    executed -- useful to preview the graph a backfill would create.
    """
    registry = _get_registry()
    since_dt = utc_now() - timedelta(days=since)

    try:
        stored_traces = registry.operational.trace_store.query(
            domain=domain,
            since=since_dt,
            limit=limit,
        )
    except Exception as exc:
        if output_format == "json":
            print(json.dumps(sanitized_error_payload(exc)))
        else:
            console.print(
                f"[red]Trace query failed: {escape(str(exc))}[/red]", soft_wrap=True
            )
        raise typer.Exit(code=EXIT_INTERNAL) from None

    executor = build_curate_executor(
        registry,
        clearance="restricted",  # trusted: operator CLI
    )

    per_trace: list[dict[str, Any]] = []
    results: list[CommandResult] = []
    total_entities = 0
    total_edges = 0

    # An exception from the loop is reported as ``refresh`` reports its run,
    # so a ``--format json`` caller still gets JSON. A ``TrellisError``
    # passes on to the root boundary, which exits it by ``exit_code_for``;
    # this catch is for the rest, such as a driver error outside the
    # executor's handler tuple. Batches executed for earlier traces stay
    # written.
    try:
        for trace in stored_traces:
            _result, batch = extract_trace_batch(
                trace, requested_by="cli:extract-traces", registry=registry
            )
            if batch is not None and not dry_run:
                reconcile_node_roles(batch, registry.knowledge.graph_store)
            # Count the batch, not the raw result: a confidence gate can drop
            # drafts between the two, and the number reported has to be what
            # would actually be written.
            n_entities, n_edges = batch_draft_counts(batch)
            total_entities += n_entities
            total_edges += n_edges
            per_trace.append(
                {
                    "trace_id": trace.trace_id,
                    "domain": trace.context.domain,
                    "entities": n_entities,
                    "edges": n_edges,
                }
            )
            if not dry_run and batch is not None:
                results.extend(executor.execute_batch(batch))
    except (typer.Exit, TrellisError):
        raise
    except Exception as exc:
        if output_format == "json":
            print(json.dumps(sanitized_error_payload(exc)))
        else:
            console.print(
                f"[red]Trace backfill failed: {escape(str(exc))}[/red]", soft_wrap=True
            )
        raise typer.Exit(code=EXIT_INTERNAL) from None

    # The draft totals say what extraction proposed; the command counts say
    # what the writes answered. A dry run executes nothing and counts none.
    summary: dict[str, Any] = {
        "traces_scanned": len(stored_traces),
        "total_entities": total_entities,
        "total_edges": total_edges,
        **({} if dry_run else _command_counts(results)),
        "dry_run": dry_run,
        "per_trace": per_trace,
    }

    outcome = batch_outcome(results, done="backfilled", name_partial=True)
    refusal = outcome.refusal
    if output_format == "json":
        print(json.dumps({**outcome.status, **summary}))
    else:
        _print_backfill(summary, results, outcome, since=since)
    if refusal is not None:
        raise typer.Exit(code=refusal_exit_code(refusal))


def _main() -> None:
    """``python -m trellis_cli.extract_refresh``: configure logging, then run.

    Under ``trellis extract`` the root callback configures logging. Run on
    its own, nothing did, so structlog rendered its default rich traceback,
    locals included, past the withholding of a ``StoreDriverError``'s driver
    text (#1387).

    ``extract_app`` is the root group here, so the CLI's ``_BoundaryGroup``
    never sees a crash, and ``Typer.__call__`` re-installs typer's own
    ``sys.excepthook`` on every call, replacing any hook installed before
    it. So a crash whose chain prints a ``StoreDriverError`` is caught here,
    printed withheld, and exits ``1``; every other crash propagates to
    typer's rendering. If writing the withheld traceback raises, a fixed
    marker line is written in its place and the exit is still ``1`` (#1398).
    The hooks are installed as well, for threads and unraisable exceptions,
    and the asyncio filter, since the command runs its own event loop.

    ``except Exception``, never ``BaseException``: ``extract_app()`` turns a
    deliberate ``typer.Exit`` into ``SystemExit`` carrying its code, and one
    raised inside an ``except StoreDriverError`` must keep that code.
    """
    install_crash_withholding()
    install_asyncio_withholding()
    configure_stderr_logging()
    try:
        extract_app()
    except Exception as exc:
        if not write_withheld_crash_or_marker(exc):
            raise
        sys.exit(1)


if __name__ == "__main__":  # pragma: no cover
    _main()
