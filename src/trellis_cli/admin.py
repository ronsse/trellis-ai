"""Admin commands for Trellis CLI."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import sqlite3
import stat
import time
from collections import Counter, defaultdict
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from http import HTTPStatus
from pathlib import Path
from typing import Any, NoReturn

import httpx
import structlog
import typer
from rich.markup import escape
from rich.table import Table

from trellis.core.base import utc_now
from trellis.core.error_sanitize import (
    describe_os_error,
    describe_yaml_error,
    sanitize_error_message,
)
from trellis.core.path_presence import path_is_present
from trellis.core.version import (
    STALENESS_FRESH,
    STALENESS_NOT_CHECKED,
    STALENESS_STALE,
    STALENESS_UNRESOLVED,
    StampStaleness,
    resolve_stamp_staleness,
)
from trellis.core.write_config import (
    MEMORY_EXTRACTION_FLAG,
    TRUTHY,
    WriteBehaviourConfig,
    resolve_overridden_by,
)
from trellis.core.write_provenance import build_write_provenance
from trellis.errors import (
    BackendNotInstalledError,
    ConfigError,
    StoreError,
    StoreWriteRefusedError,
    TrellisError,
)
from trellis.llm.routing import LLMConsumer, LLMRoute, LLMRoutingError
from trellis.schedule.catalog import JOB_CATALOG
from trellis.stores.base.event_log import EventLog, EventType
from trellis.stores.settings_store import load_settings_values
from trellis_cli._meta_wiring import wrap_cli_meta_analysis
from trellis_cli.claude_integration import get_skills_target_dir, install_skills
from trellis_cli.config import (
    TrellisConfig,
    get_config_dir,
    get_data_dir,
    get_default_data_dir,
)
from trellis_cli.exit_codes import EXIT_INTERNAL, EXIT_OK, EXIT_STORE, EXIT_VALIDATION
from trellis_cli.output import active_output_format, build_console, emit_json
from trellis_cli.prompts import (
    DEFAULT_VARIANT,
    PROMPT_VARIANTS,
    agent_rule_text,
    load_prompt,
)
from trellis_cli.stores import (
    _get_registry,
    get_document_store,
    get_event_log,
    get_graph_store,
    get_schedule_store,
    get_trace_store,
)

# API-key env vars the memory-extraction doctor checks for. The flag name
# and its truthy spellings are imported from ``trellis.core.write_config``
# above, so this surface cannot drift from the code path it reports on.
_LLM_API_KEY_ENVS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY")

# Commented-out ``llm:`` block appended to a freshly-initialized
# ``config.yaml`` so operators have an in-place template for enabling
# the memory-extraction pipeline. Uncomment + fill to activate; keep
# secrets out of the file by preferring ``api_key_env`` over ``api_key``.
_LLM_CONFIG_TEMPLATE = """
# llm:
#   # LLM provider for memory extraction + enrichment workers.
#   # Enabling this block unlocks the AliasMatch + LLMExtractor pipeline
#   # in MCP save_memory when TRELLIS_ENABLE_MEMORY_EXTRACTION=1 is also set.
#   provider: openai              # or "anthropic"
#   api_key_env: OPENAI_API_KEY   # env var name (preferred — keeps secrets out of file)
#   # api_key: sk-...             # OR literal value (discouraged)
#   model: gpt-4o-mini            # default model for generate() calls
#   # base_url: https://...       # optional, for proxies / self-hosted
#   # embedding:                  # optional sub-block; inherits provider/key from llm
#   #   provider: openai
#   #   model: text-embedding-3-small
"""

# Commented-out ``classify:`` block appended to a freshly-initialized
# ``config.yaml``. Lets an operator register a custom retrieval domain by
# editing config alone — the ingestion pipeline (built via
# ``StoreRegistry.build_ingestion_pipeline``) merges these over the built-in
# domain keyword defaults, config winning on key collision. Domains stay free
# strings; only reserved policy namespaces (sensitivity, regulatory, lifecycle,
# jurisdiction, authority, retention, redaction) are rejected. See
# docs/agent-guide/tagging-for-retrieval.md.
_CLASSIFY_CONFIG_TEMPLATE = """
# classify:
#   # Seed the keyword -> domain map for the deterministic ingestion pipeline.
#   # Each domain maps to keywords; an item is tagged with the domain when at
#   # least two of its keywords appear in the content. These MERGE over the
#   # built-in defaults (data-pipeline, infrastructure, api, frontend, backend,
#   # ml-ops, security, testing, observability) — a colliding key replaces the
#   # built-in keyword list for that domain.
#   domain_keywords:
#     payments:
#       - stripe
#       - invoice
#       - chargeback
#       - refund
#     compliance-workflow:
#       - audit
#       - attestation
#       - soc2
#       - evidence
"""

admin_app = typer.Typer(no_args_is_help=True)
console = build_console()
logger = structlog.get_logger(__name__)


@admin_app.command()
def init(
    data_dir: str = typer.Option(None, help="Custom data directory path"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing config"),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Initialize Trellis stores and configuration."""
    config_dir = get_config_dir()
    config_path = config_dir / "config.yaml"

    if config_path.exists() and not force:
        # The stores guard sends an operator here, so recreate the stores
        # dir it checks if that is missing. config.yaml itself is never
        # touched without --force.
        stores_dir = get_data_dir() / "stores"
        stores_created = not stores_dir.exists()
        if stores_created:
            stores_dir.mkdir(parents=True)
        if output_format == "json":
            # Plain ``print`` (not ``console.print``) so Rich's terminal-
            # width soft-wrap never splits the JSON across lines — long
            # config paths can push the payload past 80 chars.
            print(
                json.dumps(
                    {
                        "status": "exists",
                        "config_dir": str(config_dir),
                        "data_dir": str(stores_dir.parent),
                        "stores_created": stores_created,
                    }
                )
            )
        else:
            console.print(
                f"[yellow]Config already exists at {escape(str(config_path))}."
                " Use --force to overwrite.[/yellow]"
            )
            if stores_created:
                console.print(
                    f"Created the missing stores directory: {escape(str(stores_dir))}"
                )
        raise typer.Exit(code=EXIT_OK)

    # Set up data directory. Not get_data_dir(): --force replaces a
    # config.yaml without reading it, so an unparseable one can be fixed.
    actual_data_dir = Path(data_dir) if data_dir else get_default_data_dir()
    # path_is_present (not .exists(), which follows the link and reads a
    # dangling symlink as absent) catches the case .mkdir(exist_ok=True)
    # cannot self-heal: something is already at this path and it is not a
    # directory — a dangling symlink or a stray file. Left unchecked,
    # os.mkdir raises FileExistsError there (exist_ok only forgives an
    # existing *directory*), surfacing as a raw traceback instead of a
    # legible, recoverable error naming the path.
    if path_is_present(actual_data_dir) and not actual_data_dir.is_dir():
        msg = (
            f"--data-dir {actual_data_dir} exists but is not a usable "
            "directory (a broken symlink or a file is there); remove it "
            "or point --data-dir elsewhere"
        )
        raise ConfigError(msg, setting="data_dir")
    actual_data_dir.mkdir(parents=True, exist_ok=True)

    # Create subdirectories for stores
    (actual_data_dir / "stores").mkdir(exist_ok=True)

    # Save config
    config = TrellisConfig(data_dir=str(actual_data_dir))
    config.save()

    # Append a commented-out ``llm:`` block so operators have an
    # in-place template for enabling the memory-extraction pipeline.
    # See docs/agent-guide/playbooks.md "Configuring LLM extraction".
    config_path.write_text(
        config_path.read_text() + _LLM_CONFIG_TEMPLATE + _CLASSIFY_CONFIG_TEMPLATE
    )

    # Pointer to the human decisions the default install never prompts for
    # (domains/ontology, domain ownership, API security). Surfaced here so a
    # team / data-platform / production setup doesn't silently skip them.
    setup_decisions_doc = "docs/getting-started/setup-decisions.md"

    if output_format == "json":
        # Plain ``print`` (not ``console.print``) so Rich's terminal
        # width soft-wrap never splits the JSON across lines — long
        # Windows paths can push the payload past 80 chars.
        print(
            json.dumps(
                {
                    "status": "initialized",
                    "config_dir": str(config_dir),
                    "data_dir": str(actual_data_dir),
                    "next_steps_doc": setup_decisions_doc,
                }
            )
        )
    else:
        console.print("[green]Initialized Trellis[/green]")
        console.print(f"  Config: {escape(str(config_path))}")
        console.print(f"  Data:   {escape(str(actual_data_dir))}")
        console.print(
            "\n[dim]Local single-user setup is done. Setting up for a team,"
            " a data platform, or production?[/dim]"
        )
        console.print(
            "[dim]Make the human decisions the default install skips"
            " (domains & ontology, domain ownership, API security):[/dim]"
        )
        console.print(f"  [cyan]{setup_decisions_doc}[/cyan]")


@admin_app.command("init-learning-params")
def init_learning_params(
    force: bool = typer.Option(
        False, "--force", help="Overwrite existing learning_params.yaml"
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Seed ``learning_params.yaml`` so ``trellis analyze learning-candidates``
    stops WARNing about defaulted thresholds.

    Writes the four required learning thresholds to
    ``$TRELLIS_CONFIG_DIR/learning_params.yaml`` (defaults to
    ``~/.trellis/learning_params.yaml``). Operators can edit the values
    afterwards; the analyze CLI loads them on the next invocation.
    """
    # Import inside the function to avoid pulling analyze CLI deps (yaml,
    # ParameterRegistry, etc) on every admin invocation.
    from trellis_cli.analyze import (  # noqa: PLC0415
        LEARNING_PARAMETER_SEED_DEFAULTS,
        LEARNING_PARAMS_CONFIG_FILENAME,
    )

    config_dir = get_config_dir()
    config_dir.mkdir(parents=True, exist_ok=True)
    target = config_dir / LEARNING_PARAMS_CONFIG_FILENAME

    if target.exists() and not force:
        if output_format == "json":
            print(json.dumps({"status": "exists", "path": str(target)}))
        else:
            console.print(
                f"[yellow]Already exists: {escape(str(target))}."
                " Pass --force to overwrite.[/yellow]"
            )
        raise typer.Exit(code=EXIT_OK)

    import yaml  # noqa: PLC0415

    target.write_text(
        yaml.dump(
            dict(LEARNING_PARAMETER_SEED_DEFAULTS),
            default_flow_style=False,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    if output_format == "json":
        print(json.dumps({"status": "written", "path": str(target)}))
    else:
        console.print(f"[green]Wrote {escape(str(target))}[/green]")
        console.print(
            "[dim]Edit values to tune the promote / noise thresholds, then"
            " rerun 'trellis analyze learning-candidates'.[/dim]"
        )


#: The stores ``admin health`` reports on, in its historical key order, each
#: with the key its SQLite file has always been reported under.
_HEALTH_STORES = (
    ("document", "documents.db"),
    ("graph", "graph.db"),
    ("vector", "vectors.db"),
    ("event_log", "events.db"),
    ("trace", "traces.db"),
)


#: What ``admin health`` says about a SQLite file that is there but is not a
#: database. Fixed text, never the driver's message.
_DAMAGED_NOT_A_DATABASE = "not a valid SQLite database"
_DAMAGED_UNREADABLE = "could not be opened read-only"

#: How many times the probe opens a file before it reports it damaged, and the
#: pause between tries. The read holds no lock, so a checkpoint or a VACUUM
#: rewriting pages mid-read can make a healthy file fail once; the same file
#: reads clean a moment later. A healthy file costs one attempt.
_PROBE_ATTEMPTS = 3
_PROBE_RETRY_SLEEP_SECONDS = 0.1


def _probe_sqlite_once(path: Path) -> str | None:
    """One read-only open of ``path``: why it is not a readable database, else ``None``.

    ``mode=ro`` with ``immutable=1``: ``mode=ro`` is what stops SQLite from
    creating the file (a dangling symlink would otherwise gain an empty
    target, and read as healthy), and ``immutable=1`` takes no lock and writes
    no ``-wal``/``-shm`` file (``mode=ro`` alone leaves both behind on a WAL
    database).
    """
    try:
        conn = sqlite3.connect(
            path.absolute().as_uri() + "?mode=ro&immutable=1", uri=True
        )
    except sqlite3.Error:
        return _DAMAGED_UNREADABLE
    try:
        conn.execute("SELECT count(*) FROM sqlite_master").fetchone()
    except sqlite3.OperationalError:
        return _DAMAGED_UNREADABLE
    except (sqlite3.DatabaseError, UnicodeDecodeError):
        # The second is a schema row whose name is not valid text: the
        # driver raises it while reading the row, not a ``sqlite3`` error.
        return _DAMAGED_NOT_A_DATABASE
    finally:
        conn.close()
    return None


def _probe_sqlite_file(
    path: Path, *, sleep: Callable[[float], None] = time.sleep
) -> str | None:
    """Why the file at ``path`` is not a readable SQLite database, else ``None``.

    Opened read-only, never created, with no lock and no side file (see
    :func:`_probe_sqlite_once`). The one read is a scan of ``sqlite_master``,
    which parses the header and the first page, so random bytes, a truncated
    file and a mangled first page all fail while a healthy store of any size
    answers at once. An empty file is a valid empty database and passes:
    stores create their files on first use.

    A failure is retried up to ``_PROBE_ATTEMPTS`` times, and damage is
    reported only if every attempt fails. Holding no lock is what keeps the
    probe from touching a live store, and it is also why the answer is not
    guaranteed: a read that overlaps a writer can still be wrong in
    principle, retries make that rare, and a second run settles it.
    """
    reason: str | None = None
    for attempt in range(_PROBE_ATTEMPTS):
        if attempt:
            sleep(_PROBE_RETRY_SLEEP_SECONDS)
        reason = _probe_sqlite_once(path)
        if reason is None:
            return None
    return reason


def _check_store_files(
    registry: Any,
) -> tuple[dict[str, str | None], dict[str, bool], dict[str, str]]:
    """Each store's backend, its SQLite file's presence, and which files are damaged.

    Returns ``(backends, file_checks, damaged)``. ``file_checks`` has a key
    only for a store on SQLite: ``false`` would read as missing for any
    other backend, and a file left over from before a store moved off SQLite
    would read as OK. ``damaged`` maps a present file's key to why it does
    not read as a database.
    """
    backends: dict[str, str | None] = {}
    file_checks: dict[str, bool] = {}
    damaged: dict[str, str] = {}
    for store_type, file_key in _HEALTH_STORES:
        backends[store_type] = registry.configured_backend(store_type)
        sqlite_file = registry.configured_sqlite_path(store_type)
        if sqlite_file is None:
            continue
        file_checks[file_key] = path_is_present(sqlite_file)
        if file_checks[file_key]:
            reason = _probe_sqlite_file(sqlite_file)
            if reason is not None:
                damaged[file_key] = reason
    return backends, file_checks, damaged


@admin_app.command()
def health(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
    require_stores: bool = typer.Option(
        False,
        "--require-stores",
        help=(
            "Exit 5 when a SQLite store file is missing. Off by default: "
            "'admin init' creates no store file, so a missing one is normal "
            "until the store is first used."
        ),
    ),
) -> None:
    """Check health of Trellis stores.

    Read-only: each store's backend is resolved from config without
    building the store, so this opens no network connection and creates no
    file. A SQLite store is checked by whether its file exists, and a file
    that exists is opened read-only (no lock, no side file) and must read as
    a database: a damaged one is reported ``DAMAGED`` (``damaged`` in JSON)
    and exits 5 (``EXIT_STORE``) in both formats. A missing file exits 0
    unless ``--require-stores`` is given, because ``init`` creates none. Any
    other backend is reported by name as not checked — never as missing. A
    value that names no registered backend is reported as unknown, and
    is never printed: it can be a DSN written where a name belongs.

    When ``config.yaml``'s ``data_dir`` overrides a ``TRELLIS_DATA_DIR`` that
    names another directory, both are shown (``data_dir_disagreement`` in
    JSON), because that variable is otherwise ignored without a word.
    """
    from trellis.stores.registry import StoreRegistry  # noqa: PLC0415

    registry = StoreRegistry.from_config_dir(config_dir=get_config_dir())
    config = TrellisConfig.load()
    # The registry's order, without building a second registry.
    data_dir = Path(config.data_dir) if config.data_dir else get_default_data_dir()
    stores_dir = registry.stores_dir
    ignored_env = registry.ignored_env_data_dir
    disagreement: dict[str, str] | None = None
    if ignored_env is not None and stores_dir is not None:
        disagreement = {
            "in_use": str(stores_dir.parent),
            "in_use_from": "data_dir in config.yaml",
            "ignored": str(ignored_env),
            "ignored_from": "TRELLIS_DATA_DIR",
        }

    checks: dict[str, bool] = {
        "config": get_config_dir().exists(),
        "data_dir": data_dir.exists(),
        "stores_dir": stores_dir is not None and stores_dir.exists(),
    }
    # ``None`` (JSON ``null``) for a value that names no registered backend:
    # the value is never shown, since it can be a DSN written as a name.
    backends, file_checks, damaged = _check_store_files(registry)
    checks.update(file_checks)
    missing = [name for name, present in file_checks.items() if not present]

    if output_format == "json":
        # Plain ``print`` (not ``console.print``) so Rich's terminal-
        # width soft-wrap never splits the JSON across lines. Machine
        # consumers expect single-line JSON per the project rule in
        # AGENTS.md (`parse JSON output, not human-readable text`).
        payload: dict[str, Any] = {**checks, "backends": backends}
        if damaged:
            payload["damaged"] = damaged
        if disagreement is not None:
            payload["data_dir_disagreement"] = disagreement
        print(json.dumps(payload))
    else:
        table = Table(title="Trellis Health")
        table.add_column("Component", style="cyan")
        table.add_column("Status")
        for name, ok in checks.items():
            if name in damaged:
                status = f"[red]DAMAGED[/red] ({damaged[name]})"
            else:
                status = "[green]OK[/green]" if ok else "[red]MISSING[/red]"
            table.add_row(name, status)
        for store_type, file_key in _HEALTH_STORES:
            if file_key not in checks:
                backend = backends[store_type]
                status = (
                    "[red]unknown backend (not checked)[/red]"
                    if backend is None
                    else f"[yellow]{escape(backend)} (not checked)[/yellow]"
                )
                table.add_row(store_type, status)
        console.print(table)
        if disagreement is not None:
            # Below the table, unwrapped: a path folded across lines is not
            # one a reader can copy.
            console.print(
                "[yellow]data_dir in config.yaml overrides TRELLIS_DATA_DIR,"
                " which names another directory:[/yellow]",
                soft_wrap=True,
            )
            console.print(
                f"  in use:  {escape(disagreement['in_use'])}", soft_wrap=True
            )
            console.print(
                f"  ignored: {escape(disagreement['ignored'])}", soft_wrap=True
            )

    # Below the format branch: a monitor reads this, and both formats must
    # agree about whether the check failed (test_format_exit_parity_rule).
    if damaged or (require_stores and missing):
        raise typer.Exit(code=EXIT_STORE)


@admin_app.command()
def version(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Print API / wire-schema / SDK version info.

    Mirrors the ``GET /api/version`` handshake endpoint so operators
    can see what a deployed server is advertising without an HTTP
    round-trip.  Pulls from :mod:`trellis.api_version` — the single
    source of truth shared by the CLI and the API.
    """
    from trellis.api_version import (  # noqa: PLC0415
        API_MAJOR,
        API_MINOR,
        MCP_TOOLS_VERSION,
        SDK_MIN,
        WIRE_SCHEMA,
        api_version_string,
    )
    from trellis.core.base import get_version  # noqa: PLC0415

    info: dict[str, Any] = {
        "api_major": API_MAJOR,
        "api_minor": API_MINOR,
        "api_version": api_version_string(),
        "wire_schema": WIRE_SCHEMA,
        "sdk_min": SDK_MIN,
        "package_version": get_version(),
        "mcp_tools_version": MCP_TOOLS_VERSION,
    }

    if output_format == "json":
        typer.echo(json.dumps(info, indent=2))
        return

    table = Table(title="Trellis API Version")
    table.add_column("Field", style="cyan")
    table.add_column("Value")
    table.add_row("api_version", info["api_version"])
    table.add_row("wire_schema", info["wire_schema"])
    table.add_row("sdk_min", info["sdk_min"])
    table.add_row("package_version", info["package_version"])
    table.add_row("mcp_tools_version", str(info["mcp_tools_version"]))
    console.print(table)


#: How each staleness state reads to an operator, given the live sha.
#: Named states rather than a bare boolean because "no" and "could not
#: look" call for different actions, and a blank cell reads as the former.
_STALENESS_TEXT = {
    STALENESS_FRESH: "no — source tree HEAD matches",
    STALENESS_STALE: (
        "[yellow]YES — source tree HEAD is {sha}; re-install to re-stamp[/yellow]"
    ),
    STALENESS_UNRESOLVED: "unknown — source tree HEAD unreadable",
    STALENESS_NOT_CHECKED: "n/a — not an editable install",
}


def _render_staleness(staleness: StampStaleness) -> str:
    """One cell saying whether ``commit`` still describes the running code."""
    template = _STALENESS_TEXT.get(staleness.state, staleness.state)
    return template.format(sha=staleness.source_tree_commit)


@admin_app.command("write-config")
def write_config(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Report the build and write-behaviour environment of *this process*.

    Answers "which build is this, and which ingest-time behaviours does
    its environment enable?" without reading eight environment variables
    across three hosts. The same stamp goes onto every event this process
    emits under ``metadata.write_provenance``, so what this prints is
    exactly what a write performed right now would be attributed to.

    Two caveats worth stating out loud. It reports the *invoking* process:
    a container running a different image, or a stdio MCP server spawned
    with a different environment, has its own answer — read
    ``GET /api/version`` for the former and the stamp on the rows it wrote
    for the latter. And it reports the *environment*, not per-write
    outcomes: ``memory_extraction`` is additionally gated on a caller's
    ``--extract``, so "true" here means permitted, not performed.

    ``stamp_stale`` answers the third question the other two invite: the
    build fields are frozen at *install* time, so an editable install off
    a working tree that has moved on reports the sha it was installed at,
    confidently and wrongly. That row compares it against the tree's live
    ``HEAD``.

    Each knob's ``overridden_by`` names which of ``env`` / ``settings`` /
    ``default`` is in force — read fresh from
    ``<data_dir>/stores/settings.json`` on every call (no caching,
    matching every other reader in this module), so a concurrent
    ``trellis admin settings`` write is visible on the next invocation. A
    **settings**-sourced row is reported truthfully even for the one knob
    where it has no live effect yet (``SettingSpec.settings_live`` in
    ``trellis.core.settings_registry`` — today that is every field except
    ``minhash_seed_max_docs``, read once at process start).
    """
    stores_dir = get_data_dir() / "stores"
    settings_values = load_settings_values(stores_dir)
    config = WriteBehaviourConfig.from_env_and_settings(settings=settings_values)
    provenance = build_write_provenance(config)
    staleness = resolve_stamp_staleness()
    overridden_by = resolve_overridden_by(settings=settings_values)

    if output_format == "json":
        # The stamp verbatim (so it can be diffed against a stored row)
        # plus the per-knob operator view that names each env var and
        # flags the overrides, plus the staleness *state*. The stamp
        # carries staleness keys only when stale, so on its own it cannot
        # distinguish "checked, fine" from "never checked" — a question
        # only an operator standing in the process can ask, and this is
        # where they stand.
        payload = {
            "write_provenance": provenance,
            "knobs": config.describe(overridden_by=overridden_by),
            "stamp_staleness": {
                "state": staleness.state,
                "source_tree_commit": staleness.source_tree_commit,
            },
        }
        typer.echo(json.dumps(payload, indent=2))
        return

    build = Table(title="Trellis Build")
    build.add_column("Field", style="cyan")
    build.add_column("Value")
    build.add_row("version", str(provenance["version"]))
    build.add_row("version_source", str(provenance["version_source"]))
    build.add_row("commit", str(provenance["commit"] or "unknown"))
    build.add_row("dirty (at install time)", str(provenance["dirty"]))
    build.add_row("stamp_stale", _render_staleness(staleness))
    build.add_row("env_flags_digest", str(provenance["env_flags_digest"]))
    console.print(build)

    knobs = Table(title="Effective Write Behaviour")
    knobs.add_column("Setting", style="cyan", overflow="fold")
    # ``fold`` rather than the default ellipsis truncation: an env var name
    # the operator cannot read in an 80-column terminal defeats the point.
    knobs.add_column("Env var", overflow="fold")
    knobs.add_column("Value", overflow="fold")
    knobs.add_column("Default", overflow="fold")
    knobs.add_column("Overridden by", overflow="fold")
    for row in config.describe(overridden_by=overridden_by):
        style = "yellow" if row["overridden"] else None
        knobs.add_row(
            row["name"],
            row["env_var"],
            str(row["value"]),
            str(row["default"]),
            row["overridden_by"],
            style=style,
        )
    console.print(knobs)


@admin_app.command()
def serve(
    host: str = typer.Option(
        "127.0.0.1",
        envvar="TRELLIS_API_HOST",
        help=(
            "Bind address. Loopback by default; set TRELLIS_API_HOST=0.0.0.0 "
            "or pass --host 0.0.0.0 for container deployments."
        ),
    ),
    port: int | None = typer.Option(
        None,
        "--port",
        help=(
            "Port to bind. Defaults to TRELLIS_API_PORT, else 8420; "
            "a TRELLIS_API_PORT that is not a port number exits 5."
        ),
    ),
) -> None:
    """Start the Trellis REST API server.

    ``--host`` and ``--port`` fall back to ``TRELLIS_API_HOST`` and
    ``TRELLIS_API_PORT``, as ``trellis serve`` and ``trellis-api`` do; a flag
    beats the variable, and an empty variable is the default. The variable
    only picks the address: the bind check below runs on whatever it names.
    ``--host`` reads its variable through Typer, which has nothing to refuse.
    ``--port`` leaves its variable to
    :func:`trellis_api.app.resolve_api_port`, the reader ``trellis serve`` and
    ``trellis-api`` use, so a bad value is the same ``ConfigError`` and exit 5
    on all three. Typer's ``envvar=`` read it as an ``int`` and exited 2.

    Delegates to :func:`trellis_api.app.main` — the same entrypoint
    ``trellis serve`` uses — so there is exactly one place that calls
    ``uvicorn.run``. The fail-closed bind check (#189) runs inside
    ``create_app``, which ``main`` calls before this command's own
    "Starting..." banner is printed — passed through as ``on_bind_ok``
    below — so a refused bind (non-loopback host without
    ``TRELLIS_AUTH_MODE=required`` or ``TRELLIS_API_ALLOW_INSECURE_BIND``)
    never gets announced: it raises :class:`~trellis.errors.ConfigError`
    first, caught by the root CLI boundary and rendered at ``EXIT_STORE``.
    """
    try:
        from trellis_api.app import main as run_api_server  # noqa: PLC0415
        from trellis_api.app import resolve_api_port  # noqa: PLC0415
    except ImportError:
        console.print(
            "[red]FastAPI/uvicorn not installed."
            " Install with: pip install fastapi uvicorn[/red]"
        )
        raise typer.Exit(code=EXIT_INTERNAL)  # noqa: B904

    # Resolved here, not left to ``run_api_server``, because the banner below
    # names the port; ``main`` resolves an int to itself.
    bind_port = resolve_api_port(port)

    def _announce_bind_ok() -> None:
        console.print(
            f"[green]Starting Trellis API server on {host}:{bind_port}[/green]"
        )

    run_api_server(host=host, port=bind_port, on_bind_ok=_announce_bind_ok)


@admin_app.command()
def stats(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Show store statistics.

    ``documents`` counts whole documents; ``document_rows`` counts every
    stored row, including the ``<parent>#chunk-N`` fragments corpus
    ingestion writes. Both are reported, and the two keys match
    ``GET /api/v1/stats`` field for field, because the two stats surfaces
    contradicting each other is the defect (#412).
    """
    counts: dict[str, int] = {}

    document_store = get_document_store()
    counts["traces"] = get_trace_store().count()
    counts["documents"] = document_store.count(include_chunks=False)
    counts["document_rows"] = document_store.count(include_chunks=True)
    gstore = get_graph_store()
    counts["nodes"] = gstore.count_nodes()
    counts["edges"] = gstore.count_edges()
    counts["events"] = get_event_log().count()

    if output_format == "json":
        # Plain ``print`` (not ``console.print``) so Rich's terminal-
        # width soft-wrap never splits the JSON across lines. Machine
        # consumers expect single-line JSON per the project rule in
        # AGENTS.md (`parse JSON output, not human-readable text`).
        print(json.dumps({"status": "ok", **counts}))
    else:
        table = Table(title="Store Statistics")
        table.add_column("Store", style="cyan")
        table.add_column("Count", justify="right")
        for name, count in counts.items():
            table.add_row(name, str(count))
        console.print(table)


def _feedback_log_unreadable_reason(log_path: Path) -> str | None:
    """Why a feedback log that is present cannot be read as a file, else ``None``.

    "Present" is ``path_is_present``: a dangling symlink, a loop, a directory
    and a file this user cannot open all count, and the reader's own
    ``exists()`` would call the first two absent and raise on the others. The
    check follows links, wants a regular file (opening a FIFO would block), and
    opens it once. The reason is the OS's own phrase, never a path.
    """
    try:
        if not stat.S_ISREG(log_path.stat().st_mode):
            return "it is not a regular file"
        with log_path.open("rb"):
            pass
    except OSError as exc:
        return exc.strerror or type(exc).__name__
    return None


def _unscannable_feedback_log_report(
    log_path: Path, *, explicit_dir: bool, legacy_log: Path | None, dry_run: bool
) -> tuple[dict[str, Any], int] | None:
    """The report and exit code for a log that cannot be scanned, else ``None``.

    No row is scanned in either case, so neither reads ``ok``. ``no_log`` is
    nothing at the path: exit 2 for a ``--log-dir`` the operator named (usually
    the wrong directory), 0 for the default (a fresh install has no log).
    ``unreadable`` is something there that this process cannot read: exit 5 for
    both, since a monitor reads it.
    """
    from trellis.ops.backup import FEEDBACK_LOG_NAME  # noqa: PLC0415

    unreadable = (
        _feedback_log_unreadable_reason(log_path) if path_is_present(log_path) else None
    )
    if unreadable is not None:
        status = "unreadable"
        exit_code = EXIT_STORE
        message = (
            f"{FEEDBACK_LOG_NAME} at {log_path} is there but cannot be read"
            f" ({unreadable}), so nothing was scanned."
        )
    elif not path_is_present(log_path):
        status = "no_log"
        exit_code = EXIT_VALIDATION if explicit_dir else EXIT_OK
        message = f"No {FEEDBACK_LOG_NAME} at {log_path}, so nothing was scanned."
        if explicit_dir:
            message += (
                " The log is written under <stores_dir>/feedback; omit"
                " --log-dir to use it."
            )
        elif legacy_log is not None and path_is_present(legacy_log):
            message += (
                f" A {FEEDBACK_LOG_NAME} does exist at {legacy_log};"
                f" --log-dir {legacy_log.parent} reads it."
            )
    else:
        return None
    payload = {
        "status": status,
        "dry_run": dry_run,
        "log_path": str(log_path),
        "scanned": 0,
        "already_present": 0,
        "emitted": 0,
        "would_emit": 0,
        "failed": 0,
        "missing_feedback_ids": [],
        "message": message,
    }
    return payload, exit_code


@admin_app.command("reconcile-feedback")
def reconcile_feedback(
    log_dir: Path | None = typer.Option(  # noqa: B008 - typer option default
        None,
        "--log-dir",
        help=(
            "Directory containing pack_feedback.jsonl to reconcile. Default: "
            "the feedback directory under the stores directory, where the MCP "
            "tool and the REST route write it."
        ),
        exists=True,
        file_okay=False,
        dir_okay=True,
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Report counts without emitting any FEEDBACK_RECORDED events.",
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Backfill file-only feedback rows into the EventLog.

    Replays ``pack_feedback.jsonl`` rows from the log directory that are
    missing a matching ``FEEDBACK_RECORDED`` event, closing the divergence
    where the JSONL audit log was written but the governed event was not
    (sink unavailable, crash between writes, file-only capture). Safe to
    run repeatedly — already-present rows are left alone.

    The directory defaults to ``<stores_dir>/feedback``, the one place the
    log is written. A directory with no ``pack_feedback.jsonl`` is never a
    clean pass: the report says ``no_log`` and names the file looked for. With
    the default directory that is exit 0, since a fresh install has no log;
    with ``--log-dir`` it is exit 2, since a directory named on purpose that
    lacks the file is usually the wrong one. A log that is there but cannot be
    read (a dangling symlink or a loop, a directory, a file this user cannot
    open) reports ``unreadable`` and exits 5 (``EXIT_STORE``) in both formats.

    ``--dry-run`` scans the log and reports how many rows *would* be
    emitted without touching the EventLog.
    """
    from trellis.feedback.recording import (  # noqa: PLC0415
        feedback_log_dir,
        load_feedback_log,
        reconcile_feedback_log_to_event_log,
    )
    from trellis.ops.backup import FEEDBACK_LOG_NAME  # noqa: PLC0415

    explicit_dir = log_dir is not None
    legacy_log: Path | None = None
    if log_dir is None:
        stores_dir = _get_registry().stores_dir
        assert stores_dir is not None  # from_config_dir always sets it
        log_dir = feedback_log_dir(stores_dir)
        # Where earlier ad-hoc runs kept the log; not read by default.
        legacy_log = stores_dir.parent / FEEDBACK_LOG_NAME
    log_path = log_dir / FEEDBACK_LOG_NAME

    payload: dict[str, Any]
    exit_code = EXIT_OK
    unscannable = _unscannable_feedback_log_report(
        log_path, explicit_dir=explicit_dir, legacy_log=legacy_log, dry_run=dry_run
    )
    if unscannable is not None:
        payload, exit_code = unscannable
    elif dry_run:
        signals = load_feedback_log(log_dir)
        event_log = get_event_log()
        from trellis.feedback.recording import (  # noqa: PLC0415
            _feedback_id_in_event_log,
        )

        already_present = sum(
            1 for fb in signals if _feedback_id_in_event_log(event_log, fb.feedback_id)
        )
        scanned = len(signals)
        payload = {
            "status": "ok",
            "dry_run": True,
            "log_path": str(log_path),
            "scanned": scanned,
            "already_present": already_present,
            "would_emit": scanned - already_present,
            "failed": 0,
        }
    else:
        result = reconcile_feedback_log_to_event_log(log_dir, get_event_log())
        payload = {
            "status": "ok",
            "dry_run": False,
            "log_path": str(log_path),
            "scanned": result.scanned,
            "already_present": result.already_present,
            "emitted": result.emitted,
            "failed": result.failed,
            "missing_feedback_ids": result.missing_feedback_ids,
        }

    if output_format == "json":
        print(json.dumps(payload))
    elif payload["status"] in {"no_log", "unreadable"}:
        console.print(f"[bold]Reconcile Feedback[/bold] ({escape(str(log_dir))})")
        label = "No log" if payload["status"] == "no_log" else "Unreadable log"
        # Unwrapped: a path folded across lines is not one a reader can copy.
        console.print(f"  {label}: {escape(payload['message'])}", soft_wrap=True)
    else:
        console.print(f"[bold]Reconcile Feedback[/bold] ({escape(str(log_dir))})")
        console.print(f"  Scanned: {payload['scanned']}")
        console.print(f"  Already present: {payload['already_present']}")
        if dry_run:
            console.print(f"  Would emit: {payload['would_emit']}")
        else:
            console.print(f"  [green]Emitted: {payload['emitted']}[/green]")
            if payload["failed"]:
                console.print(
                    f"  [red]Failed: {payload['failed']}[/red]", soft_wrap=True
                )
                for fid in payload["missing_feedback_ids"]:
                    console.print(f"    - {fid}")

    # Below the format branch: both formats must agree about the exit.
    if exit_code != EXIT_OK:
        raise typer.Exit(code=exit_code)


@admin_app.command("graph-health")
def graph_health(  # noqa: PLR0912, PLR0915
    entity_type: str = typer.Option(
        None, "--entity-type", help="Scope to one entity type"
    ),
    role: str = typer.Option(
        None, "--role", help="Filter by node_role: structural/semantic/curated"
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Analyse graph health: role distribution, type balance, leaf nodes, orphans."""
    # Threshold constants for warning signals
    structural_warn_pct = 70
    curated_warn_pct = 30
    type_imbalance_pct = 70
    leaf_warn_pct = 90
    leaf_min_group_size = 5
    curated_min_graph_size = 100

    gstore = get_graph_store()
    total_nodes = gstore.count_nodes()
    total_edges = gstore.count_edges()

    if total_nodes == 0:
        if output_format == "json":
            typer.echo(
                json.dumps({"status": "empty", "warnings": [], "total_nodes": 0})
            )
        else:
            console.print("[yellow]Graph is empty — nothing to analyse.[/yellow]")
        raise typer.Exit(code=EXIT_OK)

    # Fetch all current nodes (up to 10K for analysis).
    all_nodes = gstore.query(
        node_type=entity_type,
        properties={"node_role": role} if role else None,
        limit=10000,
    )

    warnings: list[dict[str, Any]] = []

    # ── Report 1: role distribution ──
    role_counts: Counter[str] = Counter()
    for n in all_nodes:
        role_counts[n.get("node_role", "semantic")] += 1

    total_sampled = len(all_nodes)

    role_dist: list[dict[str, Any]] = []
    for r in ("structural", "semantic", "curated"):
        count = role_counts.get(r, 0)
        pct = (count / total_sampled * 100) if total_sampled else 0.0
        role_dist.append({"role": r, "count": count, "pct": round(pct, 1)})

    # Warning signals
    structural_pct = (
        role_counts.get("structural", 0) / total_sampled * 100 if total_sampled else 0
    )
    curated_pct = (
        role_counts.get("curated", 0) / total_sampled * 100 if total_sampled else 0
    )
    if structural_pct > structural_warn_pct:
        warnings.append(
            {
                "severity": "warning",
                "signal": "structural_dominant",
                "message": (
                    f"Structural nodes are {structural_pct:.0f}%"
                    " of total — likely over-modeling"
                ),
            }
        )
    if curated_pct > curated_warn_pct:
        warnings.append(
            {
                "severity": "warning",
                "signal": "curated_heavy",
                "message": (
                    f"Curated nodes are {curated_pct:.0f}%"
                    " — may indicate stale generators"
                ),
            }
        )
    if total_sampled > curated_min_graph_size and role_counts.get("curated", 0) == 0:
        warnings.append(
            {
                "severity": "info",
                "signal": "no_curated_nodes",
                "message": "No curated nodes — consider running precedent promotion",
            }
        )

    # ── Report 2: top entity types ──
    type_counts: Counter[str] = Counter()
    for n in all_nodes:
        type_counts[n.get("node_type", "unknown")] += 1

    type_dist = [
        {"entity_type": t, "count": c, "pct": round(c / total_sampled * 100, 1)}
        for t, c in type_counts.most_common(15)
    ]

    for t, c in type_counts.most_common(3):
        pct = c / total_sampled * 100
        if pct > type_imbalance_pct:
            warnings.append(
                {
                    "severity": "warning",
                    "signal": "type_imbalance",
                    "message": f"Entity type '{t}' is {pct:.0f}% of all nodes",
                }
            )

    # ── Report 3: leaf-node analysis ──
    leaf_analysis: list[dict[str, Any]] = []
    node_ids = [n["node_id"] for n in all_nodes]
    # Build outbound edge counts
    health_logger = structlog.get_logger(__name__)
    outbound: Counter[str] = Counter()
    for nid in node_ids[:2000]:  # cap for performance
        try:
            edges = gstore.get_edges(nid, direction="outgoing")
            outbound[nid] = len(edges)
        except (RuntimeError, OSError, ValueError, KeyError, LookupError) as exc:
            # Per-node failure during health-scan: log + continue so
            # one bad row doesn't poison the whole report. Caught
            # exception list is enumerated (not bare ``Exception``)
            # so the audit treats this as a typed guard.
            health_logger.debug(
                "graph_health_outbound_query_failed",
                node_id=nid,
                error_type=type(exc).__name__,
            )
            continue

    # Group by (entity_type, node_role) for leaf analysis
    type_role_groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    for n in all_nodes:
        if n["node_id"] in outbound:
            key = (n.get("node_type", "unknown"), n.get("node_role", "semantic"))
            type_role_groups[key].append(n["node_id"])

    for (nt, nr), nids in sorted(type_role_groups.items()):
        total_in_group = len(nids)
        leaves = sum(1 for nid in nids if outbound.get(nid, 0) == 0)
        leaf_pct = (leaves / total_in_group * 100) if total_in_group else 0.0
        leaf_analysis.append(
            {
                "entity_type": nt,
                "node_role": nr,
                "total": total_in_group,
                "leaves": leaves,
                "leaf_pct": round(leaf_pct, 1),
            }
        )
        is_semantic_leaf_heavy = (
            nr == "semantic"
            and leaf_pct > leaf_warn_pct
            and total_in_group >= leaf_min_group_size
        )
        if is_semantic_leaf_heavy:
            warnings.append(
                {
                    "severity": "warning",
                    "signal": "semantic_mostly_leaves",
                    "message": (
                        f"Semantic type '{nt}' has {leaf_pct:.0f}%"
                        " leaves — consider reclassifying to structural"
                    ),
                }
            )

    # ── Report 4: orphan detection ──
    orphans: list[str] = []
    for n in all_nodes[:2000]:
        nid = n["node_id"]
        try:
            edges = gstore.get_edges(nid, direction="both")
            if not edges:
                orphans.append(nid)
        except (RuntimeError, OSError, ValueError, KeyError, LookupError) as exc:
            # Per-node failure during orphan-scan: log + continue so
            # one bad row doesn't poison the whole report.
            health_logger.debug(
                "graph_health_orphan_query_failed",
                node_id=nid,
                error_type=type(exc).__name__,
            )
            continue

    if orphans:
        warnings.append(
            {
                "severity": "info",
                "signal": "orphan_nodes",
                "message": (
                    f"{len(orphans)} orphan nodes (no edges in either direction)"
                ),
            }
        )

    # ── Output ──
    report = {
        "status": "ok",
        "total_nodes": total_nodes,
        "total_edges": total_edges,
        "sampled_nodes": total_sampled,
        "role_distribution": role_dist,
        "top_entity_types": type_dist,
        "leaf_analysis": leaf_analysis,
        "orphan_count": len(orphans),
        "orphan_sample": orphans[:10],
        "warnings": warnings,
    }

    if output_format == "json":
        typer.echo(json.dumps(report, indent=2))
    else:
        _print_graph_health_report(report)

    # Exit code: 0 ok, otherwise EXIT_INTERNAL. The pre-ADR convention
    # used 1=warnings / 2=critical here, but 2 is now reserved for
    # validation errors (see adr-cli-exit-codes.md). Both severities are
    # operational findings about the graph corpus — not validation /
    # policy / idempotency / store conditions — so they collapse to
    # EXIT_INTERNAL (1) under the new map. CI gates that previously
    # distinguished warnings from critical via 1-vs-2 now need to parse
    # the JSON ``warnings`` array instead.
    # was: code=2 (predates exit-code ADR) for critical; code=1 for warning
    severity_levels = {w.get("severity") for w in warnings}
    if "critical" in severity_levels or "warning" in severity_levels:
        raise typer.Exit(code=EXIT_INTERNAL)


def _print_graph_health_report(report: dict[str, Any]) -> None:
    """Rich-formatted graph health output."""
    n_nodes = report["total_nodes"]
    n_edges = report["total_edges"]
    console.print(
        f"\n[bold]Graph Health Report[/bold]  ({n_nodes} nodes, {n_edges} edges)\n"
    )

    # Role distribution
    table = Table(title="Role Distribution")
    table.add_column("Role", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("%", justify="right")
    for r in report["role_distribution"]:
        table.add_row(r["role"], str(r["count"]), f"{r['pct']}%")
    console.print(table)

    # Top entity types
    table = Table(title="Top Entity Types")
    table.add_column("Type", style="cyan")
    table.add_column("Count", justify="right")
    table.add_column("%", justify="right")
    for t in report["top_entity_types"]:
        table.add_row(t["entity_type"], str(t["count"]), f"{t['pct']}%")
    console.print(table)

    # Leaf analysis
    if report["leaf_analysis"]:
        table = Table(title="Leaf Node Analysis")
        table.add_column("Type", style="cyan")
        table.add_column("Role")
        table.add_column("Total", justify="right")
        table.add_column("Leaves", justify="right")
        table.add_column("Leaf %", justify="right")
        for la in report["leaf_analysis"]:
            table.add_row(
                la["entity_type"],
                la["node_role"],
                str(la["total"]),
                str(la["leaves"]),
                f"{la['leaf_pct']}%",
            )
        console.print(table)

    # Orphans
    if report["orphan_count"]:
        console.print(f"\n[yellow]Orphan nodes:[/yellow] {report['orphan_count']}")
        if report["orphan_sample"]:
            console.print(f"  Sample: {', '.join(report['orphan_sample'][:5])}")

    # Warnings
    if report["warnings"]:
        console.print("\n[bold]Warnings:[/bold]")
        for w in report["warnings"]:
            color = {"critical": "red", "warning": "yellow", "info": "blue"}.get(
                w["severity"], "white"
            )
            console.print(
                f"  [{color}]{w['severity'].upper()}[/{color}]: {w['message']}"
            )
    else:
        console.print("\n[green]No warnings — graph looks healthy.[/green]")


def _init_stores_if_needed(config_dir: Path, data_dir: Path) -> str:
    """Create ``data_dir/stores`` and write ``config_dir/config.yaml``.

    Leaves an existing ``config.yaml`` alone, but loads it: a file the registry
    refuses (an unknown key, an unresolved ``${VAR}``) raises ``ConfigError``
    here, so quickstart exits ``EXIT_STORE`` before it writes ``.gitignore`` or
    prints a register command for a server every later command would refuse to
    start. Returns the step name. ``config.yaml`` names ``data_dir``, which pins
    it: a truthy ``data_dir`` in ``config.yaml`` overrides ``TRELLIS_DATA_DIR`` in
    ``StoreRegistry.from_config_dir``, so project stores stay in the
    project even when a global ``TRELLIS_DATA_DIR`` is set.
    """
    # ``path_is_present``, not ``.exists()``: a dangling link, a link loop or a
    # config dir that is a file reads as absent to ``.exists()``, and the
    # first-run branch below would write a config through the link or crash on
    # the mkdir. Present-but-unreadable goes to ``from_config_dir``, which names
    # the file it could not read as a ``ConfigError`` (``EXIT_STORE``).
    if path_is_present(config_dir / "config.yaml"):
        from trellis.stores.registry import StoreRegistry  # noqa: PLC0415

        StoreRegistry.from_config_dir(config_dir=config_dir)
        return "stores_already_initialized"
    (data_dir / "stores").mkdir(parents=True, exist_ok=True)
    TrellisConfig(data_dir=str(data_dir)).save(config_dir=config_dir)
    return "stores_initialized"


def _mcp_register_argv(scope: str, config_dir: Path) -> list[str]:
    """Return the ``claude mcp add`` argv that registers ``trellis-mcp``.

    Printed for the user to run, never run here. ``claude mcp add`` is
    Claude Code's supported writer; the ``mcpServers`` entry quickstart
    used to merge into ``settings.json`` (``settings.local.json`` for
    project scope) is one Claude Code never reads.
    Project scope registers a local-scope server (this user, this
    directory) whose env points ``TRELLIS_CONFIG_DIR`` at ``config_dir``.
    ``-e`` is variadic, so it goes after the server name and before ``--``.
    """
    if scope == "project":
        return [
            "claude",
            "mcp",
            "add",
            "--scope",
            "local",
            "trellis",
            "-e",
            f"TRELLIS_CONFIG_DIR={config_dir}",
            "--",
            "trellis-mcp",
        ]
    return ["claude", "mcp", "add", "--scope", "user", "trellis", "--", "trellis-mcp"]


def _ensure_gitignore(project_dir: Path) -> str | None:
    """Add .trellis/ to .gitignore if missing. Returns step name or None."""
    gitignore = project_dir / ".gitignore"
    gitignore_line = ".trellis/"
    try:
        content = gitignore.read_text()
    except FileNotFoundError:
        gitignore.write_text(gitignore_line + "\n")
        return "gitignore_created"
    if gitignore_line in content.splitlines():
        return None
    with gitignore.open("a") as f:
        if not content.endswith("\n"):
            f.write("\n")
        f.write(gitignore_line + "\n")
    return "gitignore_updated"


def _print_skills_summary(
    skills: list[dict[str, str]], skills_dir: Path | None
) -> None:
    """Print the per-skill install lines for quickstart / install-skills."""
    if skills_dir is None:
        return
    console.print(f"  [cyan]Skills installed to:[/cyan] {escape(str(skills_dir))}")
    for entry in skills:
        name, status = entry["name"], entry["status"]
        if status == "skipped":
            console.print(
                f"    [dim]skipped[/dim] {name} (already present; --force to overwrite)"
            )
        elif status == "failed":
            console.print(
                f"    [red]failed[/red] {name}: {escape(entry.get('error', ''))}",
                soft_wrap=True,
            )
        else:
            console.print(f"    [green]{status}[/green] {name}")


def _print_agent_rule() -> None:
    """Print the subagent rule, and where the rest of the prompt text is.

    The rule is a paragraph to paste, so it is printed with markup, emoji and
    highlighting off and without wrapping: Rich would delete the ``[...]``
    placeholders in it and fold it at the console width.
    """
    console.print(
        "\n[bold]Agent rule[/bold] (add to every agent definition and CLAUDE.md):"
    )
    console.print(agent_rule_text(), markup=False, highlight=False, soft_wrap=True)
    console.print(
        "\nSystem prompt for API-key and non-Claude-Code clients: "
        "trellis admin show-prompt",
        markup=False,
        highlight=False,
        soft_wrap=True,
    )


def _print_quickstart_summary(
    steps: list[str],
    config_path: Path,
    register_argv: list[str],
    mcp_on_path: bool,
    skills: list[dict[str, str]] | None = None,
    skills_dir: Path | None = None,
) -> None:
    """Print human-readable quickstart summary.

    Ends with the agent rule when skills were installed and none failed, so a
    user who asked for skills is also told what a dispatched subagent needs.
    """
    console.print("[green]Quickstart complete![/green]\n")
    if "stores_initialized" in steps:
        console.print(f"  [cyan]Stores initialized:[/cyan] {escape(str(config_path))}")
    else:
        console.print(
            f"  [dim]Stores already initialized:[/dim] {escape(str(config_path))}"
        )
    if skills is not None:
        _print_skills_summary(skills, skills_dir)
    if not mcp_on_path:
        console.print(
            "\n  [yellow]Warning:[/yellow] trellis-mcp not found on PATH."
            '\n  Run: uv pip install -e ".\\[dev]"'
        )
    console.print("\n[bold]Register the MCP server with Claude Code (run once):[/bold]")
    # A user copies this line, so nothing may alter it: markup off (a path
    # can hold ``[...]``, which Rich would delete), and ``soft_wrap``
    # because Rich folds at the console width and a project path can push
    # this line past it. A folded command pastes as two lines, neither of
    # which runs.
    console.print(f"  {shlex.join(register_argv)}", markup=False, soft_wrap=True)
    console.print("\n[bold]Next steps:[/bold]")
    console.print("  1. Run the command above, then restart Claude Code")
    console.print("  2. Ask Claude to use get_context or save_experience")
    console.print(
        "\n[dim]Tip: Add experience graph usage guidance to your"
        " project's CLAUDE.md.[/dim]"
    )
    if skills is not None and not any(r["status"] == "failed" for r in skills):
        _print_agent_rule()


def _refuse_option(msg: str, output_format: str) -> NoReturn:
    """Print an invalid-option refusal in the chosen format and exit 2.

    The message quotes the value as typed, so the text arm escapes it: Rich
    reads a ``[word]`` as a style tag and deletes it.
    """
    if output_format == "json":
        typer.echo(json.dumps({"status": "error", "error": msg}))
    else:
        console.print(f"[red]Error:[/red] {escape(msg)}", soft_wrap=True)
    raise typer.Exit(EXIT_VALIDATION)


@admin_app.command()
def quickstart(
    scope: str = typer.Option("root", help="root (global) or project (local)"),
    force: bool = typer.Option(False, "--force", help="Overwrite existing skills"),
    with_skills: str | None = typer.Option(
        None,
        "--with-skills",
        help=(
            "Also install the drop-in agent skills. "
            "'user' -> ~/.claude/skills/, 'project' -> ./.claude/skills/. "
            "Omit to skip skill installation."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Initialize stores and print the command that registers the MCP server."""
    if scope not in ("root", "project"):
        _refuse_option(
            f"--scope must be 'root' or 'project', got {scope!r}", output_format
        )
    if with_skills is not None and with_skills not in ("user", "project"):
        _refuse_option(
            f"--with-skills must be 'user' or 'project', got {with_skills!r}",
            output_format,
        )
    project_dir = Path.cwd()
    if scope == "project":
        config_dir = project_dir / ".trellis"
        data_dir = config_dir / "data"
    else:
        config_dir, data_dir = get_config_dir(), get_data_dir()
    config_path = config_dir / "config.yaml"
    steps: list[str] = [_init_stores_if_needed(config_dir, data_dir)]
    register_argv = _mcp_register_argv(scope, config_dir)

    # Project scope extras
    if scope == "project":
        gi_step = _ensure_gitignore(project_dir)
        if gi_step:
            steps.append(gi_step)

    # Optional skill installation
    skills_results: list[dict[str, str]] | None = None
    skills_dir: Path | None = None
    if with_skills is not None:
        skills_dir = get_skills_target_dir(
            with_skills,
            project_dir=project_dir if with_skills == "project" else None,
        )
        skills_results = install_skills(skills_dir, force=force)
        any_failed = any(r["status"] == "failed" for r in skills_results)
        steps.append("skills_install_partial" if any_failed else "skills_installed")

    mcp_on_path = shutil.which("trellis-mcp") is not None

    if output_format == "json":
        payload: dict[str, Any] = {
            "status": "ok",
            "scope": scope,
            "steps": steps,
            # A list, not a string, so a machine consumer never re-parses
            # shell quoting. Printed, not run: ``steps`` records only what
            # quickstart did, so it carries no MCP step.
            "mcp_register_command": register_argv,
            "mcp_on_path": mcp_on_path,
        }
        if skills_results is not None:
            payload["skills"] = skills_results
            payload["skills_dir"] = str(skills_dir)
            payload["agent_rule"] = agent_rule_text()
        typer.echo(json.dumps(payload))
    else:
        _print_quickstart_summary(
            steps,
            config_path,
            register_argv,
            mcp_on_path,
            skills=skills_results,
            skills_dir=skills_dir,
        )


@admin_app.command("install-skills")
def install_skills_cmd(
    scope: str = typer.Argument(
        "user", help="user (~/.claude/skills/) or project (./.claude/skills/)"
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite skill directories that already exist"
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Install the drop-in agent skills into a Claude Code skills directory."""
    if scope not in ("user", "project"):
        _refuse_option(
            f"scope must be 'user' or 'project', got {scope!r}", output_format
        )

    skills_dir = get_skills_target_dir(
        scope,
        project_dir=Path.cwd() if scope == "project" else None,
    )
    results = install_skills(skills_dir, force=force)
    failed = [r for r in results if r["status"] == "failed"]

    if output_format == "json":
        typer.echo(
            json.dumps(
                {
                    "status": "partial" if failed else "ok",
                    "scope": scope,
                    "skills_dir": str(skills_dir),
                    "skills": results,
                    "agent_rule": agent_rule_text(),
                }
            )
        )
    else:
        if failed:
            console.print(
                f"[yellow]Skills install completed with "
                f"{len(failed)} failure(s).[/yellow]\n"
            )
        else:
            console.print("[green]Skills install complete![/green]\n")
        _print_skills_summary(results, skills_dir)
        if not failed:
            _print_agent_rule()
    if failed:
        raise typer.Exit(EXIT_INTERNAL)


@admin_app.command("show-prompt")
def show_prompt(
    variant: str = typer.Option(
        DEFAULT_VARIANT,
        "--variant",
        help=(
            "system (system prompt for an API-key client), claude-md "
            "(a section for CLAUDE.md or AGENTS.md) or agent-rule "
            "(the five-line subagent rule)."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Print the Trellis loop prompt for a client that gets no skills."""
    if variant not in PROMPT_VARIANTS:
        _refuse_option(
            f"--variant must be one of {', '.join(PROMPT_VARIANTS)}, got {variant!r}",
            output_format,
        )
    text = load_prompt(variant)
    if output_format == "json":
        emit_json({"variant": variant, "text": text})
    else:
        # The text is meant to be copied: it holds ``[...]`` placeholders and
        # backticks, and runs past any console width, so markup, highlighting
        # and wrapping are off. ``end=""`` because the file carries its own
        # final newline.
        console.print(text, markup=False, highlight=False, soft_wrap=True, end="")


def _memory_prompt_available() -> bool:
    """Verify the memory-extraction prompt template is importable.

    This is a forward-compat sentinel. Today the import always succeeds
    because the prompt ships with core; the check exists so a future
    refactor that moves the prompt behind an extra surfaces here, not
    as a runtime ``ImportError`` inside the MCP server. The caller
    treats the bool as authoritative ("extractor available / not"),
    so the ``False`` branch is documented graceful-degradation: log
    at ``debug`` so the missing-extra signal is recoverable from
    structured logs.
    """
    try:
        from trellis.extract.prompts.extraction import (  # noqa: F401, PLC0415
            MEMORY_EXTRACTION_V1,
        )
    # GRACEFUL-DEGRADATION: forward-compat sentinel — see docstring.
    # A future refactor that moves the prompt behind an extra surfaces
    # here as False, not as a runtime ImportError inside the MCP server.
    except ImportError as exc:
        structlog.get_logger(__name__).debug(
            "memory_prompt_import_failed",
            error=str(exc),
        )
        return False
    return True


def _resolve_extractor_llm(
    registry: Any,
) -> tuple[LLMRoute | None, LLMRoutingError | None, Any]:
    """Resolve the extractor's route and try to build its client.

    The extractor builds its client as ``LLMConsumer.MEMORY_EXTRACTION``, so
    the report resolves that consumer's route: a routed tier reports its own
    provider and model, and a malformed ``llm.tiers`` / ``llm.routes`` block
    is returned as the finding rather than raised as a traceback. No client
    is attempted when the route does not resolve.
    """
    try:
        route = registry.llm_route(LLMConsumer.MEMORY_EXTRACTION)
    except LLMRoutingError as exc:
        return None, exc, None

    # ``build_llm_client`` now raises ``BackendNotInstalledError`` when
    # the configured provider's optional SDK is missing. For this
    # diagnostic we surface that as "config-path unbuildable" — the
    # downstream status logic already covers the "blocked vs env
    # fallback" cases.
    try:
        llm_client = registry.build_llm_client(consumer=LLMConsumer.MEMORY_EXTRACTION)
    except BackendNotInstalledError:
        logger.debug("check_extractors_llm_sdk_not_installed", exc_info=True)
        llm_client = None
    return route, None, llm_client


def _build_check_extractors_report() -> dict[str, Any]:
    """Collect readiness signals for the ``save_memory`` extractor.

    Returns a structured report with the ``status``/``exit_code`` pair
    already filled in so the caller only renders it.
    """
    registry = _get_registry()
    route, routing_error, llm_client = _resolve_extractor_llm(registry)
    provider = None if route is None else route.provider
    model = None if route is None else route.model
    tier = None if route is None else route.tier

    env_fallback_available = any(os.environ.get(v) for v in _LLM_API_KEY_ENVS)
    # MCP's ``_build_llm_client`` skips the env-var fallback for a consumer
    # ``llm.routes`` pins to a tier, for a route declared ``local`` and for a
    # malformed routing block: the operator chose a model, and
    # ``OPENAI_API_KEY`` would run another one.
    env_fallback_applies = route is not None and not route.routed and not route.local
    env_fallback_usable = env_fallback_available and env_fallback_applies
    flag_raw = os.environ.get(MEMORY_EXTRACTION_FLAG, "").strip().lower()
    flag_set = flag_raw in TRUTHY

    config_buildable = llm_client is not None
    alias_resolver_ok = registry.knowledge.graph_store is not None
    memory_prompt_ok = _memory_prompt_available()

    warnings: list[dict[str, str]] = []

    # Status logic:
    # * BLOCKED — ``llm.tiers`` / ``llm.routes`` is malformed (whatever the
    #   flag: no consumer can build a client until it is fixed), or the flag
    #   is set AND no LLM client is obtainable from config or a usable env
    #   fallback. Extraction would silently skip in prod. Emits
    #   EXIT_INTERNAL (1) under the ADR — "blocked" is a deployment-
    #   misconfiguration probe failure, not a validation / policy /
    #   store error. was: code=2 (predates exit-code ADR)
    # * WARN (exit 1) — suboptimal but not fatal. Two sub-cases:
    #     (a) LLM buildable but flag unset.
    #     (b) Flag set, config-path unbuildable, but env fallback present.
    # * READY (exit 0) — flag set AND config-buildable LLM.
    if routing_error is not None:
        status = "blocked"
        exit_code = EXIT_INTERNAL
        warnings.append(
            {
                "severity": "critical",
                "signal": "llm_routing_invalid",
                "message": (
                    f"{routing_error.setting}: {routing_error.message} No LLM"
                    " consumer can build a client until this is fixed, and the"
                    " env-var fallback is disabled."
                ),
            }
        )
    elif flag_set and not config_buildable and not env_fallback_usable:
        status = "blocked"
        exit_code = EXIT_INTERNAL
        if tier is not None:
            warnings.append(
                {
                    "severity": "critical",
                    "signal": "routed_tier_unbuildable",
                    "message": (
                        "Feature flag is set but llm.routes.memory_extraction"
                        f" pins tier {tier!r}, which cannot build a client. A"
                        " routed consumer never falls back to the parent block"
                        " or to env vars — memory extraction will silently skip."
                    ),
                }
            )
        else:
            warnings.append(
                {
                    "severity": "critical",
                    "signal": "no_llm_client",
                    "message": (
                        "Feature flag is set but no LLM client can be built from"
                        " config or env — memory extraction will silently skip."
                    ),
                }
            )
    elif not flag_set and config_buildable:
        status = "warn"
        exit_code = EXIT_INTERNAL
        warnings.append(
            {
                "severity": "warning",
                "signal": "flag_unset",
                "message": (
                    f"{MEMORY_EXTRACTION_FLAG} is not set — memory extraction will"
                    " not run. Set it to '1' to opt in."
                ),
            }
        )
    elif flag_set and not config_buildable and env_fallback_usable:
        status = "warn"
        exit_code = EXIT_INTERNAL
        warnings.append(
            {
                "severity": "warning",
                "signal": "env_fallback_only",
                "message": (
                    "LLM client is not buildable from config; only env-var"
                    " fallback is available. Consider adding an llm: block"
                    f" to {get_config_dir() / 'config.yaml'}."
                ),
            }
        )
    elif flag_set and config_buildable:
        status = "ready"
        exit_code = EXIT_OK
    else:
        # Flag unset AND no LLM configured — inert but not wrong.
        status = "warn"
        exit_code = EXIT_INTERNAL
        warnings.append(
            {
                "severity": "warning",
                "signal": "flag_unset",
                "message": (
                    f"{MEMORY_EXTRACTION_FLAG} is not set — memory extraction"
                    " will not run."
                ),
            }
        )

    return {
        "status": status,
        "exit_code": exit_code,
        "llm_client": {
            "config_buildable": config_buildable,
            "tier": tier,
            "provider": provider,
            "model": model,
            "env_fallback_available": env_fallback_available,
            "env_fallback_applies": env_fallback_applies,
        },
        "feature_flag": {
            "name": MEMORY_EXTRACTION_FLAG,
            "set": flag_set,
        },
        "dependencies": {
            "alias_resolver": alias_resolver_ok,
            "llm_client": config_buildable or env_fallback_usable,
            "memory_prompt": memory_prompt_ok,
        },
        "warnings": warnings,
    }


def _print_check_extractors_report(report: dict[str, Any]) -> None:
    """Rich-formatted readiness report."""
    console.print("\n[bold]Tiered Extraction — Readiness Report[/bold]\n")

    llm = report["llm_client"]
    console.print("[bold]LLM client:[/bold]")
    tier = llm.get("tier")
    via = f"tier={escape(tier)}, " if tier else ""
    config_path = str(get_config_dir() / "config.yaml")
    if llm["config_buildable"]:
        provider = escape(llm.get("provider") or "?")
        model = escape(llm.get("model") or "(default)")
        console.print(
            f"  [green]OK[/green] configurable from {escape(config_path)}"
            f" ({via}provider={provider}, model={model})"
        )
    else:
        suffix = f" ({via.removesuffix(', ')})" if via else ""
        console.print(
            f"  [red]MISSING[/red] not configurable from {escape(config_path)}{suffix}",
            soft_wrap=True,
        )
    if llm["env_fallback_available"] and llm["env_fallback_applies"]:
        console.print(
            "  [green]OK[/green] OPENAI_API_KEY/ANTHROPIC_API_KEY env var is set"
            " (env fallback available)"
        )
    elif llm["env_fallback_available"]:
        console.print(
            "  [yellow]--[/yellow] OPENAI_API_KEY/ANTHROPIC_API_KEY env var is set"
            " but unused: the env fallback never applies to a routed consumer"
            " or a malformed routing block"
        )
    else:
        console.print(
            "  [yellow]--[/yellow] no OPENAI_API_KEY/ANTHROPIC_API_KEY env var"
            " (no env fallback)"
        )

    flag = report["feature_flag"]
    console.print("\n[bold]Memory-extraction feature flag:[/bold]")
    if flag["set"]:
        console.print(f"  [green]OK[/green] {flag['name']}=1")
    else:
        console.print(f"  [yellow]--[/yellow] {flag['name']} is not set")

    deps = report["dependencies"]
    console.print("\n[bold]Dependencies for save_memory extractor:[/bold]")
    dep_msgs = [
        ("alias_resolver", "alias resolver (graph_store — always available)"),
        ("llm_client", "LLM client (via registry config or env)"),
        ("memory_prompt", "memory prompt template"),
    ]
    for key, label in dep_msgs:
        if deps[key]:
            console.print(f"  [green]OK[/green] {label}")
        else:
            console.print(f"  [red]MISSING[/red] {label}")

    status_color = {
        "ready": "green",
        "warn": "yellow",
        "blocked": "red",
    }.get(report["status"], "white")
    console.print(
        f"\nStatus: [{status_color}]{report['status'].upper()}[/{status_color}]"
    )

    if report["warnings"]:
        console.print("\n[bold]Warnings:[/bold]")
        for w in report["warnings"]:
            color = {"critical": "red", "warning": "yellow", "info": "blue"}.get(
                w["severity"], "white"
            )
            console.print(
                f"  [{color}]{w['severity'].upper()}[/{color}]: {escape(w['message'])}"
            )


@admin_app.command("check-extractors")
def check_extractors(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Report readiness of the ``save_memory`` tiered-extraction pipeline.

    Exit codes (see ``trellis_cli.exit_codes`` /
    ``docs/design/adr-cli-exit-codes.md``):

    * :data:`~trellis_cli.exit_codes.EXIT_OK` — READY (LLM client
      buildable AND feature flag set).
    * :data:`~trellis_cli.exit_codes.EXIT_INTERNAL` — WARN or BLOCKED.
      WARN: buildable but flag unset, or flag set with only env-var
      fallback available. BLOCKED: flag set AND no LLM client
      obtainable anywhere — extraction would silently skip in prod — or
      ``llm.tiers`` / ``llm.routes`` is malformed, whatever the flag.

    The client is resolved as ``LLMConsumer.MEMORY_EXTRACTION``: when
    ``llm.routes`` pins that consumer to a tier, the report names the tier
    and its model, and an env-var key does not count as a fallback.
    """
    report = _build_check_extractors_report()
    if output_format == "json":
        typer.echo(json.dumps(report, indent=2))
    else:
        _print_check_extractors_report(report)
    if report["exit_code"] != 0:
        raise typer.Exit(code=report["exit_code"])


@admin_app.command("llm-routes")
def llm_routes(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Show the tier, provider and model each LLM consumer builds from.

    Resolves ``llm.tiers`` / ``llm.routes`` for every
    :class:`~trellis.llm.routing.LLMConsumer` without building a client.
    ``credential_source`` says where a key would come from right now
    (``env``, ``literal`` or ``null`` for none); the key itself is never
    read out.

    Exit codes: :data:`~trellis_cli.exit_codes.EXIT_OK` when the routing
    block resolves, :data:`~trellis_cli.exit_codes.EXIT_STORE` when it is
    malformed — the code the CLI boundary gives every ``ConfigError`` —
    on either format.
    """
    registry = _get_registry()
    routes: list[dict[str, Any]] = []
    error: dict[str, Any] | None = None
    try:
        routes = [registry.llm_route(consumer).describe() for consumer in LLMConsumer]
    except LLMRoutingError as exc:
        error = {"setting": exc.setting, "message": exc.message}

    if output_format == "json":
        status = "ok" if error is None else "error"
        emit_json({"status": status, "routes": routes, "error": error})
    elif error is not None:
        console.print(
            f"[red]{escape(str(error['setting']))}: {escape(error['message'])}[/red]",
            soft_wrap=True,
        )
    else:
        table = Table(title="LLM routes")
        columns = ("Consumer", "Tier", "Provider", "Model", "Effort", "Base URL", "Key")
        for column in columns:
            table.add_column(column)
        for row in routes:
            key = row["credential_source"] or "none"
            if row["api_key_env"]:
                key = f"{key} ({row['api_key_env']})"
            if row["workspace_id_env"]:
                key = f"{key}, workspace ({row['workspace_id_env']})"
            table.add_row(
                *(
                    escape(str(value)) if value is not None else "-"
                    for value in (
                        row["consumer"],
                        row["tier"] or "(parent)",
                        row["provider"],
                        row["model"],
                        row["reasoning_effort"],
                        row["base_url"],
                        key,
                    )
                )
            )
        console.print(table)
    if error is not None:
        raise typer.Exit(code=EXIT_STORE)


@admin_app.command("check-plugins")
def check_plugins(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Report discovered plugins (entry-point extensions) and their status.

    Walks every known entry-point group (``trellis.stores.*``,
    ``trellis.llm.providers``, ``trellis.extractors``,
    ``trellis.classifiers``, ``trellis.rerankers``,
    ``trellis.policies``, ``trellis.search_strategies``,
    ``trellis.llm.embedders``) and reports each plugin's status:

    * ``LOADED`` — plugin imported cleanly; will be available at
      runtime.
    * ``SHADOWED`` — plugin uses the same name as a built-in; the
      built-in wins unless ``TRELLIS_PLUGIN_OVERRIDE=1`` is set.
    * ``BLOCKED`` — plugin is declared but the module or class
      couldn't be imported.  Silent in prod — this is the case the
      probe most wants to catch.

    Exit codes: ``0`` clean, ``1`` shadowing only, ``2`` any blocked.
    """
    from trellis.plugins import collect_plugin_report  # noqa: PLC0415

    report = collect_plugin_report()
    if output_format == "json":
        payload = {
            "loaded": report.loaded_count,
            "blocked": report.blocked_count,
            "shadowed": report.shadowed_count,
            "exit_code": report.exit_code,
            "groups_checked": report.groups_checked,
            "plugins": [p.to_dict() for p in report.plugins],
        }
        typer.echo(json.dumps(payload, indent=2))
    else:
        _print_check_plugins_report(report)
    if report.exit_code != 0:
        raise typer.Exit(code=report.exit_code)


def _print_check_plugins_report(report: Any) -> None:
    """Pretty-print a :class:`trellis.plugins.PluginReport`."""
    summary = Table(title="Trellis Plugins")
    summary.add_column("Metric", style="cyan")
    summary.add_column("Count")
    summary.add_row("Groups checked", str(len(report.groups_checked)))
    summary.add_row("Loaded", f"[green]{report.loaded_count}[/green]")
    summary.add_row("Shadowed", f"[yellow]{report.shadowed_count}[/yellow]")
    summary.add_row("Blocked", f"[red]{report.blocked_count}[/red]")
    console.print(summary)

    if not report.plugins:
        console.print(
            "\n[dim]No plugins discovered.  This is expected for a "
            "stock install; see docs/design/adr-plugin-contract.md for "
            "the contract.[/dim]"
        )
        return

    table = Table(title="Discovered plugins")
    table.add_column("Group", style="cyan")
    table.add_column("Name")
    table.add_column("Target")
    table.add_column("Package")
    table.add_column("Status")
    table.add_column("Reason")
    for p in report.plugins:
        status_color = {
            "LOADED": "green",
            "SHADOWED": "yellow",
            "BLOCKED": "red",
        }.get(p.status, "white")
        dist = p.distribution or "-"
        if p.distribution_version:
            dist = f"{dist} {p.distribution_version}"
        table.add_row(
            p.group,
            p.name,
            p.value,
            dist,
            f"[{status_color}]{p.status}[/{status_color}]",
            p.reason or "-",
        )
    console.print(table)


def _report_refusal(message: str, *, output_format: str | None = None) -> None:
    """Report a refused command on the caller's ``--format``.

    ``--format json`` gets the ``{"status": "error", "message": ...}`` object
    its neighbours emit; text keeps its Rich line. The exit stays at each call
    site, below this branch, so both formats reach it
    (``tests/unit/test_format_exit_parity_rule.py``). A helper that exits on
    some paths has no format to take, so ``output_format=None`` reads the
    running command's (``active_output_format``).
    """
    if (output_format or active_output_format()) == "json":
        emit_json({"status": "error", "message": message})
    else:
        console.print(f"[red]{escape(message)}[/red]", soft_wrap=True)


def _report_migration_abort(sanitized: str, *, output_format: str) -> None:
    """Report a ``migrate-graph`` run a store error stopped, on its ``--format``.

    Text is two lines (the message, then the next step); JSON is one object
    with the next step under ``hint``, so the message reads as a sentence.
    """
    hint = "Re-run with --continue-on-error to capture all failures in one pass."
    if output_format == "json":
        emit_json(
            {
                "status": "error",
                "message": f"Migration aborted: {sanitized}",
                "hint": hint,
            }
        )
        return
    console.print(f"[red]Migration aborted: {escape(sanitized)}[/red]", soft_wrap=True)
    console.print(f"[yellow]{hint}[/yellow]")


def _graph_open_failure(path: Path, exc: Exception) -> TrellisError:
    """The typed error for a graph store that would not open from *path*.

    ``TypeError`` is a ``graph:`` value the backend cannot use, so it is a
    ``ConfigError``; anything else is the store failing to open, a
    ``StoreError``. Both exit ``EXIT_STORE`` through the CLI boundary, in
    either ``--format``, as a refused or unreachable Bolt store already does.
    The message carries a fixed description for each class of error: an OS
    reason, a SQLite error's own text (which names no path or value), or only
    the class name for a driver whose text can quote a host, a DSN or a row.
    The error stays on ``__cause__``.
    """
    if isinstance(exc, TypeError):
        detail = sanitize_error_message(str(exc))
        msg = (
            f"The 'graph:' block in {path} has a value its backend cannot use: {detail}"
        )
        return ConfigError(msg, setting="graph")
    if isinstance(exc, OSError):
        reason = describe_os_error(exc)
    elif isinstance(exc, sqlite3.Error):
        reason = f"{type(exc).__name__}: {exc}"
    else:
        reason = type(exc).__name__
    return StoreError(
        f"Could not open the graph store described by {path}: {reason}",
        store="graph",
    )


def _load_graph_store_from_yaml(path: Path) -> Any:
    """Build a ``GraphStore`` from a single-block YAML config file.

    The file must contain a ``graph:`` block with ``backend`` plus
    backend-specific kwargs (``uri``, ``user``, ``password`` for Neo4j;
    ``dsn`` for Postgres; ``db_path`` for SQLite). Used by
    ``migrate-graph`` so the source and destination can be specified
    independently of the operator's main config.
    """
    import yaml  # noqa: PLC0415

    from trellis.stores.registry import StoreRegistry  # noqa: PLC0415

    # ``path_is_present``, not ``Path.exists()``, which calls a symlink loop or
    # a path through a regular file absent and raises on an unsearchable parent
    # or an overlong name. The read below reports each with the OS's reason.
    if not path_is_present(path):
        _report_refusal(f"Config file not found: {path}")
        raise typer.Exit(code=EXIT_VALIDATION)

    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        _report_refusal(f"Could not read {path}: {exc.strerror or str(exc)}")
        raise typer.Exit(code=EXIT_VALIDATION) from None
    except UnicodeDecodeError as exc:
        _report_refusal(
            f"Could not read {path}: it is not valid {exc.encoding} text "
            f"(byte offset {exc.start})"
        )
        raise typer.Exit(code=EXIT_VALIDATION) from None
    try:
        data = yaml.safe_load(text) or {}
    except Exception as exc:
        # ``str(exc)`` prints the offending line, which can hold a password.
        _report_refusal(f"Invalid YAML in {path}: {describe_yaml_error(exc)}")
        raise typer.Exit(code=EXIT_VALIDATION) from None

    graph_block = data.get("graph") if isinstance(data, dict) else None
    if not isinstance(graph_block, dict) or "backend" not in graph_block:
        _report_refusal(f"{path} must contain a 'graph:' block with a 'backend' key")
        raise typer.Exit(code=EXIT_VALIDATION)

    config: dict[str, Any] = {"graph": graph_block}
    # SQLite backend needs stores_dir for default db_path resolution.
    stores_dir: Path | None = None
    if graph_block.get("backend") == "sqlite" and "db_path" not in graph_block:
        stores_dir = path.parent / "migrate-stores"
    registry = StoreRegistry(config=config, stores_dir=stores_dir)
    try:
        return registry, registry.knowledge.graph_store
    except TrellisError:
        registry.close()
        raise
    except Exception as exc:
        # The backend opens its store here and raises its driver's own class:
        # ``sqlite3.DatabaseError`` for a file that is not a database,
        # ``OSError`` for a directory it cannot create, ``TypeError`` for a
        # value of the wrong type. None is a ``TrellisError``, so the CLI
        # boundary let each out as a traceback and exit 1.
        registry.close()
        raise _graph_open_failure(path, exc) from exc


#: A ``valid_to`` cutoff past every closed row, so a dry-run ``compact_versions``
#: counts all of a store's history.
_AFTER_EVERY_VERSION = datetime(9999, 12, 31, tzinfo=UTC)

#: Stores a graph copy does not touch. ``migrate-graph`` reads and writes the
#: graph and nothing else, so a success line must not read as "the store moved".
_MIGRATE_GRAPH_NOT_MOVED = (
    "documents",
    "traces",
    "event_log",
    "vectors",
    "blobs",
    "feedback",
)

#: Why a clean run can still leave current rows behind. The migrator reads edges
#: and aliases through the current nodes (``get_edges(node, "outgoing")`` and
#: ``get_aliases(node)``), so a row attached to an id with no current node is
#: never read.
_MIGRATE_GRAPH_UNREACHED_NOTE = (
    "edges and aliases are read through the current nodes, so an edge whose "
    "source id, or an alias whose owner id, has no current node is not copied; "
    "the edges are counted, the aliases are not"
)


@dataclass(frozen=True)
class _LeftBehind:
    """What the source still holds after a finished copy; ``None`` is "not counted"."""

    version_rows: dict[str, int] | None
    edges_not_reached: int | None


def _count_source_version_rows(store: Any) -> dict[str, int] | None:
    """Count the closed (``valid_to`` set) rows a current-rows copy leaves behind.

    ``GraphStore.compact_versions(dry_run=True)`` counts exactly those rows per
    table and deletes none, so the count needs no new store method. ``None``
    means the store could not say: a backend that does not implement it, or a
    read that failed. The caller reports "not counted" for that, never ``0``,
    which would claim no history was left. The copy has finished by the time
    this runs and the count is advisory, so a failure here, in the read or in
    shaping its result, is logged and never fails it.
    """
    try:
        counted = store.compact_versions(_AFTER_EVERY_VERSION, dry_run=True)
        rows = {
            "nodes": counted.nodes_compacted,
            "edges": counted.edges_compacted,
            "aliases": counted.aliases_compacted,
        }
    except Exception as exc:
        logger.warning(
            "migrate_graph_version_count_failed", error_class=type(exc).__name__
        )
        return None
    return rows


def _count_current_edges_not_reached(store: Any, report: Any) -> int | None:
    """Count current source edges the run never read.

    ``count_edges()`` is current edges only (``valid_to IS NULL``) on every
    backend, and the migrator reads each current edge at most once, through its
    source node, so the difference is the current edges attached to an id with
    no current node (plus the edges of a node whose ``get_edges`` step failed,
    which ``step_failures`` names). ``None`` means "not counted", never ``0``,
    for the same reason as :func:`_count_source_version_rows`.
    """
    try:
        unreached = int(max(store.count_edges() - report.edges_read, 0))
    except Exception as exc:
        logger.warning(
            "migrate_graph_edge_count_failed", error_class=type(exc).__name__
        )
        return None
    return unreached


def _count_left_behind(store: Any, report: Any) -> _LeftBehind:
    return _LeftBehind(
        version_rows=_count_source_version_rows(store),
        edges_not_reached=_count_current_edges_not_reached(store, report),
    )


def _migrate_graph_scope(report: Any, left: _LeftBehind) -> dict[str, Any]:
    """What a ``migrate-graph`` run did and did not carry over.

    Built from what the run read, so the JSON payload and the text lines
    (``_migrate_graph_scope_lines``) come from one source. In a dry run
    ``current_rows_copied`` counts what would be written, as ``nodes_written``
    does.
    """
    return {
        "copies": "current graph rows only (nodes, edges, aliases)",
        "current_rows_copied": {
            "nodes": report.nodes_written,
            "edges": report.edges_written,
            "aliases": report.aliases_written,
        },
        "source_version_rows_counted": left.version_rows is not None,
        "source_version_rows_not_copied": left.version_rows,
        "current_edges_not_reached_counted": left.edges_not_reached is not None,
        "current_edges_not_reached": left.edges_not_reached,
        "unreached_note": _MIGRATE_GRAPH_UNREACHED_NOTE,
        "timestamps_preserved": False,
        # The ABC's ``upsert_node``, ``upsert_edge`` and ``upsert_alias`` take no
        # timestamp, so the destination stamps every row it writes
        # (``test_the_graph_abc_accepts_no_timestamp_to_carry_over``). Which
        # columns a row has differs by table and backend, so none is listed.
        "timestamps_note": (
            "the destination sets each row's timestamps (for example created_at "
            "and valid_from) when it writes the row, and edge and alias ids are "
            "new; the source's values are not carried over"
        ),
        "not_moved": list(_MIGRATE_GRAPH_NOT_MOVED),
    }


def _migrate_graph_scope_lines(scope: dict[str, Any], *, dry_run: bool) -> list[str]:
    """The text-format rendering of ``_migrate_graph_scope``, printed on every run."""
    copied = scope["current_rows_copied"]
    verb = "Would copy" if dry_run else "Copied"
    lines = [
        (
            f"{verb} current graph rows only: nodes={copied['nodes']} "
            f"edges={copied['edges']} aliases={copied['aliases']}."
        )
    ]
    left = scope["source_version_rows_not_copied"]
    if left is None:
        lines.append(
            "Source version rows not copied: not counted (the source store could "
            "not report them)."
        )
    else:
        lines.append(
            "Source version rows not copied (closed history): "
            f"nodes={left['nodes']} edges={left['edges']} aliases={left['aliases']}."
        )
    unreached = scope["current_edges_not_reached"]
    if unreached is None:
        lines.append(
            "Current edges not reached: not counted (the source store could not "
            "report them)."
        )
    else:
        lines.append(f"Current edges not reached: {unreached}.")
    lines.append(f"Not reached: {scope['unreached_note']}.")
    lines.append(f"Timestamps are not preserved: {scope['timestamps_note']}.")
    lines.append("Not moved by this command: " + ", ".join(scope["not_moved"]) + ".")
    return lines


def _print_migrate_graph_scope(scope: dict[str, Any], *, dry_run: bool) -> None:
    """Print the scope lines. Constants and counts only, so ``markup=False``;
    ``soft_wrap`` keeps each statement on one line for a script reading them."""
    for line in _migrate_graph_scope_lines(scope, dry_run=dry_run):
        console.print(line, markup=False, soft_wrap=True)


@admin_app.command("migrate-graph")
def migrate_graph(
    from_config: Path = typer.Option(  # noqa: B008
        ...,
        "--from-config",
        "-f",
        help="YAML file with a single 'graph:' block describing the source store.",
    ),
    to_config: Path = typer.Option(  # noqa: B008
        ...,
        "--to-config",
        "-t",
        help="YAML file with a single 'graph:' block describing the destination store.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "Walk and count, don't write to the destination. Records no "
            "meta-Activity either."
        ),
    ),
    max_nodes: int = typer.Option(
        100_000,
        "--max-nodes",
        help="Safety cap. Source graphs above this need paginated iteration.",
    ),
    continue_on_error: bool = typer.Option(
        False,
        "--continue-on-error",
        help=(
            "Capture per-step failures into the report and keep going instead "
            "of raising on the first one. Default behavior raises loudly so "
            "partial migrations are visible."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this migration as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Copy current graph data (nodes + edges + aliases) between backends.

    This copies current graph rows only. Closed history rows (the SCD-2
    versions behind ``as_of`` reads and node history) are not copied, and the
    run counts them when the source store can. Timestamps are not preserved:
    the destination sets each row's timestamps when it writes the row. Edges
    and aliases are read through the current nodes, so one attached to an id
    with no current node is not copied; the run counts those edges, and
    aliases have no count. Documents, traces, the event log, vectors, blobs,
    feedback and the policy file are not moved by this command, and none of
    them has a migration tool. A run that finishes states these limits beside
    its counts in either ``--format``. A run aborted by a store error (exit 5)
    answers with a ``{"status": "error", ...}`` object under ``--format json``
    and no ``copy_scope``, and the destination may hold a partial copy.
    ``--dry-run`` still creates the destination database and its schema, and a
    read-only snapshot cannot be the source.

    POC scope: current versions only, in-memory snapshot up to
    ``--max-nodes``. Idempotent on retry — a destination that already
    has a row with the same ``node_id`` (or alias source/raw_id) is
    skipped, not overwritten. An edge already on the destination is
    skipped too, so a re-run does not backfill provenance onto an edge
    an earlier copy wrote without it. A re-run therefore adds rows the
    destination lacks; it neither updates a row that changed on the source
    nor removes one deleted there.

    Both ``--from-config`` and ``--to-config`` accept a YAML file with
    a single ``graph:`` block matching the shape used in
    ``docs/deployment/recommended-config.yaml``. Example for migrating
    SQLite (default install) to a Neo4j AuraDB instance::

        # /tmp/from.yaml
        graph:
          backend: sqlite
          db_path: ~/.trellis/data/stores/graph.db

        # /tmp/to.yaml
        graph:
          backend: neo4j
          uri: neo4j+s://abcd1234.databases.neo4j.io
          user: abcd1234
          password: <from console>
          database: abcd1234

        trellis admin migrate-graph -f /tmp/from.yaml -t /tmp/to.yaml --dry-run
    """
    from trellis.migrate import (  # noqa: PLC0415
        GraphMigrator,
        MigrationCapacityExceededError,
        MigrationStepError,
    )
    from trellis.mutate.commands import BatchStrategy  # noqa: PLC0415

    src_registry, src_store = _load_graph_store_from_yaml(from_config)
    dst_registry, dst_store = _load_graph_store_from_yaml(to_config)

    strategy = (
        BatchStrategy.CONTINUE_ON_ERROR
        if continue_on_error
        else BatchStrategy.STOP_ON_ERROR
    )

    with wrap_cli_meta_analysis(
        agent_suffix="admin",
        analyzer_name="cli.admin.migrate-graph",
        disabled=no_meta_trace,
        dry_run=dry_run,
    ) as _meta_record:
        try:
            migrator = GraphMigrator(src_store, dst_store, max_nodes=max_nodes)
            try:
                report = migrator.run(dry_run=dry_run, strategy=strategy)
            except MigrationCapacityExceededError as exc:
                # A refusal of the arguments given, not a bug: re-run with a
                # larger ``--max-nodes``. ``EXIT_INTERNAL`` reads "file this
                # with a traceback" (``docs/design/adr-cli-exit-codes.md``).
                _report_refusal(str(exc), output_format=output_format)
                raise typer.Exit(code=EXIT_VALIDATION) from exc
            except MigrationStepError as exc:
                # str(exc) embeds the destination store's own error
                # text, which can quote the row value that tripped it.
                _report_migration_abort(
                    sanitize_error_message(str(exc)), output_format=output_format
                )
                raise typer.Exit(code=EXIT_STORE) from exc
            # Read while the source is still open. The migration writes no
            # rows to the source (opening it can still run schema setup).
            left = _count_left_behind(src_store, report)
        finally:
            # Close in dest-first order so the source connection survives
            # if the dest close blows up — diagnostics may need to
            # re-read source.
            dst_registry.close()
            src_registry.close()
        if _meta_record.enabled and not dry_run:
            _meta_record.produced_finding(
                f"migrate-graph-{report.nodes_written}-nodes",
                finding_type="GraphMigrationReport",
            )

    # Whether the migration failed is a property of the run, not of how it
    # gets rendered (#437). The exit therefore sits *below* the format
    # branch, where both surfaces reach it. While it lived inside the
    # ``else`` only, ``--format json`` — the surface built for the caller
    # that actually checks the exit code — reported success for a failed
    # store migration, so a script doing the documented thing was strictly
    # worse off than one scraping human text.
    failed = bool(report.errors)

    if output_format == "json":
        from dataclasses import asdict  # noqa: PLC0415

        # Errors are list[tuple] which json doesn't serialize directly.
        # The report keeps the raw text for library callers; only this
        # payload, which reaches stdout, is sanitized.
        payload = asdict(report)
        payload["errors"] = [
            {"target": target, "message": sanitize_error_message(msg)}
            for target, msg in payload["errors"]
        ]
        # The traceback is dropped, not sanitized: it repeats the text of
        # every chained exception, and a sanitized traceback is either the
        # marker or its first 500 characters, which can quote a cause.
        for failure in payload["step_failures"]:
            failure["message"] = sanitize_error_message(failure["message"])
            del failure["traceback"]
        # ``status`` is the house contract for --format json callers
        # (docs/design/adr-cli-exit-codes.md), and it is derived from the
        # same ``failed`` flag as the exit code so the two cannot
        # disagree. A ``status`` of "error" beside an exit code of 0 would
        # have been a third signal, not a fix.
        payload["status"] = "error" if failed else "ok"
        payload["copy_scope"] = _migrate_graph_scope(report, left)
        emit_json(payload, indent=2)
    else:
        if report.dry_run:
            console.print(f"[yellow]{report.summary()}[/yellow]")
        else:
            console.print(f"[green]{report.summary()}[/green]")
        _print_migrate_graph_scope(
            _migrate_graph_scope(report, left), dry_run=report.dry_run
        )
        if failed:
            console.print()
            console.print("[red]Errors:[/red]")
            for target, msg in report.errors:
                # ``target`` is the legacy graph key the migration choked
                # on — an identifier the operator re-runs against. ``msg``
                # is sanitized as in the JSON branch above.
                sanitized_msg = escape(sanitize_error_message(msg))
                console.print(
                    f"  [red]{escape(target)}[/red]: {sanitized_msg}", soft_wrap=True
                )

    if failed:
        raise typer.Exit(code=EXIT_STORE)


# ---------------------------------------------------------------------------
# Schedule registry + job-run records. The container
# never touches crontab; a host-side dispatcher (documented, not installed,
# at docs/ops/job-dispatcher.sh.example) calls due-jobs, execs each due job's
# argv directly (never through a shell) or, for a host-only job, resolves
# $TRELLIS_HOST_JOBS_DIR/<name> itself, and calls record-job-run once per
# execution. schedule.json holds no command at all — due-jobs joins each row
# with trellis.schedule.catalog.JOB_CATALOG by name; see that module and
# src/trellis/stores/schedule_store.py's module docstring for the full
# boundary argument.
# ---------------------------------------------------------------------------


def _render_schedule_degradation(degraded: dict[str, Any] | None) -> None:
    """Print the schedule store's degraded state, or nothing at all.

    Mirrors ``trellis_cli.policy._render_degradation`` — same markup and
    wrapping hazards (an exception ``detail`` can contain ``[...]``; a long
    ``mv`` recovery command must survive as one line), same fix.
    """
    if not degraded:
        return
    console.print(
        f"  [bold red]SCHEDULE STORE DEGRADED[/bold red] — "
        f"{escape(str(degraded['reason']))}: {escape(str(degraded['detail']))}",
        soft_wrap=True,
    )
    console.print(
        f"    file: [cyan]{escape(str(degraded['path']))}[/cyan] "
        f"({degraded['rows_loaded']} job(s) readable, "
        f"{escape(str(degraded['rows_skipped_display']))} not)",
        soft_wrap=True,
    )
    console.print(
        "    Writes are refused so the file is intact. This listing is a "
        "partial view, not the whole registry.",
        soft_wrap=True,
    )
    console.print(
        f"    To reset: [bold]{escape(str(degraded['recovery']))}[/bold]",
        soft_wrap=True,
    )


def _last_completed_job_run(event_log: EventLog, job_name: str) -> datetime | None:
    """The ``finished_at`` of the most recent ``JOB_RUN_COMPLETED`` for *job_name*.

    Reads the payload's own ``finished_at`` rather than the event's
    ``occurred_at``. The two coincide for a live dispatcher — it calls
    ``record-job-run`` immediately after the job exits — but only the
    payload field is correct for a backfilled or replayed row, and nothing
    here needs to assume it is never one.
    """
    events = event_log.get_events(
        event_type=EventType.JOB_RUN_COMPLETED,
        entity_id=f"job:{job_name}",
        order="desc",
        limit=1,
    )
    if not events:
        return None
    raw = events[0].payload.get("finished_at")
    if not isinstance(raw, str):
        return None
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        return None


@admin_app.command("record-job-run")
def record_job_run(
    job: str = typer.Option(..., "--job", help="Job name (schedule registry key)."),
    duration_ms: int = typer.Option(
        ..., "--duration-ms", min=0, help="Wall-clock duration of the run, in ms."
    ),
    exit_code: int = typer.Option(
        ..., "--exit-code", help="The job process's own exit code."
    ),
    status: str = typer.Option(
        "",
        "--status",
        help=(
            "Free-form status label (default: 'ok' or 'failed', derived "
            "from --exit-code). Use e.g. 'skipped_overlap' when the "
            "dispatcher's flock meant the job never ran."
        ),
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Record one job execution as a JOB_RUN_STARTED / JOB_RUN_COMPLETED pair.

    Modeled on ``CAPTURE_SWEEP_COMPLETED``: a plain audit record of what a
    dispatcher ran, not a governed mutation — there is no state these
    events gate, so they go straight to the EventLog rather than through
    ``MutationExecutor``. Call this once, immediately after the job
    process exits; ``started_at`` is derived as ``now - duration_ms``
    rather than taken as a second argument, since the dispatcher already
    has to measure the duration and a wrapper calling this correctly
    cannot make the two disagree.

    Recording a *failed* job's run (a nonzero ``--exit-code``) is itself a
    successful CLI call and exits 0 — "the dispatcher ran this job and it
    failed" is exactly the fact this command exists to durably record.
    Only a failure to write both events (EventLog unavailable) is this
    command's own failure, and exits non-zero.
    """
    if output_format not in ("text", "json"):
        typer.echo(
            f"Unsupported --format {output_format!r}; expected one of: text, json"
        )
        raise typer.Exit(code=EXIT_VALIDATION)

    now = utc_now()
    started_at = now - timedelta(milliseconds=duration_ms)
    resolved_status = status.strip() or ("ok" if exit_code == 0 else "failed")
    run_id = None
    error: str | None = None
    try:
        from trellis.core.ids import generate_ulid  # noqa: PLC0415

        run_id = generate_ulid()
        event_log = get_event_log()
        entity_id = f"job:{job}"
        event_log.emit(
            EventType.JOB_RUN_STARTED,
            source="trellis.admin.record_job_run",
            entity_id=entity_id,
            entity_type="scheduled_job",
            payload={
                "job": job,
                "run_id": run_id,
                "started_at": started_at.isoformat(),
            },
        )
        event_log.emit(
            EventType.JOB_RUN_COMPLETED,
            source="trellis.admin.record_job_run",
            entity_id=entity_id,
            entity_type="scheduled_job",
            payload={
                "job": job,
                "run_id": run_id,
                "started_at": started_at.isoformat(),
                "finished_at": now.isoformat(),
                "duration_ms": duration_ms,
                "exit_code": exit_code,
                "status": resolved_status,
            },
        )
    except Exception as exc:
        error = sanitize_error_message(str(exc))

    failed = error is not None

    if output_format == "json":
        payload: dict[str, Any] = {
            "status": "error" if failed else "ok",
            "job": job,
            "run_id": run_id,
            "exit_code": exit_code,
            "job_status": resolved_status,
            "recorded": not failed,
        }
        if failed:
            payload["message"] = error
        emit_json(payload, indent=2)
    elif failed:
        console.print(
            f"[red]Failed to record job run for {escape(job)}: "
            f"{escape(str(error))}[/red]",
            soft_wrap=True,
        )
    else:
        console.print(
            f"Recorded [bold]{escape(job)}[/bold]: "
            f"exit_code={exit_code} status={escape(resolved_status)}"
        )

    if failed:
        raise typer.Exit(code=EXIT_STORE)


@admin_app.command("due-jobs")
def due_jobs(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """List schedule-registry jobs that are due to run now.

    Due-ness (``trellis.core.cron.is_job_due``) combines, per job:
    ``enabled`` (false always wins), ``run_requested_at`` (a manual "Run
    now" newer than the last completed run is always due — the only way a
    ``cadence: null`` job is ever due), and ``cadence`` against the most
    recent ``JOB_RUN_COMPLETED`` for that job name. A job that has never
    completed is always due.

    Every due row is joined with its
    :data:`trellis.schedule.catalog.JOB_CATALOG` entry by name — the
    schedule file never supplies a command. A Trellis-native job reports
    its catalog ``argv``; a host-only job reports ``command: null`` and
    ``host_only: true``, a marker the dispatcher turns into
    ``$TRELLIS_HOST_JOBS_DIR/<name>`` itself, never a path this command
    emits.

    Works on a degraded schedule file — the jobs that parsed are still
    checked — but says so and exits
    :data:`~trellis_cli.exit_codes.EXIT_STORE` rather than 0: a partial
    due-jobs answer presented as complete is the failure mode a dispatcher
    must not see silently.
    """
    if output_format not in ("text", "json"):
        typer.echo(
            f"Unsupported --format {output_format!r}; expected one of: text, json"
        )
        raise typer.Exit(code=EXIT_VALIDATION)

    store = get_schedule_store()
    jobs = store.list()
    degradation = store.degradation
    degraded = degradation.to_dict() if degradation else None
    file_present = path_is_present(store.path)

    event_log = get_event_log()
    now = utc_now()
    due: list[dict[str, Any]] = []
    for schedule_job in jobs:
        last_completed_at = _last_completed_job_run(event_log, schedule_job.name)
        from trellis.core.cron import is_job_due  # noqa: PLC0415

        if is_job_due(
            enabled=schedule_job.enabled,
            cadence=schedule_job.cadence,
            run_requested_at=schedule_job.run_requested_at,
            last_completed_at=last_completed_at,
            now=now,
        ):
            # ScheduledJob.name is validated against JOB_CATALOG on every
            # load, so this lookup cannot miss for a row store.list()
            # returned. due-jobs never reads a command from the file —
            # only this catalog join supplies one.
            spec = JOB_CATALOG[schedule_job.name]
            due.append(
                {
                    "name": schedule_job.name,
                    "command": list(spec.argv) if spec.argv is not None else None,
                    "host_only": spec.host_only,
                    "cadence": schedule_job.cadence,
                    "timeout_seconds": (
                        schedule_job.timeout_seconds
                        if schedule_job.timeout_seconds is not None
                        else spec.default_timeout_seconds
                    ),
                    "last_completed_at": (
                        last_completed_at.isoformat() if last_completed_at else None
                    ),
                    "run_requested_at": (
                        schedule_job.run_requested_at.isoformat()
                        if schedule_job.run_requested_at
                        else None
                    ),
                }
            )

    if output_format == "json":
        payload = {
            "status": "degraded" if degraded else "ok",
            "count": len(due),
            "due_jobs": due,
            "schedule_file": str(store.path),
            "schedule_file_present": file_present,
            "store_degradation": degraded,
        }
        emit_json(payload, indent=2, default=str)
        if degraded:
            raise typer.Exit(code=EXIT_STORE)
        return

    _render_schedule_degradation(degraded)
    if not due:
        console.print("[dim]No jobs due.[/dim]")
        if degraded:
            raise typer.Exit(code=EXIT_STORE)
        return

    table = Table(title="Due Jobs")
    table.add_column("Name", style="cyan")
    table.add_column("Cadence")
    table.add_column("Host-only")
    table.add_column("Last completed")
    for row in due:
        table.add_row(
            escape(str(row["name"])),
            escape(str(row["cadence"])) if row["cadence"] else "[dim]manual[/dim]",
            "yes" if row["host_only"] else "no",
            escape(str(row["last_completed_at"]))
            if row["last_completed_at"]
            else "never",
        )
    console.print(table)
    if degraded:
        raise typer.Exit(code=EXIT_STORE)


@admin_app.command("init-schedule")
def init_schedule(
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json"
    ),
) -> None:
    """Seed the schedule registry with Trellis's own default jobs.

    Adds each default job (the nightly capture/curate/backup/roadmap
    sweeps, the tuner dry-run, and manual-only CLI commands from the UI
    gap inventory) whose name is not already present in ``schedule.json``.
    Never overwrites a job an operator already edited or added under the
    same name — safe to re-run, and a no-op once the defaults are in.
    """
    if output_format not in ("text", "json"):
        typer.echo(
            f"Unsupported --format {output_format!r}; expected one of: text, json"
        )
        raise typer.Exit(code=EXIT_VALIDATION)

    from trellis_cli.schedule_seed import default_scheduled_jobs  # noqa: PLC0415

    store = get_schedule_store()
    degradation = store.degradation
    if degradation is not None:
        degraded = degradation.to_dict()
        if output_format == "json":
            emit_json(
                {"status": "degraded", "store_degradation": degraded},
                indent=2,
                default=str,
            )
        else:
            _render_schedule_degradation(degraded)
        raise typer.Exit(code=EXIT_STORE)

    existing = {existing_job.name for existing_job in store.list()}
    defaults = default_scheduled_jobs()
    to_add = [j for j in defaults if j.name not in existing]
    skipped = [j.name for j in defaults if j.name in existing]

    error: str | None = None
    if to_add:
        try:
            store.put_many(to_add)
        except StoreWriteRefusedError as exc:
            error = exc.message

    failed = error is not None

    if output_format == "json":
        payload: dict[str, Any] = {
            "status": "error" if failed else "ok",
            "added": [j.name for j in to_add] if not failed else [],
            "skipped": skipped,
        }
        if failed:
            payload["message"] = error
        emit_json(payload, indent=2, default=str)
    elif failed:
        console.print(f"[red]{escape(str(error))}[/red]", soft_wrap=True)
    else:
        console.print(
            f"[green]Added {len(to_add)} job(s)[/green]; "
            f"{len(skipped)} already present."
        )
    if failed:
        raise typer.Exit(code=EXIT_STORE)


# ---------------------------------------------------------------------------
# smoke-test — operationalises the validation checklist in
# docs/deployment/runbook.md "Validating a deployment". Run after a
# fresh deploy or before sending real traffic; exits non-zero on any
# fail so a CI / k8s init-container hook can gate on it.
# ---------------------------------------------------------------------------


_SMOKE_AUTH_PROBE_PATH = "/api/v1/advisories"


def _resolve_smoke_url() -> str:
    host = os.environ.get("TRELLIS_API_HOST", "127.0.0.1")
    port = os.environ.get("TRELLIS_API_PORT", "8420")
    return f"http://{host}:{port}"


def _record_check(
    name: str, status: str, started_ns: int, **extra: Any
) -> dict[str, Any]:
    latency_ms = round((time.monotonic_ns() - started_ns) / 1_000_000, 2)
    return {"name": name, "status": status, "latency_ms": latency_ms, **extra}


def _check_healthz(client: httpx.Client) -> dict[str, Any]:
    started = time.monotonic_ns()
    try:
        response = client.get("/healthz")
    except httpx.HTTPError as exc:
        return _record_check("healthz", "fail", started, error=str(exc))
    if response.status_code != HTTPStatus.OK:
        return _record_check(
            "healthz",
            "fail",
            started,
            error=f"expected 200, got {response.status_code}",
        )
    return _record_check("healthz", "pass", started)


def _get_with_key_retry(
    client: httpx.Client, path: str, api_key: str | None
) -> tuple[httpx.Response, list[str], bool]:
    """GET ``path``, sending ``api_key`` as ``X-API-Key`` when one resolves.

    Key *validity* is ``_check_auth_accepts_valid``'s verdict to render, not
    this probe's: if the key is rejected (401), re-probe once without the
    header so the underlying question (is it ready? is metrics reachable?)
    is still answered rather than reporting unrelated breakage. Returns the
    final response, any notes earned along the way, and whether the key was
    rejected (so a caller can decide how to phrase a missing-detail note).
    """
    headers = {"X-API-Key": api_key} if api_key else None
    response = client.get(path, headers=headers)
    notes: list[str] = []
    key_rejected = False
    if api_key and response.status_code == HTTPStatus.UNAUTHORIZED:
        key_rejected = True
        notes.append(
            f"API key rejected by {path} (401); re-probed without it — "
            "see auth_accepts_valid for key validity"
        )
        response = client.get(path)
    return response, notes, key_rejected


def _check_readyz(client: httpx.Client, api_key: str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    try:
        response, notes, key_rejected = _get_with_key_retry(client, "/readyz", api_key)
    except httpx.HTTPError as exc:
        return _record_check("readyz", "fail", started, error=str(exc))

    body = _safe_json(response)
    backends = body.get("backends") if isinstance(body, dict) else None
    if isinstance(body, dict) and backends is None:
        # /readyz withholds the per-backend breakdown from a caller with
        # no credential (trellis_api.routes.health.readyz); say so instead
        # of silently reporting a bare pass/fail with no detail. Only blame
        # "no API key" when that's actually why — no key was sent, or the
        # one that was got rejected above; a valid key with no breakdown is
        # some other cause, so don't misattribute it.
        if not api_key or key_rejected:
            notes.append("per-backend breakdown withheld (no API key)")
        else:
            notes.append("per-backend breakdown absent")
    extra: dict[str, Any] = {"backends": backends}
    if notes:
        extra["note"] = "; ".join(notes)

    if response.status_code != HTTPStatus.OK:
        return _record_check(
            "readyz",
            "fail",
            started,
            error=f"expected 200, got {response.status_code}",
            **extra,
        )
    return _record_check("readyz", "pass", started, **extra)


def _check_auth_rejects_missing(client: httpx.Client) -> dict[str, Any]:
    started = time.monotonic_ns()
    try:
        response = client.get(_SMOKE_AUTH_PROBE_PATH)
    except httpx.HTTPError as exc:
        return _record_check("auth_rejects_missing", "fail", started, error=str(exc))
    if response.status_code != HTTPStatus.UNAUTHORIZED:
        return _record_check(
            "auth_rejects_missing",
            "fail",
            started,
            error=f"expected 401, got {response.status_code}",
        )
    return _record_check("auth_rejects_missing", "pass", started)


def _check_auth_accepts_valid(client: httpx.Client, api_key: str) -> dict[str, Any]:
    started = time.monotonic_ns()
    try:
        response = client.get(_SMOKE_AUTH_PROBE_PATH, headers={"X-API-Key": api_key})
    except httpx.HTTPError as exc:
        return _record_check("auth_accepts_valid", "fail", started, error=str(exc))
    if response.status_code != HTTPStatus.OK:
        return _record_check(
            "auth_accepts_valid",
            "fail",
            started,
            error=f"expected 200, got {response.status_code}",
        )
    return _record_check("auth_accepts_valid", "pass", started)


def _check_metrics(client: httpx.Client, api_key: str | None = None) -> dict[str, Any]:
    started = time.monotonic_ns()
    try:
        response, notes, _key_rejected = _get_with_key_retry(
            client, "/metrics", api_key
        )
    except httpx.HTTPError as exc:
        return _record_check("metrics", "fail", started, error=str(exc))

    def _extra(extra_note: str | None = None) -> dict[str, Any]:
        all_notes = [*notes, extra_note] if extra_note else notes
        return {"note": "; ".join(all_notes)} if all_notes else {}

    # 404 means the [observability] extra isn't installed — that's a
    # legitimate deploy choice, not a smoke-test failure. Treat as info.
    if response.status_code == HTTPStatus.NOT_FOUND:
        return _record_check(
            "metrics",
            "info",
            started,
            **_extra("not wired (install trellis-ai[observability] to enable)"),
        )
    if response.status_code != HTTPStatus.OK:
        return _record_check(
            "metrics",
            "fail",
            started,
            error=f"expected 200, got {response.status_code}",
            **_extra(),
        )
    # Prometheus exposition format starts every metric with a # HELP
    # comment; bail if the body doesn't look like one.
    if "# HELP" not in response.text[:4096]:
        return _record_check(
            "metrics",
            "fail",
            started,
            error="response is not Prometheus format (no '# HELP' line in first 4KB)",
            **_extra(),
        )
    return _record_check("metrics", "pass", started, **_extra())


def _safe_json(response: httpx.Response) -> Any:
    """Best-effort JSON decode of a smoke-check response body.

    Documented graceful degradation: smoke probes also accept plain
    text / HTML error responses, so a JSON parse failure is not a
    bug — we log at ``debug`` so the failure is recoverable from
    structured logs without polluting the smoke-check stdout.
    """
    try:
        return response.json()
    # GRACEFUL-DEGRADATION: smoke probes accept plain text/HTML error
    # responses; a JSON parse failure is not a bug — see docstring.
    except (ValueError, json.JSONDecodeError) as exc:
        structlog.get_logger(__name__).debug(
            "smoke_check_body_not_json",
            error=str(exc),
            content_type=response.headers.get("content-type", ""),
        )
        return None


def _summarize(checks: list[dict[str, Any]]) -> dict[str, int]:
    counts = Counter(c["status"] for c in checks)
    return {
        "pass": counts.get("pass", 0),
        "fail": counts.get("fail", 0),
        "info": counts.get("info", 0),
        "skip": counts.get("skip", 0),
    }


def _render_smoke_text(
    base_url: str, checks: list[dict[str, Any]], summary: dict[str, int]
) -> None:
    style_for = {
        "pass": "green",
        "fail": "red",
        "info": "yellow",
        "skip": "dim",
    }
    label_for = {
        "pass": "PASS",
        "fail": "FAIL",
        "info": "INFO",
        "skip": "SKIP",
    }
    console.print(f"[bold]Trellis API smoke test[/bold] → {escape(base_url)}")
    console.print()
    for check in checks:
        status = check["status"]
        style = style_for.get(status, "white")
        label = label_for.get(status, status.upper())
        line = f"  [{style}]{label}[/{style}]  {check['name']:<24}"
        if "latency_ms" in check:
            line += f"  ({check['latency_ms']}ms)"
        console.print(line)
        if check.get("error"):
            console.print(
                f"        [red]{escape(check['error'])}[/red]", soft_wrap=True
            )
        if check.get("note"):
            console.print(f"        [dim]{escape(check['note'])}[/dim]", soft_wrap=True)
        if check.get("reason"):
            console.print(f"        [dim]{check['reason']}[/dim]")
        if check["name"] == "readyz" and isinstance(check.get("backends"), dict):
            for backend, info in check["backends"].items():
                if not isinstance(info, dict):
                    continue
                b_status = info.get("status", "unknown")
                b_latency = info.get("latency_ms")
                b_style = "green" if b_status == "ok" else "red"
                detail = f"{b_status}"
                if b_latency is not None:
                    detail += f" ({b_latency}ms)"
                b_name = escape(backend)
                console.print(
                    f"        [{b_style}]{b_name}[/{b_style}]: {escape(detail)}"
                )
                if info.get("error"):
                    console.print(
                        f"          [red]{escape(str(info['error']))}[/red]",
                        soft_wrap=True,
                    )
    console.print()
    total = sum(summary.values())
    console.print(
        f"{total} checks · "
        f"[green]{summary['pass']} pass[/green] · "
        f"[yellow]{summary['info']} info[/yellow] · "
        f"[dim]{summary['skip']} skip[/dim] · "
        f"[red]{summary['fail']} fail[/red]"
    )


@admin_app.command("smoke-test")
def smoke_test(
    url: str = typer.Option(
        None,
        "--url",
        help=(
            "Base URL of the API. Defaults to "
            "http://$TRELLIS_API_HOST:$TRELLIS_API_PORT or "
            "http://127.0.0.1:8420 if those env vars are unset."
        ),
    ),
    api_key: str = typer.Option(
        None,
        "--api-key",
        help=(
            "X-API-Key value. Defaults to $TRELLIS_API_KEY. When neither "
            "is set, the auth checks skip rather than fail — useful for "
            "smoke-testing a dev instance running without auth."
        ),
    ),
    timeout: float = typer.Option(
        10.0, "--timeout", help="Per-request timeout in seconds."
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text or json."
    ),
) -> None:
    """Validate a running Trellis deployment end-to-end.

    Hits ``/healthz``, ``/readyz``, an authenticated ``/api/v1`` route
    with and without the API key, and ``/metrics``. Exits 0 when every
    required check passes; 1 when any check fails. Operationalises the
    "Validating a deployment" checklist in
    ``docs/deployment/runbook.md``.
    """
    base_url = url or _resolve_smoke_url()
    key = api_key if api_key is not None else os.environ.get("TRELLIS_API_KEY")

    checks: list[dict[str, Any]] = []
    with httpx.Client(base_url=base_url, timeout=timeout) as client:
        checks.append(_check_healthz(client))
        checks.append(_check_readyz(client, key))
        if key:
            checks.append(_check_auth_rejects_missing(client))
            checks.append(_check_auth_accepts_valid(client, key))
        else:
            checks.append(
                {
                    "name": "auth_rejects_missing",
                    "status": "skip",
                    "reason": "no API key configured (TRELLIS_API_KEY unset)",
                }
            )
            checks.append(
                {
                    "name": "auth_accepts_valid",
                    "status": "skip",
                    "reason": "no API key configured (TRELLIS_API_KEY unset)",
                }
            )
        checks.append(_check_metrics(client, key))

    summary = _summarize(checks)
    ok = summary["fail"] == 0

    if output_format == "json":
        print(
            json.dumps(
                {
                    "url": base_url,
                    "checks": checks,
                    "summary": summary,
                    "ok": ok,
                },
                indent=2,
            )
        )
    else:
        _render_smoke_text(base_url, checks, summary)

    if not ok:
        raise typer.Exit(code=EXIT_INTERNAL)


# ---------------------------------------------------------------------------
# draft-promotion-adr — self-improvement item 5, ADR scaffold for a
# WELL_KNOWN_CANDIDATE. Reads the most recent surfaced candidate from
# the EventLog, renders the markdown template, and writes the ADR.
# ---------------------------------------------------------------------------


_PROMOTION_ADR_TEMPLATE_NAME = "promotion_adr.md"


def _load_promotion_adr_template() -> str:
    """Read the promotion-ADR template from package data.

    Templates use :meth:`str.format` (no Jinja). Reading from package
    data keeps the file alongside the source so it ships with the
    wheel — no separate distribution concern.
    """
    from importlib.resources import files  # noqa: PLC0415

    return (files("trellis.templates") / _PROMOTION_ADR_TEMPLATE_NAME).read_text(
        encoding="utf-8"
    )


def _lookup_candidate_payload(event_log: Any, candidate_id: str) -> dict[str, Any]:
    """Return the most recent ``WELL_KNOWN_CANDIDATE`` payload for ``candidate_id``.

    Raises :class:`typer.Exit` with a clear error message when the id
    doesn't match any emitted event — the operator must run ``trellis
    analyze schema-evolution`` first.
    """
    from trellis.stores.base.event_log import EventType  # noqa: PLC0415

    events = event_log.get_events(
        event_type=EventType.WELL_KNOWN_CANDIDATE,
        limit=1000,
        order="desc",
    )
    for event in events:
        if event.payload.get("candidate_id") == candidate_id:
            payload = dict(event.payload)
            payload["_event_recorded_at"] = event.recorded_at.isoformat()
            return payload
    msg = (
        f"No WELL_KNOWN_CANDIDATE event found with candidate_id="
        f"{candidate_id!r}. Run 'trellis analyze schema-evolution' first."
    )
    _report_refusal(msg)
    # Not-found is a workflow state (operator must run schema-evolution
    # first), not a malformed input — surface as EXIT_INTERNAL rather
    # than EXIT_VALIDATION.
    raise typer.Exit(code=EXIT_INTERNAL)


def _render_promotion_adr(
    *,
    candidate: dict[str, Any],
    canonical_name_override: str | None,
    drafted_date: str,
    thresholds: dict[str, Any],
) -> str:
    """Substitute the candidate payload into the markdown template.

    The template uses ``str.format``-style placeholders; everything
    that varies per-candidate is computed here so the template itself
    stays a near-pure scaffold.

    ``thresholds`` is the ``RECOMMENDED_SEED_VALUES`` mapping (or any
    equivalent snapshot) — the keys consumed are the standard
    schema-evolution parameter names from ``learning.schema_evolution``.
    """
    from trellis.learning.schema_evolution import (  # noqa: PLC0415
        _detect_naming_collision,
    )

    canonical_name = canonical_name_override or candidate.get(
        "suggested_canonical_name", ""
    )

    # Re-run collision detection against the (possibly overridden)
    # canonical name so the rendered ADR carries the correct warning.
    kind: str = candidate.get("candidate_kind", "entity_type")
    if _detect_naming_collision(canonical_name, kind):  # type: ignore[arg-type]
        msg = (
            f"Suggested canonical name {canonical_name!r} collides with an "
            f"existing canonical or alias in trellis.schemas.well_known. "
            "Rename via --canonical-name <new_name> or alias explicitly "
            "rather than overwriting."
        )
        raise typer.BadParameter(msg)

    kind_label = "entity type" if kind == "entity_type" else "edge kind"
    kind_upper = "ENTITY_TYPE" if kind == "entity_type" else "EDGE_KIND"
    well_known_constant_name = _well_known_constant_name(canonical_name)

    first_seen = str(candidate.get("first_seen", ""))
    last_seen = str(candidate.get("last_seen", ""))

    extractors = candidate.get("distinct_extractors") or []
    domains = candidate.get("distinct_domains") or []

    alignment_uri = candidate.get("suggested_alignment_uri")
    if alignment_uri:
        alignment_uri_label = (
            f"`{alignment_uri}` _(advisory; verify the URI resolves to a real "
            "published schema before accepting)_"
        )
        alignment_diff_block = (
            "Add to `_ENTITY_SCHEMA_ALIGNMENT` (or `_EDGE_SCHEMA_ALIGNMENT`):\n"
            "\n```python\n"
            f'{well_known_constant_name}: "{alignment_uri}",\n'
            "```"
        )
    else:
        alignment_uri_label = (
            "_(none suggested — pick one only if it corresponds to a real "
            "schema.org / PROV-O term)_"
        )
        alignment_diff_block = (
            "_No alignment URI suggested. Omit the `_*_SCHEMA_ALIGNMENT` entry "
            "unless the ADR author identifies a real published schema URI._"
        )

    return _load_promotion_adr_template().format(
        candidate_id=candidate.get("candidate_id", ""),
        candidate_kind=kind,
        candidate_kind_label=kind_label,
        candidate_kind_upper=kind_upper,
        open_string_value=candidate.get("open_string_value", ""),
        count=candidate.get("count", 0),
        count_threshold=int(thresholds["well_known_count_threshold"]),
        distinct_extractors_count=len(extractors),
        distinct_extractors_threshold=int(thresholds["well_known_distinct_extractors"]),
        distinct_extractors_block=(
            "\n".join(f"- `{e}`" for e in extractors) or "- _none recorded_"
        ),
        distinct_domains_count=len(domains),
        distinct_domains_threshold=int(thresholds["well_known_distinct_domains"]),
        distinct_domains_block=(
            "\n".join(f"- `{d}`" for d in domains) or "- _none recorded_"
        ),
        avg_signal_quality=candidate.get("avg_signal_quality", ""),
        min_signal_quality_threshold=str(thresholds["well_known_min_signal_quality"]),
        evidence_window_days_observed=_evidence_span_days(first_seen, last_seen),
        window_days_threshold=int(thresholds["well_known_window_days"]),
        first_seen=first_seen,
        last_seen=last_seen,
        recurrence_count=candidate.get("recurrence_count", 0),
        suggested_canonical_name=canonical_name,
        well_known_constant_name=well_known_constant_name,
        alignment_uri_label=alignment_uri_label,
        alignment_diff_block=alignment_diff_block,
        # ``naming_collision_block`` is always empty because we reject
        # above on collision; kept in the template for stability.
        naming_collision_block="",
        drafted_date=drafted_date,
    )


def _well_known_constant_name(canonical_name: str) -> str:
    """Generate the ``UPPER_SNAKE_CASE`` constant name for ``well_known.py``.

    Mirrors the convention used by existing canonicals (``PERSON``,
    ``WAS_GENERATED_BY``, ``ATTACHED_TO``). camelCase and PascalCase
    both split on capital-letter boundaries.
    """
    import re  # noqa: PLC0415

    tokens = re.findall(r"[A-Z][a-z0-9]*|[a-z0-9]+", canonical_name)
    if not tokens:
        return canonical_name.upper().replace("-", "_").replace(" ", "_")
    return "_".join(t.upper() for t in tokens)


def _evidence_span_days(first_seen: str, last_seen: str) -> int:
    """Compute the day-count between two ISO-format timestamps.

    Returns ``0`` on any parsing failure — the rendered ADR shows
    ``0 day(s)`` and the ADR author can correct manually. Failing
    silently is the right shape here because the timestamps are
    informational, not load-bearing. We log at ``debug`` so the
    parse failure is recoverable from structured logs without
    failing the ADR draft pass.
    """
    from datetime import datetime  # noqa: PLC0415

    try:
        f = datetime.fromisoformat(first_seen)
        l_ = datetime.fromisoformat(last_seen)
    # GRACEFUL-DEGRADATION: ADR draft helper — timestamps are
    # informational; ``0 day(s)`` is acceptable for the operator to
    # correct manually (see docstring contract).
    except (TypeError, ValueError) as exc:
        structlog.get_logger(__name__).debug(
            "evidence_span_parse_failed",
            first_seen=first_seen,
            last_seen=last_seen,
            error=str(exc),
        )
        return 0
    delta = l_ - f
    return max(delta.days, 0)


@admin_app.command("draft-promotion-adr")
def draft_promotion_adr(
    candidate_id: str = typer.Argument(
        ..., help="The candidate_id from a WELL_KNOWN_CANDIDATE event."
    ),
    output: Path = typer.Option(  # noqa: B008 — Typer option default
        None,
        "--output",
        "-o",
        help=(
            "Output markdown path. Defaults to "
            "docs/design/adr-promote-<open-string>.md."
        ),
    ),
    canonical_name: str = typer.Option(
        None,
        "--canonical-name",
        help=(
            "Override the analyzer's suggested canonical name. "
            "Useful when the heuristic guess is wrong."
        ),
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help=(
            "Overwrite an existing ADR file. Emits a WARN log line "
            "noting the prior content was discarded."
        ),
    ),
    output_format: str = typer.Option(
        "text",
        "--format",
        help="Output format: text or json.",
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Draft a promotion ADR for an open-string type that crossed thresholds.

    Reads the most recent ``WELL_KNOWN_CANDIDATE`` event with the
    given ``candidate_id``, renders the markdown template
    (``src/trellis/templates/promotion_adr.md``), and writes the ADR
    to ``--output``. The promotion ADR is the human-gated step in the
    well-known promotion loop — the file produced here is a *draft*,
    not a decision; the ADR author fills in the "Decision" section
    before requesting review.

    Refuses to overwrite an existing file unless ``--force`` is set.
    Raises if the (possibly overridden) canonical name collides with
    an existing canonical or alias in
    :mod:`trellis.schemas.well_known` — the ADR amendment cannot
    silently rename through collisions.

    See ``docs/design/adr-well-known-promotion-loop.md``.
    """
    from datetime import UTC, datetime  # noqa: PLC0415

    from trellis.learning.schema_evolution import (  # noqa: PLC0415
        RECOMMENDED_SEED_VALUES,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="admin",
        analyzer_name="cli.admin.draft-promotion-adr",
        disabled=no_meta_trace,
    ) as _meta_record:
        candidate = _lookup_candidate_payload(event_log, candidate_id)
        if _meta_record.enabled:
            _meta_record.produced_finding(
                f"promotion-adr-{candidate_id}",
                finding_type="PromotionADRDraft",
            )

    # Default output path: docs/design/adr-promote-<safe-name>.md where
    # safe-name is the open-string value lowercased + underscored. ADR
    # filenames in the repo follow lowercase-hyphenated convention; we
    # use underscores in the file slug to avoid masking the open string
    # with hyphenation noise (``"my-edge-kind"`` -> ``"my_edge_kind"``).
    open_string = str(candidate.get("open_string_value", "unknown"))
    slug = "".join(c if c.isalnum() else "_" for c in open_string).strip("_").lower()
    output_path = (
        output if output is not None else Path("docs/design") / f"adr-promote-{slug}.md"
    )

    # ``path_is_present``, not ``Path.exists()``, which calls a symlink loop, a
    # dangling link or a path through a regular file absent and lets the write
    # below walk into it. The write reports each with the OS's reason.
    already_present = path_is_present(output_path)
    if already_present and not force:
        msg = (
            f"Refusing to overwrite existing ADR at {output_path}. "
            "Pass --force to overwrite (the prior content will be replaced)."
        )
        _report_refusal(msg, output_format=output_format)
        # Overwrite-without-force is a destructive-action guard rather
        # than a malformed-input error — surface as EXIT_INTERNAL.
        raise typer.Exit(code=EXIT_INTERNAL)

    if already_present and force:
        # Loud-on-misuse: an operator overwriting a previously-drafted
        # ADR is doing something destructive; surface it as a WARN.
        logger.warning(
            "draft_promotion_adr.overwriting_existing_file",
            path=str(output_path),
            candidate_id=candidate_id,
        )
        # Text only: under ``--format json`` a prose line on stdout ahead of the
        # payload leaves stdout unparseable. The warning above still records it.
        if output_format != "json":
            console.print(
                "[yellow]Overwriting existing file at "
                f"{escape(str(output_path))}.[/yellow]"
            )

    drafted_date = datetime.now(tz=UTC).date().isoformat()
    rendered = _render_promotion_adr(
        candidate=candidate,
        canonical_name_override=canonical_name,
        drafted_date=drafted_date,
        thresholds=dict(RECOMMENDED_SEED_VALUES),
    )

    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered, encoding="utf-8")
    except OSError as exc:
        # A link loop, a missing link target, a parent that is a file or a
        # read-only directory: the operator's ``--output`` cannot hold the ADR.
        _report_refusal(
            f"Could not write the ADR at {output_path}: {describe_os_error(exc)}. "
            "Pass a different --output.",
            output_format=output_format,
        )
        raise typer.Exit(code=EXIT_VALIDATION) from None

    if output_format == "json":
        print(
            json.dumps(
                {
                    "status": "ok",
                    "candidate_id": candidate_id,
                    "output_path": str(output_path),
                    "bytes_written": len(rendered.encode("utf-8")),
                }
            )
        )
    else:
        console.print(
            f"[green]Drafted promotion ADR for candidate {escape(candidate_id)} ->"
            f" {escape(str(output_path))}[/green]"
        )
        console.print(
            "[dim]Fill in the 'Decision' section before requesting review.[/dim]"
        )


# ---------------------------------------------------------------------------
# migrate-provenance — Phase 2 of plan-provenance-columns.md (Item 2)
# ---------------------------------------------------------------------------
# Registered via a hook on the standalone module so the migrate logic
# (~350 LOC) doesn't bloat this file.  Import-then-register keeps the
# Typer command-tree definition in this module, the implementation
# elsewhere.

from trellis_cli.admin_migrate_provenance import (  # noqa: E402
    register as _register_migrate_provenance,
)

_register_migrate_provenance(admin_app)


# ---------------------------------------------------------------------------
# generate-proposals / list-proposals / show-proposal — Item 7 Phase 1
# ---------------------------------------------------------------------------
# Registration hook mirrors migrate-provenance above so the proposal-CLI
# logic stays in its own module and admin.py only carries the wiring.

from trellis_cli.admin_proposals import (  # noqa: E402
    register as _register_proposals,
)

_register_proposals(admin_app)


# ---------------------------------------------------------------------------
# api-keys create / list / revoke — roadmap item E.5 (issue #191)
# ---------------------------------------------------------------------------
# Registration hook mirrors the modules above so the scoped-credential
# CLI stays in its own module and admin.py only carries the wiring.

from trellis_cli.admin_api_keys import (  # noqa: E402
    register as _register_api_keys,
)

_register_api_keys(admin_app)

from trellis_cli.admin_access_log import (  # noqa: E402
    register as _register_access_log,
)

_register_access_log(admin_app)


# ---------------------------------------------------------------------------
# schedule set / run — CLI parity for PATCH/POST /admin/jobs
# ---------------------------------------------------------------------------
# Registration hook mirrors the modules above so the schedule-editing CLI
# stays in its own module and admin.py only carries the wiring.

from trellis_cli.admin_schedule import (  # noqa: E402
    register as _register_schedule,
)

_register_schedule(admin_app)


# ---------------------------------------------------------------------------
# reindex-vectors — embed-on-ingest backfill
# ---------------------------------------------------------------------------
# Registration hook mirrors the modules above so the backfill logic stays
# in its own module and admin.py only carries the wiring.

from trellis_cli.admin_reindex_vectors import (  # noqa: E402
    register as _register_reindex_vectors,
)

_register_reindex_vectors(admin_app)


# ---------------------------------------------------------------------------
# resync-vector-metadata — post-embed metadata divergence repair (#338)
# ---------------------------------------------------------------------------

from trellis_cli.admin_resync_vector_metadata import (  # noqa: E402
    register as _register_resync_vector_metadata,
)

_register_resync_vector_metadata(admin_app)


# ---------------------------------------------------------------------------
# backfill-name-aliases — write-time alias index bootstrap (#369)
# ---------------------------------------------------------------------------

from trellis_cli.admin_backfill_name_aliases import (  # noqa: E402
    register as _register_backfill_name_aliases,
)

_register_backfill_name_aliases(admin_app)


# ---------------------------------------------------------------------------
# reextract-memories — repair memories whose entity extraction was lost
# ---------------------------------------------------------------------------

from trellis_cli.admin_reextract_memories import (  # noqa: E402
    register as _register_reextract_memories,
)

_register_reextract_memories(admin_app)


# ---------------------------------------------------------------------------
# backfill-outcomes — replay feedback history into the ops-tier store (B3)
# ---------------------------------------------------------------------------

from trellis_cli.admin_backfill_outcomes import (  # noqa: E402
    register as _register_backfill_outcomes,
)

_register_backfill_outcomes(admin_app)


# ---------------------------------------------------------------------------
# settings set/unset — governed settings-store write (PR 3, p1 plan)
# ---------------------------------------------------------------------------

from trellis_cli.admin_settings import register as _register_settings  # noqa: E402

_register_settings(admin_app)


# ---------------------------------------------------------------------------
# backup — online copy of the SQLite stores
# ---------------------------------------------------------------------------

from trellis_cli.admin_backup import register as _register_backup  # noqa: E402

_register_backup(admin_app)

# migrate — report, and explicitly apply, schema versions
from trellis_cli.admin_migrate import register as _register_migrate  # noqa: E402

_register_migrate(admin_app)

# install-hooks / install-agent-rule — harness hooks and the agent rule
from trellis_cli.admin_hooks import register as _register_hooks  # noqa: E402

_register_hooks(admin_app)
