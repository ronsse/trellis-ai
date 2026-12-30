"""Analyze commands -- context effectiveness and insights."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import structlog
import typer
import yaml
from rich.markup import escape
from rich.table import Table

from trellis.analyze.domains import analyze_domains
from trellis.analyze.graph_shape import (
    DegreeDistribution,
    DocumentLinkage,
    GraphShapeReport,
    IsolationReport,
    NameCollisions,
    ReferentCoverage,
    analyze_graph_shape,
)
from trellis.analyze.memory_yield import (
    DEFAULT_CAPTURE_MAX_DOCS,
    DEFAULT_CAPTURE_THRESHOLD,
)
from trellis.core.vector_metadata import resolve_vector_store
from trellis.errors import HoldoutReadoutSealedError, StoreWriteRefusedError
from trellis.extract.telemetry import analyze_extractor_fallbacks
from trellis.learning import (
    LEARNING_ARTIFACTS_DIR_ENV,
    LEARNING_NOISE_RETRY_KEY,
    LEARNING_NOISE_SUCCESS_KEY,
    LEARNING_PROMOTE_RETRY_KEY,
    LEARNING_PROMOTE_SUCCESS_KEY,
    LEARNING_SCORING_COMPONENT,
    REQUIRED_LEARNING_PARAMETER_KEYS,
    SCHEMA_EVOLUTION_PARAM_COMPONENT_ID,
    analyze_learning_observations,
    analyze_well_known_candidates,
    build_learning_observations_from_event_log,
    resolve_learning_artifacts_dir,
    write_learning_review_artifacts,
)
from trellis.learning import (
    RECOMMENDED_SEED_VALUES as SCHEMA_EVOLUTION_SEED_DEFAULTS,
)
from trellis.learning.scoring import summarize_learning_candidates
from trellis.ops import ParameterRegistry
from trellis.ops.capture_coverage import CaptureCoverageReport
from trellis.ops.embed_egress_health import EmbedEgressReport
from trellis.ops.precedent_sync_health import PrecedentSyncReport
from trellis.ops.retrieval_adoption import RetrievalAdoptionReport
from trellis.ops.serving_builds import ServingBuildsReport
from trellis.retrieve.advisory_generator import (
    DEFAULT_MAX_KEYWORD_DOC_FREQ,
    SUGGESTED_MAX_KEYWORD_DOC_FREQ,
    AdvisoryGenerator,
    AdvisoryReport,
    resolve_advisory_thresholds,
)
from trellis.retrieve.effectiveness import (
    analyze_effectiveness,
    run_advisory_fitness_loop,
    run_effectiveness_feedback,
)
from trellis.retrieve.evaluate import (
    BUILTIN_PROFILES,
    EvaluationProfile,
    EvaluationScenario,
    QualityReport,
    analyze_dimension_predictiveness,
    evaluate_pack,
)
from trellis.retrieve.pack_sections import (
    PACK_SECTIONS_SCAN_LIMIT,
    analyze_pack_sections,
)
from trellis.retrieve.telemetry import analyze_pack_telemetry
from trellis.retrieve.token_usage import analyze_token_usage
from trellis.retrieve.trellis_cost import summarize_trellis_cost
from trellis.schemas.parameters import ParameterScope, ParameterSet
from trellis.stores.advisory_source import resolve_advisory_path
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.event_log import DEFAULT_SCAN_LIMIT
from trellis.stores.base.parameter import ParameterStore
from trellis.stores.settings_store import load_settings_values
from trellis_cli._meta_wiring import wrap_cli_meta_analysis
from trellis_cli.config import get_config_dir
from trellis_cli.exit_codes import (
    EXIT_INTERNAL,
    EXIT_STORE,
    EXIT_VALIDATION,
    exit_code_for,
)
from trellis_cli.output import (
    active_output_format,
    build_console,
    emit_json,
    emit_machine_text,
)
from trellis_cli.stores import (
    _get_registry,
    get_document_store,
    get_event_log,
    get_graph_store,
    get_parameter_store,
    get_trace_store,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from rich.console import Console

    from trellis.analyze.holdout import (
        HoldoutExclusion,
        HoldoutGuardrailArm,
        HoldoutHorizon,
        HoldoutOperationalReport,
        HoldoutParentSubset,
        HoldoutRefusal,
        HoldoutReport,
        HoldoutSecondaryInference,
        HoldoutSettledWindow,
    )
    from trellis.analyze.memory_yield import CaptureBreakdown, TraceYield
    from trellis.analyze.trend import TrendReport
    from trellis.ops.write_health import RecoveryReport, ToolWriteStats

logger = structlog.get_logger(__name__)

analyze_app = typer.Typer(no_args_is_help=True)
console = build_console()

# Display thresholds for rate coloring
_RATE_GREEN = 0.7
_RATE_YELLOW = 0.4

# Graph-shape display: how many isolated-type rows to print, and the share
# at which an isolated type reads as a vocabulary that is not being linked
# at all rather than one with a few loose ends.
_GRAPH_ISOLATION_ROWS = 12
_GRAPH_ISOLATED_RED = 0.5

# Extractor-fallback display thresholds (inverted — high rate = bad)
_FALLBACK_RATE_RED = 0.5
_FALLBACK_RATE_YELLOW = 0.2

# Seed defaults for the learning ParameterRegistry. These live in the CLI
# module (NOT in trellis.learning.scoring) per the POC directive in
# plan-self-improvement-program.md §2 ("loud on misuse" — the library raises
# when called without a registry; defaults are deliberately operator-facing).
# Operators dismiss the WARN by running 'trellis admin init-learning-params'
# which seeds these values to ``learning_params.yaml`` in the config dir
# (``$TRELLIS_CONFIG_DIR``, else ``~/.trellis``).
LEARNING_PARAMETER_SEED_DEFAULTS: dict[str, float] = {
    LEARNING_PROMOTE_SUCCESS_KEY: 0.75,
    LEARNING_PROMOTE_RETRY_KEY: 0.25,
    LEARNING_NOISE_SUCCESS_KEY: 0.4,
    LEARNING_NOISE_RETRY_KEY: 0.5,
}

LEARNING_PARAMS_CONFIG_FILENAME = "learning_params.yaml"


class _InMemoryParameterStore(ParameterStore):
    """Minimal in-memory ParameterStore for CLI invocations without a config.

    Holds a single snapshot keyed by exact scope. The scoring layer only
    needs ``resolve()`` for its ``ParameterScope(component_id=...)`` query;
    other methods are minimally implemented to satisfy the ABC. Intentionally
    not exposed outside this module — operators who want persistence run
    ``trellis admin init-learning-params``.
    """

    def __init__(self) -> None:
        self._snapshots: dict[
            tuple[str, str | None, str | None, str | None], ParameterSet
        ] = {}

    def put(self, params: ParameterSet) -> ParameterSet:
        self._snapshots[params.scope.key()] = params
        return params

    def get(self, params_version: str) -> ParameterSet | None:
        for snapshot in self._snapshots.values():
            if snapshot.params_version == params_version:
                return snapshot
        return None

    def get_active(self, scope: ParameterScope) -> ParameterSet | None:
        return self._snapshots.get(scope.key())

    def resolve(self, scope: ParameterScope) -> ParameterSet | None:
        # Narrowest first, then walk back to the component-level scope.
        candidates = [
            scope,
            ParameterScope(component_id=scope.component_id),
        ]
        seen: set[tuple[str, str | None, str | None, str | None]] = set()
        for cand in candidates:
            key = cand.key()
            if key in seen:
                continue
            seen.add(key)
            active = self.get_active(cand)
            if active is not None:
                return active
        return None

    def list_versions(
        self,
        scope: ParameterScope | None = None,
        *,
        limit: int = 100,
    ) -> list[ParameterSet]:
        if scope is None:
            return list(self._snapshots.values())[:limit]
        snapshot = self.get_active(scope)
        return [snapshot] if snapshot is not None else []

    def close(self) -> None:
        self._snapshots.clear()


def _load_learning_params_config() -> dict[str, float] | None:
    """Load learning-parameter overrides from the config dir, if present.

    Returns ``None`` when the file does not exist. Raises
    :class:`typer.BadParameter` if the file exists but is malformed —
    operators get a loud error rather than a silent fallback to defaults.
    """
    config_path = get_config_dir() / LEARNING_PARAMS_CONFIG_FILENAME
    if not config_path.exists():
        return None
    try:
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    except yaml.YAMLError as exc:
        msg = f"Invalid YAML in {config_path}: {exc}"
        raise typer.BadParameter(msg) from exc
    if not isinstance(raw, dict):
        msg = f"{config_path}: expected a mapping, got {type(raw).__name__}"
        raise typer.BadParameter(msg)
    values: dict[str, float] = {}
    for key in REQUIRED_LEARNING_PARAMETER_KEYS:
        if key not in raw:
            msg = (
                f"{config_path}: missing required key {key!r}. "
                f"Required keys: {list(REQUIRED_LEARNING_PARAMETER_KEYS)}."
            )
            raise typer.BadParameter(msg)
        try:
            values[key] = float(raw[key])
        except (TypeError, ValueError) as exc:
            msg = f"{config_path}: key {key!r} is not a number: {raw[key]!r}"
            raise typer.BadParameter(msg) from exc
    return values


def _build_learning_registry() -> ParameterRegistry:
    """Construct a ParameterRegistry for the learning.scoring component.

    Loads ``learning_params.yaml`` from the config dir if present; otherwise
    seeds an in-memory store with :data:`LEARNING_PARAMETER_SEED_DEFAULTS`
    and emits a single WARN log line pointing the operator at
    ``trellis admin init-learning-params``.
    """
    overrides = _load_learning_params_config()
    values: dict[str, float | int | str | bool]
    if overrides is None:
        logger.warning(
            "learning.parameter_registry.seeded_defaults",
            component=LEARNING_SCORING_COMPONENT,
            defaults=dict(LEARNING_PARAMETER_SEED_DEFAULTS),
            remediation=(
                "run 'trellis admin init-learning-params' to seed "
                f"{get_config_dir() / LEARNING_PARAMS_CONFIG_FILENAME}"
            ),
        )
        values = dict(LEARNING_PARAMETER_SEED_DEFAULTS)
    else:
        values = dict(overrides)
    store = _InMemoryParameterStore()
    store.put(
        ParameterSet(
            scope=ParameterScope(component_id=LEARNING_SCORING_COMPONENT),
            values=values,
            source="cli:analyze",
            notes="seeded by trellis_cli.analyze._build_learning_registry",
        )
    )
    return ParameterRegistry(store=store)


def _build_learning_registry_or_exit() -> ParameterRegistry:
    """Wrap :func:`_build_learning_registry` to translate ``BadParameter``.

    The CLI command surface wants a clean :class:`typer.Exit` on
    misconfiguration rather than the noisy ``BadParameter`` traceback
    Typer surfaces for option-validation failures.
    """
    try:
        return _build_learning_registry()
    except typer.BadParameter as exc:
        # The format comes from the running command: this helper exits on one
        # path, so neither its signature nor the stubs that replace it can
        # grow a parameter.
        if active_output_format() == "json":
            emit_json({"status": "error", "message": str(exc)})
        else:
            console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=EXIT_INTERNAL) from exc


def _resolve_learning_output_dir(output_dir: Path | None) -> Path:
    """Return ``--output-dir`` when given, else the directory the API reads.

    The default is :func:`resolve_learning_artifacts_dir` over the
    registry's ``stores_dir``, the same resolver ``GET
    /api/v1/learning/candidates`` reads through, so a writer run with no
    flag and an API sharing its data directory meet in one place.
    """
    if output_dir is not None:
        return output_dir.expanduser()
    resolved = resolve_learning_artifacts_dir(_get_registry().stores_dir)
    if resolved is None:
        msg = (
            "no learning-artifacts directory: the store registry has no "
            f"stores_dir and {LEARNING_ARTIFACTS_DIR_ENV} is unset; pass "
            "--output-dir"
        )
        raise typer.BadParameter(msg, param_hint="'--output-dir'")
    return resolved


def _print_demotion_outcome(report: Any) -> None:
    """Print what was demoted, beside what was proposed and withheld.

    ``noise_candidates`` is the proposal; the evidence gate decides what
    is written (#336). Printing the proposal count as "applied" is the
    kind of measurement-wired-to-the-wrong-number this repo keeps
    producing, so both numbers are always shown.
    """
    screen = getattr(report, "demotion_screen", None)
    proposed = len(report.noise_candidates)
    if screen is None:
        if proposed:
            console.print(
                f"  [yellow]Noise tags applied to {proposed} item(s)[/yellow]"
            )
        else:
            console.print("  [green]No noise candidates found.[/green]")
        return

    console.print(
        f"  Attributed packs: {screen.attributed_packs}"
        f" (minimum {screen.min_attributed_packs})"
    )
    refused_not_document = getattr(report, "noise_refused_not_document", None) or []
    refused_set = set(refused_not_document)
    written = getattr(report, "noise_tags_written", None)
    if screen.admitted:
        applied = written if written is not None else len(screen.admitted)
        written_ids = [
            item_id for item_id in screen.admitted if item_id not in refused_set
        ]
        console.print(
            f"  [yellow]Noise tags applied to {applied}"
            f" of {proposed} proposed item(s)[/yellow]:"
        )
        for item_id in written_ids:
            console.print(f"    - {escape(item_id)}")
        if refused_not_document:
            console.print(
                f"  [yellow]{len(refused_not_document)} admitted item(s) refused:"
                " not found in the document store[/yellow]:"
            )
            for item_id in refused_not_document:
                console.print(f"    - {escape(item_id)}")
    elif proposed:
        console.print(
            f"  [green]Withheld all {proposed} proposed demotion(s)[/green]"
            " — insufficient citation evidence."
        )
    else:
        console.print("  [green]No noise candidates found.[/green]")

    if screen.refused_by_reason:
        console.print("  Withheld by reason:")
        for reason, count in sorted(screen.refused_by_reason.items()):
            console.print(f"    {reason}: {count}")
    _print_noise_lift_cutoff(report)


def _print_noise_lift_cutoff(report: Any) -> None:
    """The noise-lift cut-off's counts (#1456), and a truncated lift read."""
    screen = getattr(report, "demotion_screen", None)
    predate = screen.scope_comparison.unhelpful_predate_noise_lift if screen else 0
    lifts = getattr(report, "noise_lifts_read", 0)
    if lifts or predate:
        console.print(
            f"  Noise lifts read: {lifts};"
            f" unhelpful citations predating a lift (not counted): {predate}"
        )
    if getattr(report, "noise_lift_scan_truncated", False):
        covered = escape(str(report.noise_lift_scan_covered_since))
        console.print(
            "  [yellow]Noise-lift read TRUNCATED[/yellow]: a lift before"
            f" {covered} may be missing, and its item's earlier citations counted"
        )


def _print_citation_scope_comparison(screen: Any) -> None:
    """Both citation scopes side by side: ids and counts, never content."""
    cmp = screen.scope_comparison
    console.print(
        f"  Citation scope: {escape(screen.citation_scope)}"
        f" — demoted under all: {len(cmp.demoted_under_all)},"
        f" under own_project: {len(cmp.demoted_under_own_project)}"
    )
    console.print(
        f"  Unhelpful citations: {cmp.unhelpful_citations}"
        f" (same project {cmp.unhelpful_same_project},"
        f" foreign project {cmp.unhelpful_foreign_project},"
        f" unknown side {cmp.unhelpful_unknown_side})"
    )
    for label, demoted in (
        ("Demoted only under all", cmp.demoted_only_under_all),
        ("Demoted only under own_project", cmp.demoted_only_under_own_project),
    ):
        count = len(demoted)
        console.print(f"  {label}: {count}")
        for item_id in demoted:
            console.print(f"    - {escape(item_id)}")


@analyze_app.command("context-effectiveness")
def context_effectiveness(
    days: int = typer.Option(30, help="Days of history to analyze"),
    min_appearances: int = typer.Option(2, help="Minimum item appearances to include"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Analyze which context items correlate with task success.

    Read-only: the dry run of ``trellis analyze apply-noise-tags``. Its text
    output prints both citation scopes side by side (see
    ``noise_demotion_citation_scope``).
    """
    event_log = get_event_log()
    document_store = get_document_store()
    settings_values = load_settings_values(_get_registry().stores_dir)
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.context-effectiveness",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_effectiveness(
            event_log,
            days=days,
            min_appearances=min_appearances,
            demotion_settings=settings_values,
            document_store=document_store,
        )
        if _meta_record.enabled and report.total_packs > 0:
            _meta_record.produced_finding(
                f"effectiveness-report-d{days}-m{min_appearances}",
                finding_type="EffectivenessReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
    else:
        console.print(f"[bold]Context Effectiveness Report[/bold] (last {days} days)")
        console.print(f"  Packs assembled: {report.total_packs}")
        console.print(f"  Feedback received: {report.total_feedback}")
        console.print(f"  Overall success rate: {report.success_rate:.1%}")
        if report.demotion_screen is not None:
            screen = report.demotion_screen
            console.print(
                f"  Noise proposed: {len(report.noise_candidates)}"
                f" — would demote {len(screen.admitted)}"
                f" (attributed packs: {screen.attributed_packs})"
            )
            _print_citation_scope_comparison(screen)
            _print_noise_lift_cutoff(report)
            if report.citation_scope_reads_degraded:
                console.print(
                    "  [yellow]Item project reads failed:"
                    f" {report.citation_scope_reads_degraded}[/yellow]"
                    " (each read as an unknown side, counted under both scopes)"
                )

        if report.item_scores:
            console.print()
            table = Table(title="Item Effectiveness")
            table.add_column("Item ID", style="cyan", max_width=20)
            table.add_column("Appearances", justify="right")
            table.add_column("Successes", justify="right")
            table.add_column("Failures", justify="right")
            table.add_column("Rate", justify="right")

            for item in report.item_scores[:20]:
                rate_style = (
                    "green"
                    if item["success_rate"] >= _RATE_GREEN
                    else "yellow"
                    if item["success_rate"] >= _RATE_YELLOW
                    else "red"
                )
                table.add_row(
                    escape(item["item_id"][:20]),
                    str(item["appearances"]),
                    str(item["successes"]),
                    str(item["failures"]),
                    f"[{rate_style}]{item['success_rate']:.1%}[/{rate_style}]",
                )
            console.print(table)

        if report.noise_candidates:
            console.print()
            console.print(
                "[yellow]Noise Candidates[/yellow]"
                " (low success rate, consider removing):"
            )
            for item_id in report.noise_candidates:
                console.print(f"  - {escape(item_id)}")

        if report.total_feedback == 0:
            console.print()
            console.print(
                "[dim]No feedback recorded yet. Use 'trellis curate feedback' or"
                " POST /api/v1/packs/{pack_id}/feedback to record outcomes.[/dim]"
            )


@analyze_app.command("apply-noise-tags")
def apply_noise_tags(
    days: int = typer.Option(30, help="Days of history to analyze"),
    min_appearances: int = typer.Option(2, help="Minimum item appearances to score"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Analyze effectiveness AND apply noise tags to low-value items.

    Runs the full feedback loop: analyze_effectiveness → apply_noise_tags.
    Items that consistently correlate with task failure get tagged with
    signal_quality="noise" so PackBuilder excludes them by default.
    """
    event_log = get_event_log()
    document_store = get_document_store()
    registry = _get_registry()
    # #338: a demotion that reaches only the document store leaves the
    # semantic axis serving the item's pre-demotion snapshot.
    vector_store = resolve_vector_store(registry)
    settings_values = load_settings_values(registry.stores_dir)

    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.apply-noise-tags",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = run_effectiveness_feedback(
            event_log,
            document_store,
            days=days,
            min_appearances=min_appearances,
            vector_store=vector_store,
            demotion_settings=settings_values,
        )
        if _meta_record.enabled and report.noise_candidates:
            _meta_record.produced_finding(
                f"noise-tags-applied-d{days}",
                finding_type="NoiseTagsApplied",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
    else:
        console.print(f"[bold]Effectiveness Feedback Applied[/bold] (last {days} days)")
        console.print(f"  Packs analyzed: {report.total_packs}")
        console.print(f"  Feedback events: {report.total_feedback}")
        console.print(f"  Overall success rate: {report.success_rate:.1%}")
        _print_demotion_outcome(report)


@analyze_app.command("token-usage")
def token_usage(
    days: int = typer.Option(7, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Analyze token usage across CLI, MCP, and SDK layers."""
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.token-usage",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_token_usage(event_log, days=days, limit=limit)
        if _meta_record.enabled and report.total_responses > 0:
            _meta_record.produced_finding(
                f"token-usage-report-d{days}",
                finding_type="TokenUsageReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    console.print(f"[bold]Token Usage Report[/bold] (last {days} days)")
    if report.scan.truncated:
        # #374, same placement as `analyze backend-health`: before any
        # number, because every count below was computed over a shorter
        # window than the header just claimed.
        console.print(f"  [yellow]window[/yellow] {report.scan.note}")
    console.print(f"  Total responses: {report.total_responses}")
    console.print(f"  Total tokens: {report.total_tokens:,}")
    console.print(f"  Avg tokens/response: {report.avg_tokens_per_response:.1f}")

    if report.by_layer:
        console.print()
        layer_table = Table(title="By Layer")
        layer_table.add_column("Layer", style="cyan")
        layer_table.add_column("Responses", justify="right")
        layer_table.add_column("Total Tokens", justify="right")
        layer_table.add_column("Avg Tokens", justify="right")

        for layer, stats in sorted(report.by_layer.items()):
            layer_table.add_row(
                layer.upper(),
                str(stats["count"]),
                f"{stats['total_tokens']:,}",
                f"{stats['avg_tokens']:.1f}",
            )
        console.print(layer_table)

    if report.by_operation:
        console.print()
        op_table = Table(title="Top Operations by Token Usage")
        op_table.add_column("Operation", style="cyan")
        op_table.add_column("Layer", style="dim")
        op_table.add_column("Calls", justify="right")
        op_table.add_column("Total Tokens", justify="right")
        op_table.add_column("Avg Tokens", justify="right")

        for op in report.by_operation:
            op_table.add_row(
                op["operation"],
                op["layer"],
                str(op["count"]),
                f"{op['total_tokens']:,}",
                f"{op['avg_tokens']:.1f}",
            )
        console.print(op_table)

    if report.over_budget:
        console.print()
        console.print(
            f"[yellow]Over-Budget Responses ({len(report.over_budget)})[/yellow]"
        )
        budget_table = Table()
        budget_table.add_column("Operation", style="cyan")
        budget_table.add_column("Layer")
        budget_table.add_column("Response Tokens", justify="right")
        budget_table.add_column("Budget", justify="right")
        budget_table.add_column("When")

        for item in report.over_budget[:20]:
            budget_table.add_row(
                item["operation"],
                item["layer"],
                str(item["response_tokens"]),
                str(item["budget_tokens"]),
                item["occurred_at"][:16],
            )
        console.print(budget_table)

    if report.total_responses == 0:
        console.print()
        console.print(
            "[dim]No token usage recorded yet. Token tracking is enabled"
            " on MCP macro tools automatically.[/dim]"
        )


def _print_capture_coverage(capture: CaptureCoverageReport) -> None:
    """Render the capture section of ``analyze health``.

    A rate is printed only when one exists. Otherwise the *state* is printed
    — ``unobserved`` / ``stale`` / ``degraded`` are three different problems
    and a single "0%" would send the reader to debug the wrong one.
    """
    if capture.capture_rate is not None:
        console.print(
            f"  Capture: {capture.sessions_with_memory}/"
            f"{capture.eligible_sessions} eligible sessions produced a memory "
            f"({capture.capture_rate:.0%}) over {capture.funnel.sweeps} sweep(s)"
        )
        if capture.judge_outage:
            # The window's rate predates the outage; say the pipeline is down
            # now, beside the number it would otherwise vouch for.
            console.print(
                f"    [yellow]degraded[/yellow] {escape(capture.degraded_reason)}"
            )
    else:
        console.print(
            f"  Capture: [yellow]{capture.state}[/yellow] \u2014 no rate "
            f"({capture.suppressed_reason or 'unavailable'})"
        )
        if capture.degraded_reason:
            console.print(f"    {escape(capture.degraded_reason)}")
    funnel = capture.funnel
    if funnel.sweeps:
        console.print(
            f"    funnel: {funnel.sessions_seen} seen -> "
            f"{funnel.sessions_parsed} parsed -> "
            f"{funnel.sessions_triggered} eligible "
            f"({funnel.sessions_skipped_watermark} watermark, "
            f"{funnel.sessions_skipped_ephemeral} ephemeral, "
            f"{funnel.sessions_skipped_empty} empty, "
            f"{funnel.sessions_sampled_out} sampled out, "
            f"{funnel.sessions_judge_unavailable} judge down)"
        )
        if funnel.sessions_judge_unavailable_by_reason:
            by_reason = ", ".join(
                f"{count} {escape(reason)}"
                for reason, count in sorted(
                    funnel.sessions_judge_unavailable_by_reason.items()
                )
            )
            console.print(f"    judge down by reason: {by_reason}")
        if funnel.sessions_skipped_egress_withheld or (
            funnel.sessions_skipped_egress_unreadable
        ):
            console.print(
                f"    egress: {funnel.sessions_skipped_egress_withheld} withheld, "
                f"{funnel.sessions_skipped_egress_unreadable} unreadable "
                f"(parsed sessions kept off the distillation route)"
            )
        if funnel.supersessions_refused:
            console.print(
                f"    supersessions: {funnel.supersessions_refused} refused "
                "(target no longer current or deleted; counted per sweep)"
            )
        if funnel.memories_label_inherited:
            levels = ", ".join(
                f"{count} {escape(level)}"
                for level, count in sorted(
                    funnel.memories_label_inherited_by_level.items()
                )
            )
            line = (
                f"    labels: {funnel.memories_label_inherited} of "
                f"{funnel.memories_written} written memories inherited a label "
                f"({levels})"
            )
            if funnel.sweeps_reporting_label_inheritance < funnel.sweeps:
                line += (
                    f"; reported by {funnel.sweeps_reporting_label_inheritance} "
                    f"of {funnel.sweeps} sweeps"
                )
            console.print(line)
    for note in capture.notes:
        console.print(f"    [dim]{escape(note)}[/dim]")


def _print_precedent_sync(sync: PrecedentSyncReport) -> None:
    """Render the precedent re-stamp line of ``analyze health``.

    Counts only. The ids of the precedents still withheld or stale ride in
    ``reasons``, which the caller escapes, so no identifier reaches Rich here.
    Silent when no precedent was reinstated: most windows have none.
    """
    if sync.reinstatements == 0:
        return
    console.print(
        f"  Precedent re-stamps: {sync.failed_reinstatements}/"
        f"{sync.reinstatements} reinstatement(s) reported a failed re-stamp, "
        f"{len(sync.document_unresolved)} document / "
        f"{len(sync.vector_unresolved)} vector still unresolved"
        + (f", {len(sync.uncertain)} uncertain" if sync.uncertain else "")
    )


def _print_embed_egress(egress: EmbedEgressReport | None) -> None:
    """Render the withheld-embed line of ``analyze health``.

    Counts only; the ids behind an unreadable skip ride in ``reasons``, which
    the caller escapes. Silent when nothing was withheld: most windows have none.
    """
    if egress is None or (egress.withheld == 0 and egress.unreadable == 0):
        return
    console.print(
        f"  Embeds kept off the embedder: {egress.withheld} withheld by label, "
        f"{egress.unreadable} unreadable (embeddings.local is not declared true)"
    )


def _print_retrieval_adoption(retrieval: RetrievalAdoptionReport) -> None:
    """Render the retrieval-adoption line of ``analyze health``.

    Counts and a ratio only, so no identifier reaches Rich. Below the session
    minimum the ratio is withheld and the line says how many sessions there
    were against how many are needed, rather than printing a percentage over
    a handful of sessions.
    """
    if retrieval.adoption is None:
        console.print(
            f"  Retrieval: [dim]insufficient_data[/dim] \u2014 "
            f"{retrieval.sessions} captured session(s), "
            f"{retrieval.min_sessions} needed for a rate"
        )
        return
    style = "yellow" if retrieval.state == "warn" else "green"
    console.print(
        f"  Retrieval: {retrieval.sessions_with_packs}/{retrieval.sessions} "
        f"captured sessions received a pack "
        f"([{style}]{retrieval.adoption:.0%}[/{style}], "
        f"floor {retrieval.floor:.0%})"
    )


def _print_tool_table(by_tool: dict[str, ToolWriteStats]) -> None:
    """Render the per-surface accept/reject table in ``analyze health``.

    Two notes ride under the table rather than in it, because neither fits
    a flat accept/boundary/executor column: a surface with more than one
    ``Operation`` folded into ``accepted`` gets its breakdown named, and a
    surface that answered some calls with success but wrote nothing (a
    duplicate ``save_memory``) gets that count named, since those calls are
    in its attempts but in none of the columns.
    """
    tool_table = Table(show_header=True, header_style="bold")
    tool_table.add_column("surface")
    tool_table.add_column("accepted", justify="right")
    tool_table.add_column("boundary rej", justify="right")
    tool_table.add_column("executor rej", justify="right")
    for surface, stats in sorted(by_tool.items()):
        tool_table.add_row(
            surface,
            str(stats.accepted),
            str(stats.boundary_rejected),
            str(stats.executor_rejected),
        )
    console.print(tool_table)
    for surface, stats in sorted(by_tool.items()):
        if len(stats.accepted_by_operation) > 1:
            breakdown = ", ".join(
                f"{op}={count}"
                for op, count in sorted(
                    stats.accepted_by_operation.items(), key=lambda item: -item[1]
                )
            )
            console.print(f"    {escape(surface)} by operation: {breakdown}")
        if stats.noop:
            console.print(
                f"    [dim]{escape(surface)}: {stats.noop} call(s) answered "
                "success without writing (duplicates), counted as attempts but "
                "not as accepted[/dim]"
            )
        if stats.coerced:
            by_rule = ", ".join(
                f"{escape(rule)}={count}"
                for rule, count in sorted(stats.coerced_by_rule.items())
            )
            rate = (
                f", {stats.coercion_rate:.0%} of attempts"
                if stats.coercion_rate
                else ""
            )
            console.print(
                f"    [dim]{escape(surface)}: {stats.coerced} accepted call(s) "
                f"were repaired at the boundary ({by_rule}){rate}; counted as "
                "accepted, not as rejections[/dim]"
            )


def _print_serving_builds(builds: ServingBuildsReport) -> None:
    """Render which builds assembled the window's packs, one row per build.

    Printed whenever the window has packs, a single build included: the
    table is how an operator reads *which* build is serving, and a mix is
    only visible against it. The warning for a mix rides in ``reasons``.
    Every label is a version or a commit, so each goes through ``escape``.
    Times print without a zone to keep the table inside 80 columns, where a
    narrower build column would fold a version mid-token; the heading
    carries the zone. A stale stamp is a note under the table, as in
    :func:`_print_tool_table`, rather than a suffix that would widen a cell.
    """
    if not builds.groups:
        return
    plural = "build" if len(builds.groups) == 1 else "builds"
    console.print(
        f"  Serving builds (UTC): {builds.packs} pack(s) from "
        f"{len(builds.groups)} {plural}"
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("build")
    table.add_column("packs", justify="right")
    table.add_column("first seen")
    table.add_column("last seen")
    for group in builds.groups:
        table.add_row(
            escape(group.label),
            str(group.packs),
            f"{group.first_seen:%Y-%m-%d %H:%M}",
            f"{group.last_seen:%Y-%m-%d %H:%M}",
        )
    console.print(table)
    for group in builds.groups:
        if group.stamp_stale:
            console.print(
                f"    [dim]{escape(group.label)}: stale stamp, the commit is what "
                "the install metadata said and the working tree had moved on[/dim]"
            )


def _print_recovery(console: Console, recovery: RecoveryReport) -> None:
    """The recovered share and its caveat, or nothing when nothing was tracked.

    Rejections still inside their window are named but not rated: they have
    not had the chance to be retried, so counting them as unrecovered would
    read as failure what is only recent. All numbers, so nothing here needs
    escaping; the note is printed with ``markup=False``.
    """
    if recovery.tracked_rejections == 0:
        return
    waiting = recovery.pending_rejections
    if recovery.recovered_share is None:
        console.print(
            f"    recovered: not measurable yet, {waiting} tracked boundary "
            "rejection(s) still inside the window"
        )
    else:
        settled = recovery.tracked_rejections - waiting
        more = f", {waiting} more still inside the window" if waiting else ""
        console.print(
            f"    recovered: {recovery.recovered_rejections}/{settled} tracked "
            f"boundary rejections followed by an accepted call "
            f"({recovery.recovered_share:.0%}){more}"
        )
    console.print(f"      {recovery.note}", markup=False)


@analyze_app.command("health")
def health(
    days: int = typer.Option(7, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Deterministic backend health: write rejections + serve attribution.

    The write section aggregates WRITE_REJECTED (tool-boundary schema
    rejections), MUTATION_REJECTED (executor stages), and
    MUTATION_EXECUTED into per-tool accept/reject rates with a closed
    rejection taxonomy. The serve section reports the two coverage rates
    the learning join depends on (packs carrying injected_items[],
    feedback carrying item attribution), and states the retrieval-
    availability assumption untargeted feedback rests on (#365). The
    capture section reports what fraction of eligible sessions produced a
    memory, distinguishing "never deployed", "stopped" and "running but
    capturing nothing" instead of collapsing them into a low rate. The
    retrieval section reports what share of captured sessions were served
    at least one pack, and withholds the rate below ten sessions. The
    serving-builds table groups the window's packs by the build that
    assembled them, and warns when an older build was still serving after
    the newest build began, because a long-lived client can keep
    serving from an old build after a redeploy.
    Status is `warn` with named reasons when any deterministic threshold
    trips — the surface the grooming loop watches.
    """
    from trellis.ops.write_health import summarize_backend_health  # noqa: PLC0415

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.health",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_backend_health(event_log, days=days)
        if _meta_record.enabled and report.status != "ok":
            _meta_record.produced_finding(
                f"backend-health-warn-d{days}",
                finding_type="BackendHealthReport",
            )

    if output_format == "json":
        # ``mode="json"`` because the capture section carries
        # ``last_sweep_at`` as a datetime, which json.dumps cannot encode.
        print(json.dumps(report.model_dump(mode="json")))
        return

    status_style = "green" if report.status == "ok" else "yellow"
    console.print(
        f"[bold]Backend Health[/bold] (last {days} days) "
        f"[{status_style}]{report.status.upper()}[/{status_style}]"
    )
    if report.scan.truncated:
        # #374. Printed before any number, because every count below was
        # computed over a shorter window than the header just claimed.
        console.print(f"  [yellow]window[/yellow] {report.scan.note}")
    write = report.write
    noop_clause = f", {write.noop} answered without writing" if write.noop else ""
    coerced_clause = (
        f", {write.coerced} of the accepted repaired at the boundary"
        if write.coerced
        else ""
    )
    overwrite_clause = (
        f", {write.overwrites} replaced an existing document"
        if write.overwrites
        else ""
    )
    console.print(
        f"  Writes: {write.accepted} accepted, "
        f"{write.boundary_rejected} rejected at boundary, "
        f"{write.executor_rejected} rejected in executor{noop_clause}"
        f"{coerced_clause}{overwrite_clause} "
        f"({write.rejection_rate:.0%} of {write.attempts} attempts)"
    )
    if write.by_tool:
        _print_tool_table(write.by_tool)
    _print_recovery(console, write.recovery)
    if write.boundary_kinds:
        console.print("  Boundary rejection taxonomy (error elements, not calls):")
        for label, count in sorted(
            write.boundary_kinds.items(), key=lambda item: -item[1]
        ):
            console.print(f"    {count:>3}  {escape(label)}")
    serve = report.serve
    console.print(
        f"  Serve: {serve.packs_with_injected_items}/{serve.packs} packs carry "
        f"injected_items ({serve.injected_coverage:.0%}); "
        f"{serve.feedback_attributed}/{serve.feedback_events} feedback events "
        f"attributed ({serve.attribution_rate:.0%})"
    )
    if serve.feedback_events:
        # The headline rate mixes callers who could cite with callers who
        # had no pack to cite. Show the split so the reader can tell an
        # ergonomics problem from a retrieval-adoption one.
        console.print(
            f"    of which pack-targeted: "
            f"{serve.pack_targeted_attributed}/{serve.pack_targeted_feedback} "
            f"cited ({serve.pack_attribution_rate:.0%}); "
            f"{serve.untargeted_feedback} named no pack "
            "(unjoinable by construction)"
        )
    if serve.stray_cited_ids:
        # #574. Rendered under the citation rate it qualifies, because
        # "cited" and "joined" read as the same thing and are not: these
        # verdicts were given and then dropped by the learning join.
        shapes = ", ".join(
            f"{count} {shape}"
            for shape, count in sorted(
                serve.stray_citations_by_shape.items(), key=lambda item: -item[1]
            )
        )
        # One f-string, not a concatenation: #492's rule judges a render
        # per ``{...}``, and a ``+`` hands it the whole line as one
        # expression that no inner ``escape`` can satisfy.
        detail = f" — {shapes}" if shapes else ""
        console.print(
            f"    [yellow]stray[/yellow] "
            f"{escape(str(serve.stray_cited_ids))}/"
            f"{escape(str(serve.cited_ids))} cited ids "
            f"({serve.stray_citation_rate:.1%}) were never served by the pack "
            f"that cited them, across {serve.packs_with_stray_citations} "
            f"pack(s){detail}"
        )
    if serve.retrieval_availability_note:
        # #365. Printed next to the number it qualifies, not in a footnote:
        # untargeted feedback is routinely read as "agents are not
        # retrieving", and this report cannot distinguish that from a
        # retrieval that failed in transport.
        console.print(
            f"    [yellow]assumption[/yellow] {serve.retrieval_availability_note}"
        )

    _print_serving_builds(serve.serving_builds)
    _print_capture_coverage(report.capture)
    extraction = report.memory_extraction
    if extraction.state != "unobserved":
        since = f"{extraction.since:%Y-%m-%d %H:%M} UTC" if extraction.since else "?"
        detail = f" ({escape(extraction.reason)})" if extraction.reason else ""
        console.print(f"  Memory extraction: {extraction.state}{detail} since {since}")
    _print_precedent_sync(report.precedent_sync)
    _print_embed_egress(report.embed_egress)
    _print_retrieval_adoption(report.retrieval)
    for reason in report.reasons:
        console.print(f"  [yellow]warn[/yellow] {escape(reason)}")
    if report.status == "ok" and write.attempts == 0 and serve.packs == 0:
        console.print("[dim]  No write or serve activity in window.[/dim]")


def _print_value_bounds(report: Any, *, lower: float) -> None:
    """Print the interval and the conditional beside the headline (#364).

    The headline alone is a point estimate over the 58% of injected tokens
    that got a verdict. The interval says how much of it is guesswork; the
    conditional says what the graded tokens looked like, labelled so it
    cannot be mistaken for a corrected headline.
    """
    upper = report.useful_token_fraction_upper_bound
    if upper is not None:
        console.print(
            f"    [bold]true share lies in [{lower:.1%}, {upper:.1%}][/bold] "
            "[dim](every ungraded token counted as useless .. as useful; "
            "the width IS the unjudged share)[/dim]"
        )
    if report.useful_token_fraction_judged is not None:
        console.print(
            f"    conditional on being graded: "
            f"{report.useful_token_fraction_judged:.1%} of "
            f"{report.judged_tokens:,} judged tokens "
            f"[dim]({report.judged_token_coverage or 0.0:.0%} of injected; "
            "NOT a corrected headline — the ungraded tokens are not "
            "missing at random)[/dim]"
        )
    elif report.judged_suppressed_reason:
        console.print(
            f"    [dim]conditional refused: {report.judged_suppressed_reason}[/dim]"
        )


def _print_value_axis(title: str, cells: list[Any], *, minimum: int) -> None:
    """Render one value-density axis, showing every cell's ``n``.

    A suppressed cell prints why it was refused rather than a fraction —
    the reader must never have to infer that a number is missing.
    """
    if not cells:
        return
    table = Table(title=f"Useful-token fraction by {title.lower()}")
    table.add_column(title, style="cyan")
    table.add_column("packs (n)", justify="right")
    table.add_column("injected tok", justify="right")
    table.add_column("helpful tok", justify="right")
    table.add_column("fraction", justify="right")
    # #364: judgement coverage is not uniform across axes, so a cell's
    # fraction cannot be read without knowing how much of it was graded.
    table.add_column("no verdict", justify="right")
    table.add_column("of graded", justify="right")
    for cell in cells:
        rendered = (
            f"[dim]refused (n<{minimum})[/dim]"
            if cell.suppressed
            else f"{cell.useful_token_fraction or 0.0:.1%}"
        )
        unjudged = (
            "[dim]—[/dim]"
            if cell.unjudged_token_fraction is None
            else f"{cell.unjudged_token_fraction:.0%}"
        )
        conditional = (
            "[dim]—[/dim]"
            if cell.useful_token_fraction_judged is None
            else f"{cell.useful_token_fraction_judged:.1%}"
        )
        table.add_row(
            cell.key,
            str(cell.attributed_packs),
            f"{cell.injected_tokens:,}",
            f"{cell.helpful_tokens:,}",
            rendered,
            unjudged,
            conditional,
        )
    console.print(table)


def _print_graph_selection_axis(
    cells: list[Any],
    *,
    minimum: int,
    title: str = "Citations per serving by graph selection",
    key_column: str = "graph_selection",
) -> None:
    """Render citations per serving by a graph bucket, every ``n`` shown.

    ``graph_selection`` by default; ``by_graph_seed_namespace`` passes its own
    ``title`` and ``key_column``. Unlike the token axes this counts servings,
    and prints the raw counts for a thin bucket too: only its rates are
    refused. Every bucket prints, including an empty one, so the buckets
    visibly sum to the total.
    """
    if not any(cell.servings for cell in cells):
        return
    table = Table(title=title)
    table.add_column(key_column, style="cyan")
    table.add_column("packs (n)", justify="right")
    table.add_column("servings (n)", justify="right")
    table.add_column("helpful", justify="right")
    table.add_column("unhelpful", justify="right")
    table.add_column("no verdict", justify="right")
    table.add_column("of which ignored", justify="right")
    table.add_column("helpful/serving", justify="right")
    table.add_column("unhelpful/serving", justify="right")
    refused = f"[dim]refused (n<{minimum})[/dim]"
    for cell in cells:
        if cell.suppressed:
            helpful_rate = unhelpful_rate = refused
        elif cell.helpful_per_serving is None:
            helpful_rate = unhelpful_rate = "[dim]—[/dim]"
        else:
            helpful_rate = f"{cell.helpful_per_serving:.3f}"
            unhelpful_rate = f"{cell.unhelpful_per_serving:.3f}"
        table.add_row(
            escape(cell.key),
            str(cell.attributed_packs),
            str(cell.servings),
            str(cell.helpful_servings),
            str(cell.unhelpful_servings),
            str(cell.unjudged_servings),
            str(cell.ignored_servings),
            helpful_rate,
            unhelpful_rate,
        )
    console.print(table)


def _print_tier_axis(cells: list[Any], *, minimum: int) -> None:
    """Render served tokens by disclosure tier: body, pointer, unknown.

    ``unknown`` is a row whose pack recorded no tier (a sectioned pack, or
    one from before ``disclosure`` was recorded). It is never inferred from
    rank, so it prints even when it is the largest row.
    """
    if not any(cell.items for cell in cells):
        return
    table = Table(title="Served tokens by disclosure tier")
    table.add_column("tier", style="cyan")
    table.add_column("items (n)", justify="right")
    table.add_column("injected tokens", justify="right")
    table.add_column("helpful", justify="right")
    table.add_column("unhelpful", justify="right")
    table.add_column("no verdict", justify="right")
    table.add_column("of which ignored", justify="right")
    table.add_column("no verdict share", justify="right")
    refused = f"[dim]refused (n<{minimum})[/dim]"
    for cell in cells:
        share = (
            refused
            if cell.suppressed
            else "[dim]—[/dim]"
            if cell.unjudged_token_fraction is None
            else f"{cell.unjudged_token_fraction:.1%}"
        )
        table.add_row(
            escape(cell.tier),
            str(cell.items),
            f"{cell.injected_tokens:,}",
            f"{cell.helpful_tokens:,}",
            f"{cell.unhelpful_tokens:,}",
            f"{cell.unjudged_tokens:,}",
            f"{cell.ignored_tokens:,}",
            share,
        )
    console.print(table)


def _pct1(value: float | None) -> str:
    """One-decimal percent, or a dash for a ratio that has no value."""
    return "-" if value is None else f"{value:.1%}"


def _print_implicit_block(implicit: Any) -> None:
    """Render the report-only implicit signals, apart from the headline.

    Prints counts for a refused ratio too: only the ratio is withheld, so a
    reader sees how far short of the floor the sample is.
    """
    if not implicit.packs:
        return
    console.print()
    console.print(
        "  [bold]Implicit signals[/bold] "
        "[dim](report-only; never merged into the useful-token fraction)[/dim]"
    )
    if implicit.fetch_scan.truncated:
        console.print(
            f"    [yellow]fetch window[/yellow] {escape(implicit.fetch_scan.note)}"
        )
    if implicit.fetch_suppressed:
        console.print(
            f"    fetched tokens: {implicit.fetched_tokens:,} of "
            f"{implicit.injected_tokens:,} injected "
            f"[dim](share refused: {escape(implicit.fetch_suppressed_reason)})[/dim]"
        )
    else:
        console.print(
            f"    fetched tokens: {implicit.fetched_tokens:,} of "
            f"{implicit.injected_tokens:,} injected "
            f"({_pct1(implicit.fetched_token_fraction)}, "
            f"n={implicit.packs} pack(s))"
        )
    console.print(
        f"    fetched items: {implicit.fetched_items} from "
        f"{implicit.fetch_events} fetch event(s); "
        f"{implicit.fetched_unjudged_tokens:,} fetched tokens had no verdict"
    )
    console.print(
        f"    unjoined fetched items: {implicit.fetch_unjoined} "
        f"(no pack {implicit.fetch_unjoined_no_pack}, "
        f"pack not in window {implicit.fetch_unjoined_pack_not_in_window}, "
        f"item not served {implicit.fetch_unjoined_item_not_served})"
    )
    if implicit.fetch_joined_nearby:
        console.print(
            f"    fetched from a nearby section: {implicit.fetch_joined_nearby}"
        )
    counts = (
        f"{implicit.fetched_graded_helpful_servings}/"
        f"{implicit.fetched_graded_servings} fetched-and-graded helpful vs "
        f"{implicit.graded_helpful_servings}/{implicit.graded_servings} graded"
    )
    if implicit.agreement_suppressed:
        console.print(
            f"    agreement refused: {counts} "
            f"[dim]({escape(implicit.agreement_suppressed_reason)}, "
            f"floor {implicit.min_fetch_overlap})[/dim]"
        )
    else:
        console.print(
            f"    P(helpful | fetched) {_pct1(implicit.p_helpful_given_fetched)}"
            f" vs P(helpful) {_pct1(implicit.p_helpful)} [dim]({counts})[/dim]"
        )
    console.print(
        f"    re-retrieved packs: {implicit.re_retrieved_packs} of "
        f"{implicit.packs_with_session} with a session "
        f"[dim](weak signal; {implicit.re_retrieval_window_minutes}-minute "
        f"window; {implicit.packs_without_session} without a session)[/dim]"
    )
    for note in implicit.notes:
        console.print(f"    [dim]note: {escape(note)}[/dim]")


@analyze_app.command("replay")
def replay(  # noqa: PLR0911, PLR0912, PLR0915 - one flag per arm, dispatched here
    days: int = typer.Option(30, help="Days of history to replay"),
    excerpt_max_chars: int | None = typer.Option(
        None,
        "--excerpt-max-chars",
        help="Counterfactual uniform excerpt cap (the width lever).",
    ),
    body_items: int | None = typer.Option(
        None,
        "--body-items",
        help="Graduated-disclosure cut: items past this rank priced as pointers.",
    ),
    max_items: int | None = typer.Option(
        None,
        "--max-items",
        help="Hard item ceiling. Items past it are DROPPED, not demoted.",
    ),
    no_refill: bool = typer.Option(
        False,
        "--no-refill",
        help=(
            "Suppress the greedy re-fill so the pricing effect is isolated "
            "from the admission effect. The shipped walk DOES re-fill, so "
            "this arm is diagnostic, not a prediction."
        ),
    ),
    class_prior: bool = typer.Option(
        False,
        "--class-prior",
        help=(
            "Replay trellis.retrieve.class_prior instead of a width policy: "
            "reports matched servings, helpful lost, unhelpful removed, and "
            "tokens freed. Resolves mode/forms/axes/scope the same way "
            "PackBuilder does, so this replays whatever the gate is "
            "actually configured to do; TRELLIS_CLASS_PRIOR_SCOPE="
            "parents_and_chunks prices the chunks of a form too, resolving "
            "each served chunk's parent through the document store."
        ),
    ),
    entity_requires_description: bool = typer.Option(
        False,
        "--entity-requires-description",
        help=(
            "Substance arm: withhold every served graph entity whose node has "
            "no (or only a blank) description. Removal-only; judged as "
            "served: the node is read from the graph's history at the pack's "
            "time. Combines with --class-prior and --min-distinct-words."
        ),
    ),
    min_distinct_words: int | None = typer.Option(
        None,
        "--min-distinct-words",
        help=(
            "Substance arm: withhold every served item whose text has fewer "
            "than this many distinct words (the content floor's measure). "
            "Removal-only; entities are judged as served (graph history at "
            "the pack's time), documents on their current content."
        ),
    ),
    graph_selection: str | None = typer.Option(
        None,
        "--graph-selection",
        help=(
            "Withhold every serving whose graph_selection equals this value "
            "(recency_window, seeded or caller_seeded): reports servings "
            "matched, helpful lost, unhelpful removed, tokens freed, and "
            "what the freed budget would have admitted instead."
        ),
    ),
    authority_rank: bool = typer.Option(
        False,
        "--authority-rank",
        help=(
            "Re-rank served rows as authority_rank_mode=on would (default "
            "weights) and re-run the walk and graduated disclosure: reports "
            "packs re-ordered, body/pointer moves and how cited items moved."
        ),
    ),
    relevance_cutoff: bool = typer.Option(
        False,
        "--relevance-cutoff",
        help=(
            "Replay trellis.retrieve.relevance_cutoff: per served item, the "
            "helpful, unhelpful and unjudged servings and tokens the cut "
            "would remove. Thresholds come from --semantic-min / "
            "--semantic-ratio, else the TRELLIS_RELEVANCE_CUTOFF_SEMANTIC_* "
            "env vars. Packs without native scores count as unpriced."
        ),
    ),
    semantic_min: float | None = typer.Option(
        None,
        "--semantic-min",
        help="With --relevance-cutoff: absolute native semantic floor.",
    ),
    semantic_ratio: float | None = typer.Option(
        None,
        "--semantic-ratio",
        help=(
            "With --relevance-cutoff: floor as a fraction (0-1) of the "
            "pack's best native semantic score."
        ),
    ),
    evidence_exempt: bool = typer.Option(
        False,
        "--evidence-exempt",
        help=(
            "With --relevance-cutoff: also price the evidence exemption "
            "(relevance_cutoff_evidence_exempt=on): how many cut servings "
            "net positive feedback evidence, as recorded before each pack, "
            "would restore."
        ),
    ),
    feedback_prior: bool = typer.Option(
        False,
        "--feedback-prior",
        help=(
            "Re-rank each pack as feedback_prior_mode=on would, from feedback "
            "and fetches recorded before that pack (never its own), and re-run "
            "the walk and graduated disclosure: reports evidence coverage, "
            "moves, body/served changes for cited items and the token effect."
        ),
    ),
    affinity_boost: bool = typer.Option(
        False,
        "--affinity-boost",
        help=(
            "Report-only: re-rank each pack's recorded candidates with session "
            "captures from the pack's own session_id scored x--session-boost "
            "and from its own project x--project-boost, and re-run the walk "
            "and graduated disclosure: reports coverage on both sides, "
            "baseline vs counterfactual items and tokens by verdict, and "
            "own-session/own-project captures moved between cut and served."
        ),
    ),
    session_boost: float | None = typer.Option(
        None,
        "--session-boost",
        help="With --affinity-boost: own-session multiplier (default 1.5).",
    ),
    project_boost: float | None = typer.Option(
        None,
        "--project-boost",
        help="With --affinity-boost: own-project multiplier (default 1.15).",
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Replay a window's packs under a different serving policy.

    ``analyze value`` says what the served packs delivered. This says what
    a *different* policy would have delivered on the same packs, same
    citations — the only honest before/after available, because a trimming
    change affects future packs while the window is already assembled.

    The walk is re-run, not modelled: PACK_ASSEMBLED.budget_trace[] records
    every candidate the budget saw and what each was charged, including the
    ones it rejected.

    Read the saving next to what it cost. Two lines always print: how many
    cited-helpful items lost their body to a pointer (still fetchable by
    id), and how many an item ceiling removed outright (not fetchable).
    A policy can always raise the fraction by serving less.

    ``--class-prior`` replays a different kind of change — a class-scoped
    serving rule, not a width lever — and reports different numbers; see
    ``trellis.retrieve.pack_replay.replay_class_prior``. It cannot be
    combined with the width options above.

    ``--graph-selection`` is a third kind: it withholds the servings the
    graph axis chose one way (``recency_window`` ignores the intent and is
    opt-in since #961, so it matches only events recorded before that or on a
    deployment that opted in; ``seeded`` and ``caller_seeded`` expand a seed
    set) and re-runs each
    affected pack's token walk to say what the freed budget would admit; see
    ``trellis.retrieve.pack_replay.replay_graph_selection``. It cannot be
    combined with ``--class-prior``, the substance arms or the width options.

    ``--entity-requires-description`` and ``--min-distinct-words N`` price
    withholding stubs: removal-only arms that report, per served
    ``(pack, item)``, how many helpful, unhelpful and unjudged items and tokens
    the cut removes. Neither predicate is recorded in PACK_ASSEMBLED, so the
    stores answer: a graph entity is judged as served (its node is read from
    the graph's history at the pack's time, so a stub that gained a
    description later is still a stub), a document on its current content
    (the document store keeps no history). A row that cannot be read is
    counted ``unresolved``, never removed or kept. They combine with each
    other and with ``--class-prior`` (a serving two rules remove counts
    once), not with the width options.

    ``--authority-rank`` re-ranks instead of withholding: it scores each
    served row as the default-off authority boost would and re-runs the item
    cut, the token walk and graduated disclosure; see
    ``trellis.retrieve.pack_replay.replay_authority_rank``. Unserved
    candidates are not re-scored. It combines with no other option.

    ``--feedback-prior`` re-ranks every recorded candidate by the
    default-off feedback prior, using for each pack only evidence recorded
    before it was assembled and never its own grades; see
    ``trellis.retrieve.pack_replay.replay_feedback_prior``. It combines with
    no other option.

    ``--affinity-boost`` is report-only (no serving flag exists): it re-ranks
    every recorded candidate, lifting session captures whose session or
    project matches the pack's, as each side's record names it; see
    ``trellis.retrieve.pack_replay.replay_affinity``. It combines with no
    other option but ``--session-boost`` and ``--project-boost``.

    Examples::

        trellis analyze replay --affinity-boost
        trellis analyze replay --affinity-boost --session-boost 2 --project-boost 1
        trellis analyze replay --authority-rank
        trellis analyze replay --feedback-prior
        trellis analyze replay --body-items 12
        trellis analyze replay --excerpt-max-chars 300
        trellis analyze replay --excerpt-max-chars 300 --no-refill
        trellis analyze replay --max-items 12
        trellis analyze replay --class-prior
        trellis analyze replay --graph-selection recency_window
        trellis analyze replay --entity-requires-description
        trellis analyze replay --min-distinct-words 5 --class-prior
    """
    if affinity_boost or session_boost is not None or project_boost is not None:
        affinity_refusal = _affinity_refusal(
            affinity_boost=affinity_boost,
            boosts={"--session-boost": session_boost, "--project-boost": project_boost},
            conflicts=[
                flag
                for flag, given in (
                    ("--relevance-cutoff", relevance_cutoff),
                    ("--semantic-min", semantic_min is not None),
                    ("--semantic-ratio", semantic_ratio is not None),
                    ("--evidence-exempt", evidence_exempt),
                    ("--feedback-prior", feedback_prior),
                    ("--authority-rank", authority_rank),
                    ("--class-prior", class_prior),
                    ("--graph-selection", graph_selection is not None),
                    ("--excerpt-max-chars", excerpt_max_chars is not None),
                    ("--body-items", body_items is not None),
                    ("--max-items", max_items is not None),
                    ("--no-refill", no_refill),
                    ("--entity-requires-description", entity_requires_description),
                    ("--min-distinct-words", min_distinct_words is not None),
                )
                if given
            ],
        )
        # The exit sits below the format branch
        # (``tests/unit/test_format_exit_parity_rule.py``).
        if affinity_refusal is not None:
            if output_format == "json":
                emit_json({"status": "error", "message": affinity_refusal})
            else:
                console.print(f"[red]{affinity_refusal}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        _replay_affinity_command(
            session_boost=session_boost,
            project_boost=project_boost,
            days=days,
            output_format=output_format,
            no_meta_trace=no_meta_trace,
        )
        return
    if (
        relevance_cutoff
        or semantic_min is not None
        or semantic_ratio is not None
        or evidence_exempt
    ):
        cutoff_conflicts = [
            flag
            for flag, given in (
                ("--authority-rank", authority_rank),
                ("--feedback-prior", feedback_prior),
                ("--class-prior", class_prior),
                ("--graph-selection", graph_selection is not None),
                ("--excerpt-max-chars", excerpt_max_chars is not None),
                ("--body-items", body_items is not None),
                ("--max-items", max_items is not None),
                ("--no-refill", no_refill),
                ("--entity-requires-description", entity_requires_description),
                ("--min-distinct-words", min_distinct_words is not None),
            )
            if given
        ]
        cutoff_refusal = _relevance_cutoff_refusal(
            relevance_cutoff=relevance_cutoff, conflicts=cutoff_conflicts
        )
        cutoff_config = None
        if cutoff_refusal is None:
            try:
                cutoff_config = _relevance_cutoff_replay_config(
                    semantic_min=semantic_min, semantic_ratio=semantic_ratio
                )
            except ValueError as exc:
                cutoff_refusal = escape(str(exc))
        # The exit sits below the format branch
        # (``tests/unit/test_format_exit_parity_rule.py``).
        if cutoff_refusal is not None or cutoff_config is None:
            message = cutoff_refusal or "invalid relevance cutoff"
            if output_format == "json":
                emit_json({"status": "error", "message": message})
            else:
                console.print(f"[red]{message}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        from trellis.retrieve.relevance_cutoff_replay import (  # noqa: PLC0415
            replay_relevance_cutoff,
        )

        cutoff_report = replay_relevance_cutoff(
            get_event_log(),
            config=cutoff_config,
            days=days,
            evidence_exempt=evidence_exempt,
        )
        if output_format == "json":
            print(json.dumps(cutoff_report.model_dump()))
            return
        _render_relevance_cutoff_replay(cutoff_report)
        return
    if feedback_prior:
        conflicts = [
            flag
            for flag, given in (
                ("--authority-rank", authority_rank),
                ("--class-prior", class_prior),
                ("--graph-selection", graph_selection is not None),
                ("--excerpt-max-chars", excerpt_max_chars is not None),
                ("--body-items", body_items is not None),
                ("--max-items", max_items is not None),
                ("--no-refill", no_refill),
                ("--entity-requires-description", entity_requires_description),
                ("--min-distinct-words", min_distinct_words is not None),
            )
            if given
        ]
        if conflicts:
            prior_refusal = (
                "--feedback-prior cannot be combined with "
                f"{escape(', '.join(conflicts))}"
            )
            # The exit sits below the format branch
            # (``tests/unit/test_format_exit_parity_rule.py``).
            if output_format == "json":
                emit_json({"status": "error", "message": prior_refusal})
            else:
                console.print(f"[red]{prior_refusal}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        _replay_feedback_prior_command(
            days=days, output_format=output_format, no_meta_trace=no_meta_trace
        )
        return
    if authority_rank:
        conflicts = [
            flag
            for flag, given in (
                ("--class-prior", class_prior),
                ("--graph-selection", graph_selection is not None),
                ("--excerpt-max-chars", excerpt_max_chars is not None),
                ("--body-items", body_items is not None),
                ("--max-items", max_items is not None),
                ("--no-refill", no_refill),
                ("--entity-requires-description", entity_requires_description),
                ("--min-distinct-words", min_distinct_words is not None),
            )
            if given
        ]
        if conflicts:
            authority_refusal = (
                "--authority-rank cannot be combined with "
                f"{escape(', '.join(conflicts))}"
            )
            # The exit sits below the format branch
            # (``tests/unit/test_format_exit_parity_rule.py``).
            if output_format == "json":
                emit_json({"status": "error", "message": authority_refusal})
            else:
                console.print(f"[red]{authority_refusal}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        _replay_authority_rank_command(
            days=days, output_format=output_format, no_meta_trace=no_meta_trace
        )
        return
    if graph_selection is not None:
        refusal = _graph_selection_refusal(
            graph_selection,
            conflicts=[
                flag
                for flag, given in (
                    ("--class-prior", class_prior),
                    ("--excerpt-max-chars", excerpt_max_chars is not None),
                    ("--body-items", body_items is not None),
                    ("--max-items", max_items is not None),
                    ("--no-refill", no_refill),
                    ("--entity-requires-description", entity_requires_description),
                    ("--min-distinct-words", min_distinct_words is not None),
                )
                if given
            ],
        )
        if refusal is not None:
            # The exit sits below the format branch: a refused invocation
            # exits 2 whatever ``--format`` says
            # (``tests/unit/test_format_exit_parity_rule.py``).
            if output_format == "json":
                emit_json({"status": "error", "message": refusal})
            else:
                console.print(f"[red]{refusal}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        _replay_graph_selection_command(
            graph_selection,
            days=days,
            output_format=output_format,
            no_meta_trace=no_meta_trace,
        )
        return
    if entity_requires_description or min_distinct_words is not None:
        from trellis.retrieve.pack_replay import ReplayPolicy  # noqa: PLC0415

        refusal = _substance_refusal(
            walk_levers=[
                flag
                for flag, given in (
                    ("--excerpt-max-chars", excerpt_max_chars is not None),
                    ("--body-items", body_items is not None),
                    ("--max-items", max_items is not None),
                    ("--no-refill", no_refill),
                )
                if given
            ],
            arms=[
                flag
                for flag, given in (
                    ("--entity-requires-description", entity_requires_description),
                    ("--min-distinct-words", min_distinct_words is not None),
                )
                if given
            ],
            min_distinct_words=min_distinct_words,
        )
        if refusal is not None:
            # The exit sits below the format branch: a refused invocation
            # exits 2 whatever ``--format`` says
            # (``tests/unit/test_format_exit_parity_rule.py``).
            if output_format == "json":
                emit_json({"status": "error", "message": refusal})
            else:
                console.print(f"[red]{refusal}[/red]", soft_wrap=True)
            raise typer.Exit(code=2)
        substance_policy = ReplayPolicy(
            entity_requires_description=entity_requires_description,
            min_distinct_words=min_distinct_words,
        )
        _replay_substance_command(
            substance_policy,
            class_prior=class_prior,
            days=days,
            output_format=output_format,
            no_meta_trace=no_meta_trace,
        )
        return
    if class_prior:
        from trellis.retrieve.class_prior import (  # noqa: PLC0415
            PARENTS_AND_CHUNKS_SCOPE,
            resolve_class_prior_config,
        )
        from trellis.retrieve.pack_replay import replay_class_prior  # noqa: PLC0415

        event_log = get_event_log()
        settings_values = load_settings_values(_get_registry().stores_dir)
        prior_config = resolve_class_prior_config(settings=settings_values)
        with wrap_cli_meta_analysis(
            agent_suffix="analyze",
            analyzer_name="cli.analyze.replay-class-prior",
            disabled=no_meta_trace,
        ) as _meta_record:
            # Only the chunk scope reads the document store (a chunk's form
            # is its parent's, and historical events record neither), so the
            # default invocation touches no store it did not before.
            prior_document_store = (
                _get_registry().knowledge.document_store
                if prior_config.scope == PARENTS_AND_CHUNKS_SCOPE
                else None
            )
            prior_report = replay_class_prior(
                event_log,
                config=prior_config,
                days=days,
                document_store=prior_document_store,
            )
            if _meta_record.enabled and prior_report.attributed_packs > 0:
                _meta_record.produced_finding(
                    f"pack-replay-class-prior-report-d{days}",
                    finding_type="ClassPriorReplayReport",
                )
        if output_format == "json":
            print(json.dumps(prior_report.model_dump()))
            return
        _render_class_prior_replay(prior_report)
        return

    from trellis.retrieve.pack_replay import (  # noqa: PLC0415
        ReplayPolicy,
        replay_pack_value,
    )

    try:
        policy = ReplayPolicy(
            excerpt_max_chars=excerpt_max_chars,
            body_items=body_items,
            max_items=max_items,
            refill=not no_refill,
        )
    except ValueError as exc:
        if output_format == "json":
            emit_json({"status": "error", "message": str(exc)})
        else:
            console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=2) from exc

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = replay_pack_value(event_log, policy=policy, days=days)
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-report-d{days}",
                finding_type="ReplayReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    _render_replay(report)


def _substance_refusal(
    *,
    walk_levers: list[str],
    arms: list[str],
    min_distinct_words: int | None,
) -> str | None:
    """Why the substance arms cannot run as invoked, or ``None``.

    Names the CLI flags, not the ``ReplayPolicy`` fields behind them: the
    reader typed ``--max-items``, not ``max_items``. Pure, so the exit stays in
    the command where the exit-parity rule can see it. The message is already
    markup-escaped.
    """
    if min_distinct_words is not None and min_distinct_words < 1:
        return f"--min-distinct-words must be >= 1; got {min_distinct_words}"
    if walk_levers:
        return (
            f"{escape(' and '.join(arms))} "
            f"{'is' if len(arms) == 1 else 'are'} removal-only and cannot be "
            f"combined with {escape(', '.join(walk_levers))}, which "
            f"{'re-runs' if len(walk_levers) == 1 else 're-run'} the token walk"
        )
    return None


def _replay_substance_command(
    policy: Any,
    *,
    class_prior: bool,
    days: int,
    output_format: str,
    no_meta_trace: bool,
) -> None:
    """The substance arms of ``analyze replay``, once the policy is validated.

    Only the stores a predicate needs are opened: the graph store for the
    entity arms, the document store for the word arm and for a chunk-scope
    class prior, so the invocation touches nothing it does not read.
    """
    from trellis.retrieve.class_prior import (  # noqa: PLC0415
        PARENTS_AND_CHUNKS_SCOPE,
        resolve_class_prior_config,
    )
    from trellis.retrieve.pack_replay import replay_substance  # noqa: PLC0415

    event_log = get_event_log()
    prior_config = (
        resolve_class_prior_config(
            settings=load_settings_values(_get_registry().stores_dir)
        )
        if class_prior
        else None
    )
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay-substance",
        disabled=no_meta_trace,
    ) as _meta_record:
        knowledge = _get_registry().knowledge
        needs_documents = policy.min_distinct_words is not None or (
            prior_config is not None and prior_config.scope == PARENTS_AND_CHUNKS_SCOPE
        )
        report = replay_substance(
            event_log,
            policy=policy,
            days=days,
            graph_store=knowledge.graph_store,
            document_store=knowledge.document_store if needs_documents else None,
            class_prior_config=prior_config,
        )
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-substance-report-d{days}",
                finding_type="SubstanceReplayReport",
            )
    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return
    _render_substance_replay(report)


def _render_substance_replay(report: Any) -> None:
    """Render a SubstanceReplayReport: counts only, never item text."""
    console.print(
        f"[bold]Substance Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(f"  policy: [cyan]{escape(report.policy)}[/cyan]")
    if report.class_prior:
        console.print(f"  class prior: [cyan]{escape(report.class_prior)}[/cyan]")
    for rule, basis in report.judged_on.items():
        console.print(f"  {escape(rule)} judged on: [cyan]{escape(basis)}[/cyan]")
    console.print()
    for label, tally in (
        ("served", report.served),
        ("removed", report.removed),
        ("unresolved", report.unresolved),
    ):
        console.print(
            f"  [bold]{label:<10}[/bold] {tally.items:>5} servings "
            f"{tally.tokens:>8,} tok   helpful {tally.helpful_items} "
            f"({tally.helpful_tokens:,} tok)  unhelpful {tally.unhelpful_items} "
            f"({tally.unhelpful_tokens:,} tok)  unjudged {tally.unjudged_items} "
            f"({tally.unjudged_tokens:,} tok)"
        )
    console.print()
    console.print(
        f"  removed by entity_requires_description: "
        f"{report.removed_by_entity_description}   "
        f"min_distinct_words: {report.removed_by_min_distinct_words}   "
        f"class_prior: {report.removed_by_class_prior}   "
        f"(several: {report.removed_by_several_rules})"
    )
    console.print(
        f"  unresolved by entity_requires_description: "
        f"{report.unresolved_entity_description}   "
        f"min_distinct_words: {report.unresolved_min_distinct_words}   "
        f"exempt from min_distinct_words: {report.exempt_from_min_distinct_words}"
    )
    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")


def _graph_selection_refusal(
    graph_selection: str, *, conflicts: list[str]
) -> str | None:
    """Why ``--graph-selection`` cannot run as invoked, or ``None``.

    Pure, so the exit stays in the command where the exit-parity rule can see
    it. The message is already markup-escaped.
    """
    from trellis.retrieve.strategies import (  # noqa: PLC0415
        GRAPH_SELECTION_CALLER_SEEDED,
        GRAPH_SELECTION_RECENCY_WINDOW,
        GRAPH_SELECTION_SEEDED,
    )

    known = (
        GRAPH_SELECTION_RECENCY_WINDOW,
        GRAPH_SELECTION_SEEDED,
        GRAPH_SELECTION_CALLER_SEEDED,
    )
    if conflicts:
        return (
            f"--graph-selection cannot be combined with {escape(', '.join(conflicts))}"
        )
    if graph_selection.strip() not in known:
        # A typo would otherwise replay as "nothing matched", which reads
        # as a finding about the corpus.
        return (
            f"unknown graph_selection {escape(graph_selection)!r}; "
            f"expected one of {escape(', '.join(known))}"
        )
    return None


def _replay_graph_selection_command(
    graph_selection: str,
    *,
    days: int,
    output_format: str,
    no_meta_trace: bool,
) -> None:
    """The ``--graph-selection`` arm of ``analyze replay``, once validated."""
    from trellis.retrieve.pack_replay import (  # noqa: PLC0415
        replay_graph_selection,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay-graph-selection",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = replay_graph_selection(
            event_log, graph_selection=graph_selection, days=days
        )
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-graph-selection-report-d{days}",
                finding_type="GraphSelectionReplayReport",
            )
    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return
    _render_graph_selection_replay(report)


def _replay_authority_rank_command(
    *, days: int, output_format: str, no_meta_trace: bool
) -> None:
    """The ``--authority-rank`` arm of ``analyze replay``."""
    from trellis.retrieve.pack_replay import (  # noqa: PLC0415
        replay_authority_rank,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay-authority-rank",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = replay_authority_rank(event_log, days=days)
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-authority-rank-report-d{days}",
                finding_type="AuthorityRankReplayReport",
            )
    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return
    _render_authority_rank_replay(report)


def _affinity_refusal(
    *,
    affinity_boost: bool,
    boosts: dict[str, float | None],
    conflicts: list[str],
) -> str | None:
    """Why an ``--affinity-boost`` invocation is refused, or ``None``."""
    if not affinity_boost:
        return "--session-boost and --project-boost need --affinity-boost"
    if conflicts:
        return (
            f"--affinity-boost cannot be combined with {escape(', '.join(conflicts))}"
        )
    for flag, value in boosts.items():
        if value is not None and not (math.isfinite(value) and value > 0):
            return f"{flag} must be a finite number above 0"
    return None


def _replay_affinity_command(
    *,
    session_boost: float | None,
    project_boost: float | None,
    days: int,
    output_format: str,
    no_meta_trace: bool,
) -> None:
    """The ``--affinity-boost`` arm of ``analyze replay``, already validated."""
    from trellis.retrieve.pack_replay import (  # noqa: PLC0415
        DEFAULT_PROJECT_BOOST,
        DEFAULT_SESSION_BOOST,
        replay_affinity,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay-affinity",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = replay_affinity(
            event_log,
            document_store=_get_registry().knowledge.document_store,
            days=days,
            session_boost=(
                DEFAULT_SESSION_BOOST if session_boost is None else session_boost
            ),
            project_boost=(
                DEFAULT_PROJECT_BOOST if project_boost is None else project_boost
            ),
        )
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-affinity-report-d{days}",
                finding_type="AffinityReplayReport",
            )
    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return
    _render_affinity_replay(report)


def _render_affinity_replay(report: Any) -> None:
    """Render an AffinityReplayReport."""
    console.print(
        f"[bold]Affinity Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs, session x"
        f"{report.session_boost}, project x{report.project_boost}; report-only)"
    )
    console.print(
        f"  replayed: {report.replayed_packs}   "
        f"not re-runnable: {report.unmodelled_packs}"
    )
    console.print(
        f"  packs with session / project: {report.packs_with_session} / "
        f"{report.packs_with_project} (domain_resolution "
        f"{report.packs_project_from_domain_resolution}, stamp "
        f"{report.packs_project_from_stamp})"
    )
    console.print(
        f"  candidates: {report.candidates}   captures: "
        f"{report.capture_candidates} (session known "
        f"{report.capture_candidates_with_session}, project known "
        f"{report.capture_candidates_with_project}, unresolved "
        f"{report.capture_candidates_unresolved})"
    )
    console.print(
        f"  own-session / own-project candidates: "
        f"{report.own_session_candidates} / {report.own_project_candidates} "
        f"in {report.packs_with_match} pack(s)"
    )
    for label, arm in (
        ("baseline", report.baseline),
        ("counterfactual", report.counterfactual),
    ):
        console.print(
            f"  {label + ':':<16}{arm.items} items ({arm.body_items} bodies), "
            f"{arm.tokens:,} tokens; helpful {arm.helpful_items}/"
            f"{arm.helpful_tokens:,}, unhelpful {arm.unhelpful_items}/"
            f"{arm.unhelpful_tokens:,}, unjudged {arm.unjudged_items}/"
            f"{arm.unjudged_tokens:,} (items/tokens)"
        )
    console.print(
        f"  own-session cut->served / served->cut: "
        f"{report.own_session_cut_to_served} / {report.own_session_served_to_cut}"
    )
    console.print(
        f"  own-project cut->served / served->cut: "
        f"{report.own_project_cut_to_served} / {report.own_project_served_to_cut}"
    )
    console.print(
        f"  packs re-ordered: {report.packs_order_changed}   newly served: "
        f"{report.newly_served} [dim](never judged: unjudged, not a gain)[/dim]"
    )
    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")
    _print_session_dedup_note(report)


def _replay_feedback_prior_command(
    *, days: int, output_format: str, no_meta_trace: bool
) -> None:
    """The ``--feedback-prior`` arm of ``analyze replay``."""
    from trellis.retrieve.pack_replay import (  # noqa: PLC0415
        replay_feedback_prior,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.replay-feedback-prior",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = replay_feedback_prior(event_log, days=days)
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-replay-feedback-prior-report-d{days}",
                finding_type="FeedbackPriorReplayReport",
            )
    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return
    _render_feedback_prior_replay(report)


def _render_feedback_prior_replay(report: Any) -> None:
    """Render a FeedbackPriorReplayReport."""
    console.print(
        f"[bold]Feedback-Prior Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs, evidence window "
        f"{report.evidence_window_days} days)"
    )
    console.print(
        f"  replayed: {report.replayed_packs}   "
        f"not re-runnable: {report.unmodelled_packs}"
    )
    console.print(
        f"  coverage:            {report.servings_with_evidence}/{report.servings} "
        f"servings, {report.packs_with_evidence} pack(s); "
        f"{report.candidates_with_evidence} unserved candidate(s)"
    )
    console.print(
        f"  packs re-ordered:    {report.packs_order_changed}   "
        f"servings up/down: {report.servings_moved_up}/{report.servings_moved_down}"
    )
    console.print(
        f"  servings demoted/promoted: {report.servings_demoted}/"
        f"{report.servings_promoted}"
    )
    console.print(
        f"  helpful body +/-:    {report.helpful_gained_body}/"
        f"{report.helpful_lost_body}   dropped: {report.helpful_dropped}"
    )
    console.print(
        f"  unhelpful body +/-:  {report.unhelpful_gained_body}/"
        f"{report.unhelpful_lost_body}   dropped: {report.unhelpful_dropped}"
    )
    console.print(
        f"  unjudged dropped:    {report.unjudged_dropped}   "
        f"newly served: {report.newly_served} [dim](never judged)[/dim]"
    )
    console.print(
        f"  tokens:              {report.tokens_before:,} -> "
        f"{report.tokens_after:,} ({report.token_delta:+,})"
    )
    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")
    _print_session_dedup_note(report)


def _print_session_dedup_note(report: Any) -> None:
    """The session-dedup caveat, when the report carries one."""
    note = getattr(report, "session_dedup_note", "")
    if note:
        console.print()
        console.print(f"  [yellow]{escape(note)}[/yellow]")


def _render_authority_rank_replay(report: Any) -> None:
    """Render an AuthorityRankReplayReport."""
    console.print(
        f"[bold]Authority-Rank Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(
        f"  replayed: {report.replayed_packs}   "
        f"not re-runnable: {report.unmodelled_packs}   "
        f"no boosted row: {report.packs_without_boost}"
    )
    console.print(f"  packs re-ordered:    {report.packs_order_changed}")
    by_signal = ", ".join(
        f"{escape(name)} {count}" for name, count in report.boosted_by_signal.items()
    )
    console.print(
        f"  boosted servings:    {report.boosted_servings}"
        + (f" [dim]({by_signal})[/dim]" if by_signal else "")
    )
    console.print(
        f"  body -> pointer:     {report.body_to_pointer}   "
        f"pointer -> body: {report.pointer_to_body}   "
        f"dropped: {report.served_now_dropped}"
    )
    console.print(
        f"  helpful up/down:     {report.helpful_up}/{report.helpful_down}   "
        f"unhelpful up/down: {report.unhelpful_up}/{report.unhelpful_down}"
    )
    console.print(
        f"  newly served:        {report.newly_served} [dim](never judged)[/dim]"
    )
    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")
    _print_session_dedup_note(report)


def _render_graph_selection_replay(report: Any) -> None:
    """Render a GraphSelectionReplayReport."""
    console.print(
        f"[bold]Graph-Selection Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(
        f"  withholding: [cyan]graph_selection={escape(report.graph_selection)}[/cyan]"
    )
    console.print()
    console.print(
        f"  matched servings:   {report.matched_servings} "
        f"[dim](in {report.affected_packs} pack(s))[/dim]"
    )
    console.print(f"  helpful lost:       {report.helpful_lost}")
    console.print(f"  unhelpful removed:  {report.unhelpful_removed}")
    console.print(f"  no verdict removed: {report.unjudged_removed}")
    console.print(
        f"  still served by another axis: {report.still_served_by_other_axis}"
    )
    console.print(f"  tokens freed:       {report.tokens_freed:,}")
    console.print()
    by_axis = ", ".join(
        f"{escape(axis)} {count}"
        for axis, count in report.replacement_by_strategy.items()
    )
    console.print(
        f"  freed budget would admit: {report.replacement_servings} serving(s), "
        f"{report.replacement_tokens:,} tokens"
        + (f" [dim]({by_axis})[/dim]" if by_axis else "")
    )
    console.print(
        f"    [dim]walk re-run on {report.refilled_packs} pack(s); "
        f"{report.unmodelled_packs} not re-runnable; none of these were ever "
        "served, so none is graded[/dim]"
    )

    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")


def _render_replay(report: Any) -> None:
    """Render a ReplayReport, saving and cost side by side."""
    console.print(
        f"[bold]Pack Policy Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(f"  policy: [cyan]{report.policy}[/cyan]")
    console.print()

    for arm in (report.baseline, report.counterfactual):
        frac = (
            f"{arm.useful_token_fraction:.1%}"
            if arm.useful_token_fraction is not None
            else "suppressed"
        )
        shape = f"{arm.body_items_served} bodies"
        if arm.pointer_items_served:
            shape += f" + {arm.pointer_items_served} pointers"
        console.print(
            f"  [bold]{arm.label:<28}[/bold] {arm.injected_tokens:>7,} tok  "
            f"useful-token fraction {frac:>10}   ({shape})"
        )

    console.print()
    if report.token_delta is not None:
        style = "green" if report.token_delta < 0 else "yellow"
        console.print(f"  tokens: [{style}]{report.token_delta:+.1%}[/{style}]")
    if report.fraction_delta is not None:
        style = "green" if report.fraction_delta > 0 else "red"
        console.print(
            f"  useful-token fraction: [{style}]{report.fraction_delta:+.1%}[/{style}]"
        )

    console.print()
    console.print("  [bold]What the policy cost[/bold]")
    withheld_style = "yellow" if report.helpful_bodies_withheld else "green"
    # Both counts are deltas against the "as served" arm above, each over the
    # servings that arm delivered in the form the policy takes away.
    console.print(
        f"    cited-helpful bodies served, now body withheld (id fetchable): "
        f"[{withheld_style}]{report.helpful_bodies_withheld}[/{withheld_style}]"
        f"/{report.helpful_bodies_served}"
    )
    dropped_style = "red" if report.helpful_items_dropped else "green"
    console.print(
        f"    cited-helpful servings dropped (unreachable):                  "
        f"[{dropped_style}]{report.helpful_items_dropped}[/{dropped_style}]"
        f"/{report.helpful_items_total}"
    )
    console.print(
        f"    items admitted that nobody graded:                             "
        f"{report.admitted_ungraded_items}"
    )

    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{note}[/dim]")
    _print_session_dedup_note(report)


def _relevance_cutoff_refusal(
    *, relevance_cutoff: bool, conflicts: list[str]
) -> str | None:
    """Why ``--relevance-cutoff`` cannot run as invoked, or ``None``."""
    if not relevance_cutoff:
        return (
            "--semantic-min, --semantic-ratio and --evidence-exempt need "
            "--relevance-cutoff"
        )
    if conflicts:
        return (
            f"--relevance-cutoff cannot be combined with {escape(', '.join(conflicts))}"
        )
    return None


def _relevance_cutoff_replay_config(
    *, semantic_min: float | None, semantic_ratio: float | None
) -> Any:
    """The cutoff config to replay: flags over env, mode as resolved.

    Raises ``ValueError`` for an out-of-range ratio.
    """
    from trellis.retrieve.relevance_cutoff import (  # noqa: PLC0415
        RelevanceCutoffConfig,
        resolve_relevance_cutoff_config,
    )

    settings_values = load_settings_values(_get_registry().stores_dir)
    resolved = resolve_relevance_cutoff_config(settings=settings_values)
    return RelevanceCutoffConfig(
        mode=resolved.mode,
        semantic_min=semantic_min
        if semantic_min is not None
        else resolved.semantic_min,
        semantic_ratio=(
            semantic_ratio if semantic_ratio is not None else resolved.semantic_ratio
        ),
    )


def _render_relevance_cutoff_replay(report: Any) -> None:
    """Render a RelevanceCutoffReplayReport."""
    console.print(
        f"[bold]Relevance-Cutoff Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(f"  config: [cyan]{escape(report.applied_config)}[/cyan]")
    console.print(f"  status: {escape(report.status)}")
    console.print()
    console.print(f"  priced servings:    {report.priced_servings}")
    console.print(f"  unpriced servings:  {report.unpriced_servings}")
    console.print(f"  cut servings:       {report.cut_servings}")
    console.print(
        f"  helpful removed:    {report.helpful_removed} "
        f"({report.helpful_tokens_removed:,} tokens)"
    )
    console.print(
        f"  unhelpful removed:  {report.unhelpful_removed} "
        f"({report.unhelpful_tokens_removed:,} tokens)"
    )
    console.print(
        f"  unjudged removed:   {report.unjudged_removed} "
        f"({report.unjudged_tokens_removed:,} tokens)"
    )
    console.print(f"  tokens removed:     {report.tokens_removed:,}")
    console.print(f"  kept by min_keep:   {report.kept_by_min_keep}")
    if report.evidence_exempt:
        console.print(f"  evidence state:     {escape(report.evidence_state)}")
        console.print(
            f"  exempt restored:    {report.exempt_restored_servings} "
            f"(helpful {report.exempt_restored_helpful}, "
            f"unhelpful {report.exempt_restored_unhelpful}, "
            f"unjudged {report.exempt_restored_unjudged}; "
            f"{report.exempt_restored_tokens:,} tokens)"
        )
        console.print(
            f"  newly cut by min_keep order: {report.exempt_newly_cut_servings}"
        )
    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{escape(note)}[/dim]")


def _render_class_prior_replay(report: Any) -> None:
    """Render a ClassPriorReplayReport."""
    console.print(
        f"[bold]Class-Prior Replay[/bold] (last {report.window_days} days, "
        f"n={report.attributed_packs} attributed packs)"
    )
    console.print(f"  config: [cyan]{escape(report.applied_config)}[/cyan]")
    console.print()
    console.print(f"  matched servings:   {report.matched_servings}")
    console.print(f"  helpful lost:       {report.helpful_lost}")
    console.print(f"  unhelpful removed:  {report.unhelpful_removed}")
    console.print(f"  tokens freed:       {report.tokens_freed:,}")
    if report.parent_lookups:
        console.print(
            f"  parent lookups:     {report.parent_lookups} "
            f"({report.parent_form_resolved} resolved, "
            f"{report.parent_form_unresolved} unresolved, "
            f"{report.matched_via_parent} matched via parent)"
        )

    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]{note}[/dim]")


@analyze_app.command("value")
def value(
    days: int = typer.Option(30, help="Days of history to analyze"),
    model: str | None = typer.Option(
        None, "--model", help="Consuming model for pricing (e.g. claude-opus)"
    ),
    price_per_mtok: float | None = typer.Option(
        None, "--price-per-mtok", help="Override input price, USD per 1M tokens"
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Value density of served context: what share of injected tokens got cited.

    Joins PACK_ASSEMBLED.injected_items[].estimated_tokens (the cost of
    each item placed in an agent's prompt) against
    FEEDBACK_RECORDED.helpful_item_ids (the caller's verdict), and reports
    the resulting useful-token fraction per strategy, item type, and
    intent family, plus what one cited item cost in dollars.

    This measures the PRECISION OF WHAT WAS SERVED — a value-density
    proxy. It is not benefit: it cannot say whether memory improved an
    outcome, only what share of the tokens it injected the caller went on
    to cite. Answering the benefit question needs a withhold arm; the pack
    holdout is that arm, and ``trellis analyze holdout`` reports it.

    Every ratio is reported with the number of attributed packs behind it,
    and a ratio computed from fewer than the stated minimum is refused
    rather than rounded — per axis cell as well as overall.
    """
    from trellis.retrieve.pack_value import summarize_pack_value  # noqa: PLC0415

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.value",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_pack_value(
            event_log, days=days, model=model, price_per_mtok=price_per_mtok
        )
        if _meta_record.enabled and report.attributed_packs > 0:
            _meta_record.produced_finding(
                f"pack-value-report-d{days}",
                finding_type="PackValueReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    console.print(f"[bold]Served-Context Value Density[/bold] (last {days} days)")
    if report.scan.truncated:
        console.print(f"  [yellow]window[/yellow] {report.scan.note}")
    console.print(
        f"  Coverage: {report.attributed_packs} attributed pack(s) "
        f"[dim](n for every ratio below; minimum "
        f"{report.min_attributed_packs})[/dim]"
    )
    console.print(
        f"    {report.pack_targeted_attributed}/{report.pack_targeted_feedback} "
        f"pack-targeted feedback events cited items; "
        f"{report.flat_packs}/{report.packs} packs were attributable"
    )
    console.print(
        f"    [dim]{report.feedback_rows_with_ignored_field} feedback event(s) "
        f"carried ignored_item_ids at all; {report.pack_targeted_ignored_only} "
        "cited only ignored ids and attribute nothing.[/dim]"
    )
    if report.sectioned_packs_excluded:
        console.print(
            f"    [dim]{report.sectioned_packs_excluded} sectioned pack(s) "
            "excluded — no injected_items[] (assembled before #958, or withheld).[/dim]"
        )

    console.print()
    if report.suppressed:
        console.print(
            f"  [yellow]Ratio refused[/yellow]: {report.attributed_packs} "
            f"attributed pack(s) is below the "
            f"{report.min_attributed_packs}-pack minimum."
        )
        console.print(
            f"  [dim]Raw counts: {report.helpful_tokens:,} cited-helpful of "
            f"{report.injected_tokens:,} injected tokens; "
            f"{report.ignored_tokens:,} named ignored.[/dim]"
        )
    else:
        frac = report.useful_token_fraction or 0.0
        style = "green" if frac >= _RATE_YELLOW else "yellow"
        console.print(
            f"  [bold]useful-token fraction: "
            f"[{style}]{frac:.1%}[/{style}][/bold] "
            f"({report.helpful_tokens:,} of {report.injected_tokens:,} "
            f"injected tokens were cited helpful, n={report.attributed_packs})"
        )
        console.print(
            f"    cited unhelpful: {report.unhelpful_token_fraction or 0.0:.1%}"
            f"   no verdict: {report.unjudged_token_fraction or 0.0:.1%}"
        )
        console.print(
            f"    of the no-verdict tokens, named ignored: "
            f"{report.ignored_token_fraction or 0.0:.1%} of injected "
            f"({report.ignored_tokens:,} tokens; read and not used, not a "
            "verdict of noise)"
        )
        _print_value_bounds(report, lower=frac)
        if report.dollars_per_cited_item is not None:
            console.print(
                f"  [bold]${report.dollars_per_cited_item:,.5f} per cited "
                f"item[/bold] "
                f"[dim](${report.injected_dollars:,.4f} across "
                f"{report.distinct_helpful_items} cited items, at "
                f"${report.price_per_mtok:g}/Mtok {escape(report.model)}, "
                f"{report.price_source})[/dim]"
            )

    for title, cells in (
        ("Strategy", report.by_strategy),
        ("Item type", report.by_item_type),
        ("Item namespace", report.by_item_namespace),
        ("Intent family", report.by_intent_family),
    ):
        _print_value_axis(title, cells, minimum=report.min_attributed_packs)
    _print_graph_selection_axis(
        report.by_graph_selection, minimum=report.min_attributed_packs
    )
    _print_graph_selection_axis(
        report.by_graph_seed_namespace,
        minimum=report.min_attributed_packs,
        title="Citations per serving by graph seed namespace",
        key_column="graph_seed_namespace",
    )
    if report.graph_seed_namespaces_fallback_packs:
        console.print(
            f"  [yellow]{report.graph_seed_namespaces_fallback_packs} pack(s) "
            "were built with the default graph seed namespaces because "
            "TRELLIS_GRAPH_SEED_NAMESPACES was unusable "
            "(graph_seed_namespaces_state: invalid_fallback_default)[/yellow]"
        )
    _print_tier_axis(report.by_tier, minimum=report.min_attributed_packs)
    _print_implicit_block(report.implicit)

    console.print()
    console.print(
        f"  Response-token attribution: "
        f"{escape(str(report.response_events_with_pack_id))}/{report.response_events} "
        f"TOKEN_TRACKED events carry a pack_id "
        f"({report.response_pack_id_coverage:.0%}); "
        f"{report.attributed_packs_with_response_tokens} attributed pack(s) "
        "priced by rendered response"
    )
    if report.response_dollars_per_cited_item is not None:
        console.print(
            f"    ${report.response_dollars_per_cited_item:,.5f} per cited item "
            "measured on rendered response tokens"
        )

    for note in report.notes:
        console.print(f"  [dim]note: {note}[/dim]")


@analyze_app.command("judged-outcomes")
def judged_outcomes(
    days: int = typer.Option(30, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan per event type. Raise it when the report says "
            "TRUNCATED; the newest events are kept and rates use the window "
            "the evidence actually covers."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """What followed each judged memory operation: served, graded, cited.

    Joins MEMORY_OP_JUDGED.subject_ref.ref_id to the packs that later served
    that memory (PACK_ASSEMBLED.injected_items[], where a document subject
    also matches its own chunks) and to the verdicts graders gave those packs
    (FEEDBACK_RECORDED), per op_type x decision.

    The Phase 1 gate reads graded rows per 30 days, where graded means joined
    to an outcome rather than merely emitted. It is decided on rows cited
    after their judgment, and every looser reading is printed beside it.
    Read-only.
    """
    from trellis.learning.judged_outcomes import (  # noqa: PLC0415
        summarize_judged_outcomes,
    )

    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.judged_outcomes",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_judged_outcomes(event_log, days=days, limit=limit)
        if _meta_record.enabled and report.totals.judged > 0:
            _meta_record.produced_finding(
                f"judged-outcomes-report-d{days}",
                finding_type="JudgedOutcomesReport",
            )

    if output_format == "json":
        emit_json(report.model_dump())
        return

    console.print(f"[bold]Judged-Operation Outcomes[/bold] (last {days} days)")
    if report.scan.truncated:
        console.print(
            f"  [yellow]window[/yellow] evidence covers "
            f"{report.effective_window_days:g} of {days} days"
        )
    totals = report.totals
    console.print(
        f"  {totals.judged} judged row(s) over {totals.distinct_subjects} "
        f"subject(s); {report.flat_packs}/{report.packs} packs attributable, "
        f"{report.attributed_packs} graded per item"
    )
    if not totals.judged:
        console.print("  [dim]No judged memory operations in the window.[/dim]")

    per_30d = "n/a" if report.gate_number is None else f"{report.gate_number:g}"
    style = "green" if report.gate_verdict == "passes" else "yellow"
    console.print()
    console.print(
        f"  [bold]Phase 1 gate: [{style}]{escape(report.gate_verdict)}"
        f"[/{style}][/bold] — {per_30d} {escape(report.gate_reading)} per 30 "
        f"days against > {report.gate_threshold}"
    )
    for reading in report.gate_readings[1:]:
        rate = "n/a" if reading.per_30d is None else f"{reading.per_30d:g}"
        mark = "passes" if reading.passes else "below"
        console.print(
            f"    [dim]{escape(reading.reading)}: {reading.count} "
            f"({rate}/30d, {mark})[/dim]"
        )

    for title, cells in (("By op type", report.by_op_type), ("By cell", report.cells)):
        if not cells:
            continue
        console.print()
        console.print(f"  [bold]{title}[/bold]")
        for cell in cells:
            label = (
                cell.op_type
                if cell.decision == "(all)"
                else f"{cell.op_type} / {cell.decision}"
            )
            console.print(
                f"    {escape(label)}: judged {cell.judged}, "
                f"never served {cell.never_served}, "
                f"served {cell.served}, graded {cell.graded}, "
                f"cited helpful {cell.cited_helpful}, "
                f"cited unhelpful {cell.cited_unhelpful}"
                + (f", unservable {cell.unservable}" if cell.unservable else "")
                + (
                    f", named ignored {cell.named_ignored}"
                    if cell.named_ignored
                    else ""
                )
            )

    if report.stray_citations:
        console.print()
        console.print(
            f"  {report.stray_citations} citation(s) named an id their pack "
            f"never served; {report.stray_citations_matching_judged} would "
            "have matched a judged subject"
        )

    for note in report.notes:
        console.print(f"  [dim]note: {escape(note)}[/dim]")


@analyze_app.command("memory-yield")
def memory_yield(
    days: int = typer.Option(30, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help="Max events to scan per event type; truncation is reported.",
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
    capture_breakdown: bool = typer.Option(
        False,
        "--capture-breakdown",
        help=(
            "Add a block splitting worker:session-capture documents by session "
            "kind (subagent / top-level) and near-duplication, with the cross."
        ),
    ),
    capture_threshold: float = typer.Option(
        DEFAULT_CAPTURE_THRESHOLD,
        "--capture-threshold",
        help="Cosine floor of the breakdown's near-duplicate predicate.",
    ),
    capture_max_docs: int = typer.Option(
        DEFAULT_CAPTURE_MAX_DOCS,
        "--capture-max-docs",
        help="Most capture documents probed for duplication, newest first.",
    ),
) -> None:
    """Per creation path: documents created, served, graded, never served.

    Joins document-store rows created in the window to their earliest
    creation event (MEMORY_STORED or a successful creating MUTATION_EXECUTED,
    read for requested_by), to the packs that served them or their chunks
    (PACK_ASSEMBLED.injected_items[], per (pack_id, item_id)), and to the
    per-item verdicts graders gave those packs (FEEDBACK_RECORDED).
    A separate trace block counts traces recorded in the window, credited
    through the two forms whose id names the trace (its trace-summary:
    document and its trace: Activity node), broken down by outcome.status.
    Held-out packs are dropped and counted. With --capture-breakdown, a
    further block splits the worker:session-capture documents by session kind
    (metadata.subagent, else an agent- session id) and by whether the
    near-duplicates embedding predicate pairs them with another capture
    document in the window (vector store read only), plus the cross.
    Read-only.
    """
    from trellis.analyze.memory_yield import summarize_memory_yield  # noqa: PLC0415

    _check_capture_options(capture_threshold, capture_max_docs)
    document_store = get_document_store()
    event_log = get_event_log()
    trace_store = get_trace_store()
    vector_store = _get_registry().knowledge.vector_store if capture_breakdown else None
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.memory_yield",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_memory_yield(
            document_store,
            event_log,
            trace_store=trace_store,
            days=days,
            limit=limit,
            capture_breakdown=capture_breakdown,
            vector_store=vector_store,
            capture_threshold=capture_threshold,
            capture_max_docs=capture_max_docs,
        )
        if _meta_record.enabled and report.totals.created > 0:
            _meta_record.produced_finding(
                f"memory-yield-report-d{days}",
                finding_type="MemoryYieldReport",
            )

    if output_format == "json":
        emit_json(report.dump())
        return

    console.print(f"[bold]Memory Yield by Creation Path[/bold] (last {days} days)")
    if report.scan.truncated:
        console.print(f"  [yellow]window[/yellow] {escape(report.scan.note or '')}")
    if not report.totals.created:
        console.print("  [dim]No documents created in the window.[/dim]")
    for row in [*report.paths, report.totals]:
        console.print(
            f"  {escape(row.path)} [dim]({escape(row.basis)})[/dim]: "
            f"created {row.created}, served {row.served} "
            f"({row.servings} servings), helpful {row.graded_helpful}, "
            f"unhelpful {row.graded_unhelpful}, mixed {row.mixed}, "
            f"served ungraded {row.served_ungraded}, "
            f"never served {row.never_served}; tokens served "
            f"{row.tokens_served:g}, helpful {row.tokens_helpful:g}; "
            f"ignored {row.graded_ignored} ({row.ignored_servings} servings, "
            f"{row.served_ungraded_ignored} of the ungraded)"
        )
    lim = report.limits
    console.print()
    console.print(
        f"  [dim]{lim.holdout_packs_dropped} held-out pack(s) and "
        f"{lim.holdout_feedback_dropped} feedback event(s) on them dropped; "
        f"{escape(str(lim.feedback_without_item_ids))} of "
        f"{lim.feedback_events} feedback "
        f"event(s) named no item; {lim.unattributed_servings} serving(s) of "
        f"items not created in the window; {lim.stray_citations} stray "
        f"citation(s). {lim.feedback_with_ignored_field} feedback event(s) "
        f"carried ignored_item_ids at all; {lim.ignored_stray_citations} "
        "ignored id(s) not served by their pack.[/dim]"
    )
    for statement in lim.statements:
        console.print(f"  [dim]note: {escape(statement)}[/dim]")
    if report.traces is not None:
        _print_trace_yield(report.traces)
    if report.capture_breakdown is not None:
        _print_capture_breakdown(report.capture_breakdown)


def _check_capture_options(threshold: float, max_docs: int) -> None:
    """Reject a capture threshold or bound the predicate cannot use, as usage."""
    if not (math.isfinite(threshold) and 0.0 < threshold <= 1.0):
        msg = f"must be finite, greater than 0 and at most 1, got {threshold}"
        raise typer.BadParameter(msg, param_hint="--capture-threshold")
    if max_docs < 1:
        msg = f"must be at least 1, got {max_docs}"
        raise typer.BadParameter(msg, param_hint="--capture-max-docs")


def _print_capture_breakdown(block: CaptureBreakdown) -> None:
    """The memory-yield capture block: counts and fixed labels only."""
    console.print()
    console.print(
        f"[bold]Session-capture breakdown[/bold] ({escape(block.path)}; a second view)"
    )
    basis = ", ".join(
        f"{escape(name)} {count}" for name, count in block.session_kind_basis.items()
    )
    for title, rows in (
        ("by session kind", block.by_session_kind),
        ("by duplication", block.by_duplication),
    ):
        console.print(f"  [bold]{title}[/bold]")
        for row in [*rows, block.totals]:
            console.print(
                f"    {escape(row.group)}: created {row.created}, served "
                f"{row.served} ({row.servings} servings), helpful "
                f"{row.graded_helpful} ({row.helpful_servings} servings), "
                f"unhelpful {row.graded_unhelpful} ({row.unhelpful_servings} "
                f"servings), mixed {row.mixed}, never served {row.never_served}; "
                f"tokens served {row.tokens_served:g}; ignored "
                f"{row.graded_ignored} ({row.ignored_servings} servings)"
            )
    console.print("  [bold]cross[/bold]")
    for cell in block.cross:
        console.print(
            f"    {escape(cell.session_kind)} x {escape(cell.duplication)}: "
            f"created {cell.created}, served {cell.served}, helpful servings "
            f"{cell.helpful_servings}, unhelpful servings {cell.unhelpful_servings}, "
            f"ignored servings {cell.ignored_servings}"
        )
    dup = block.duplication
    console.print(
        f"  [dim]session kind read from: {basis or 'none'}. Duplication: cosine "
        f">= {dup.threshold:g}, top-{dup.neighbors} probes; {dup.probed} of "
        f"{dup.population} probed ({dup.over_bound} over --capture-max-docs "
        f"{dup.max_docs}), {dup.embedded} embedded, {dup.no_embedding} without "
        f"an embedding, {dup.neighbor_queries_failed} failed probe(s), "
        f"{dup.probes_saturated} saturated probe(s); {dup.pairs} "
        f"pair(s) ({dup.pairs_same_session} same session, "
        f"{dup.pairs_cross_session} cross session, {dup.pairs_unknown_session} "
        f"unknown); {dup.clusters} cluster(s), largest {dup.largest_cluster}: "
        f"{dup.clusters_same_session} same session "
        f"({dup.members_in_same_session_clusters} members), "
        f"{dup.clusters_cross_session} cross session "
        f"({dup.members_in_cross_session_clusters} members), "
        f"{dup.clusters_unknown_session} unknown "
        f"({dup.members_in_unknown_session_clusters} members).[/dim]"
    )
    if dup.no_vector_store:
        console.print("  [yellow]no vector store[/yellow]: every document unchecked")
    for statement in block.limits:
        console.print(f"  [dim]note: {escape(statement)}[/dim]")


def _print_trace_yield(traces: TraceYield) -> None:
    """The memory-yield trace block: counts and fixed labels only."""
    console.print()
    console.print("[bold]Traces recorded in the window[/bold] (a second view)")
    if traces.truncated:
        console.print(
            f"  [yellow]truncated[/yellow] newest {traces.scan_limit} trace(s) "
            "counted; raise --limit to see the rest"
        )
    for row in [*traces.by_outcome, traces.totals]:
        console.print(
            f"  {escape(row.outcome)}: recorded {row.recorded}, served "
            f"{row.served} ({row.servings} servings), helpful "
            f"{row.graded_helpful}, unhelpful {row.graded_unhelpful}, mixed "
            f"{row.mixed}, served ungraded {row.served_ungraded}, never served "
            f"{row.never_served}; ignored {row.graded_ignored} "
            f"({row.ignored_servings} servings)"
        )
    forms = ", ".join(
        f"{escape(form)} {count}" for form, count in traces.servings_by_form.items()
    )
    console.print(
        f"  [dim]servings by form: {forms or 'none'}; "
        f"{traces.servings_counted_as_documents} of them are summary documents "
        "already counted in the rows above, so do not add the two.[/dim]"
    )


@analyze_app.command("unanswered-intents")
def unanswered_intents(
    days: int = typer.Option(30, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help="Max events to scan per event type; truncation is reported.",
    ),
    top: int = typer.Option(20, "--top", help="Most groups to list."),
    min_unanswered: int = typer.Option(
        2,
        "--min-unanswered",
        help="Hide groups with fewer unanswered packs; the count is reported.",
    ),
    examples: int = typer.Option(
        3, "--examples", help="Unanswered pack ids listed per group."
    ),
    redact_intents: bool = typer.Option(
        False,
        "--redact-intents",
        help="Replace each intent with a short stable digest.",
    ),
    group_by: str = typer.Option(
        "intent",
        "--group-by",
        help=(
            "Grouping key: intent (normalised request text, the default), "
            "domain (the pack's recorded domain) or family (the deterministic "
            "intent-family rules, as in analyze intent-families)."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Requests whose packs keep being graded unhelpful.

    Joins each PACK_ASSEMBLED to the FEEDBACK_RECORDED rows naming it (both
    feedback families), takes the latest verdict, and groups packs by their
    intent text normalised for case, whitespace and punctuation, or with
    ``--group-by`` by the pack's domain or its deterministic intent family
    (each such group also counts its distinct intents). A pack is
    unanswered when graded below SUCCESS_RATING_THRESHOLD; ungraded packs are
    not. Held-out packs are dropped and counted. Read-only. An unknown
    ``--group-by`` exits EXIT_VALIDATION on every ``--format``.
    """
    from trellis.analyze.unanswered_intents import (  # noqa: PLC0415
        GROUP_BY_CHOICES,
        GROUP_BY_FAMILY,
        GROUP_BY_INTENT,
        summarize_unanswered_intents,
    )
    from trellis.learning.intent_families import load_rule_set  # noqa: PLC0415

    if group_by not in GROUP_BY_CHOICES:
        message = f"--group-by must be one of {', '.join(GROUP_BY_CHOICES)}"
        if output_format == "json":
            emit_json({"status": "error", "message": message})
        else:
            console.print(f"[red]{escape(message)}[/red]", soft_wrap=True)
        raise typer.Exit(code=EXIT_VALIDATION)

    # The same loader `analyze intent-families` uses; read only when needed,
    # so a malformed block cannot change the other modes.
    rule_set = (
        load_rule_set(_get_registry().retrieval_config)
        if group_by == GROUP_BY_FAMILY
        else None
    )
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.unanswered_intents",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_unanswered_intents(
            event_log,
            days=days,
            limit=limit,
            min_unanswered=min_unanswered,
            top=top,
            examples=examples,
            redact_intents=redact_intents,
            group_by=group_by,
            rule_set=rule_set,
        )
        if _meta_record.enabled and report.totals.unanswered > 0:
            _meta_record.produced_finding(
                f"unanswered-intents-report-d{days}",
                finding_type="UnansweredIntentsReport",
            )

    if output_format == "json":
        emit_json(report.model_dump())
        return

    totals = report.totals
    grouped = "" if group_by == GROUP_BY_INTENT else f", grouped by {group_by}"
    console.print(f"[bold]Unanswered Intents[/bold] (last {days} days{grouped})")
    if report.scan.truncated:
        console.print(f"  [yellow]window[/yellow] {escape(report.scan.note or '')}")
    console.print(
        f"  {totals.packs} pack(s) in {totals.groups} group(s): graded "
        f"{totals.graded}, unanswered {totals.unanswered} (helpful cited "
        f"{totals.unanswered_helpful_cited}, "
        f"{totals.unanswered_helpful_cited_single} of them one id; none helpful "
        f"{totals.unanswered_none_helpful}, empty {totals.unanswered_empty}), "
        f"answered {totals.answered}, ungraded {totals.ungraded}"
    )
    if not report.groups:
        console.print("  [dim]No group meets the thresholds.[/dim]")
    for group in report.groups:
        mean = "n/a" if group.mean_rating is None else f"{group.mean_rating:.2f}"
        # The label is user text: printed verbatim, never read as markup.
        console.print(f"  {group.label}", markup=False, highlight=False)
        console.print(
            f"    unanswered {group.unanswered} of {group.graded} graded "
            f"({group.packs} pack(s)): helpful cited "
            f"{group.unanswered_helpful_cited} "
            f"({group.unanswered_helpful_cited_single} one id), "
            f"none helpful {group.unanswered_none_helpful}, "
            f"empty {group.unanswered_empty}; "
            f"named unhelpful {group.unanswered_named_unhelpful}, "
            f"none named unhelpful {group.unanswered_not_named_unhelpful}; "
            f"named ignored {group.unanswered_named_ignored}, "
            f"none named ignored {group.unanswered_not_named_ignored}; "
            f"mean rating {mean}; seen {escape(group.first_seen or '?')} to "
            f"{escape(group.last_seen or '?')}"
        )
        console.print(
            f"    domains {escape(', '.join(group.domains) or '(none)')}; "
            f"examples {escape(', '.join(group.example_pack_ids))}"
        )
        if group.distinct_intents is not None:
            console.print(f"    {group.distinct_intents} distinct intent(s)")
    lim = report.limits
    console.print()
    console.print(
        f"  [dim]{lim.groups_hidden_below_min} group(s) below --min-unanswered "
        f"{min_unanswered} hidden; {lim.groups_beyond_top} beyond --top; "
        f"{lim.holdout_packs_dropped} held-out pack(s) and "
        f"{lim.holdout_feedback_dropped} feedback event(s) on them dropped; "
        f"{lim.ungraded_packs} ungraded pack(s); {lim.packs_without_intent} "
        f"pack(s) with no intent; {lim.feedback_outside_scan} feedback event(s) "
        f"naming a pack outside the scan; {lim.feedback_without_pack} naming no "
        f"pack; {lim.packs_with_conflicting_verdicts} of "
        f"{lim.packs_with_multiple_verdicts} multiply graded pack(s) "
        f"conflict; {lim.answered_without_helpful} answered pack(s) with no "
        f"served item named helpful; {lim.decided_success_contradicts_rating} "
        "deciding row(s) whose success contradicts their rating; "
        f"{lim.feedback_with_ignored_field} feedback event(s) carried "
        "ignored_item_ids at all.[/dim]"
    )
    for statement in lim.statements:
        console.print(f"  [dim]note: {escape(statement)}[/dim]")


def _parse_window_end(value: str | None) -> datetime | None:
    """``--until`` as an aware UTC datetime; a naive value is read as UTC."""
    from trellis.analyze.holdout import HoldoutAnalysisError  # noqa: PLC0415

    if value is None:
        return None
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError as exc:
        message = f"--until must be an ISO-8601 date or time, got {value!r}."
        raise HoldoutAnalysisError(message) from exc
    return parsed if parsed.tzinfo is not None else parsed.replace(tzinfo=UTC)


def _num(value: float | None, spec: str = ".3g") -> str:
    return "n/a" if value is None else format(value, spec)


def _fig(value: float | None, reason: str | None, spec: str = ".3g") -> str:
    """A figure, or why the evidence cannot give it."""
    if value is not None:
        return format(value, spec)
    return "n/a" if reason is None else f"not measurable: {escape(reason)}"


def _per_30_days(value: float | None, reason: str | None) -> str:
    if value is not None:
        return f"{_num(value)} per 30 days"
    return f"per 30 days {_fig(None, reason)}"


def _render_horizons(horizons: Sequence[HoldoutHorizon], mean_label: str) -> None:
    for h in horizons:
        if h.n is None:
            console.print(f"      {h.days} days: {_fig(None, h.not_measurable)}")
            continue
        line = (
            f"      {h.days} days: N {_num(h.n, '.4g')}, MDE "
            f"{_fig(h.mde, h.not_measurable)}"
        )
        if h.ratio is not None:
            line += f" (x{h.ratio:.3g})"
        elif h.share_of_mean is not None:
            line += f" ({h.share_of_mean:.0%} of {mean_label})"
        console.print(line)


def _render_holdout_sessions(report: HoldoutReport) -> None:
    s = report.descriptive.sessions
    why = s.not_measurable.get
    reaching = _per_30_days(
        s.reaching_retrieval_per_30d, why("reaching_retrieval_per_30d")
    )
    eligible = _per_30_days(s.eligible_per_30d, why("eligible_per_30d"))
    analysed = _per_30_days(s.analysed_per_30d, why("analysed_per_30d"))
    console.print(
        f"    main sessions {s.rolled_up} rolled up ({s.not_finished} not finished "
        f"and {s.without_main_join} without a main join left out): reaching a "
        f"retrieval {s.reaching_retrieval} ({reaching}), with a non-empty pack "
        f"{s.eligible} ({eligible}), analysed {s.analysed} ({analysed})"
    )
    console.print(
        f"    main-session outcome SD {_fig(s.outcome_sd, why('outcome_sd'))} "
        "(cut-offs included)"
    )
    console.print(
        "    main-session MDE (same formula, plain SD, N = analysed main sessions "
        "per 30 days x days / 30):"
    )
    _render_horizons(s.mde_by_horizon, "the session mean")
    console.print(f"    [dim]{escape(s.note)}[/dim]")


def _render_holdout_descriptive(report: HoldoutReport) -> None:
    d = report.descriptive
    why = d.not_measurable.get
    console.print()
    console.print(f"  [bold]{escape('Descriptive (the [R] re-measure)')}[/bold]")
    console.print(
        f"    eligible tasks {d.eligible_tasks} "
        f"({_per_30_days(d.eligible_per_30d, why('eligible_per_30d'))}); analysed "
        f"{d.analysed_tasks} "
        f"({_per_30_days(d.analysed_per_30d, why('analysed_per_30d'))})"
    )
    across = (
        f" across {d.parents} parent sessions"
        if d.between_parent_share is not None
        else ""
    )
    console.print(
        "    outcome SD within parent "
        f"{_fig(d.outcome_sd_within_parent, why('outcome_sd_within_parent'))} "
        f"(overall {_fig(d.outcome_sd_total, why('outcome_sd_total'))}); "
        "between-parent share of variance (bias-adjusted: epsilon-squared, "
        f"floored at 0) {_fig(d.between_parent_share, why('between_parent_share'))}"
        f"{across}"
    )
    console.print(
        "    top parent's share of eligible tasks "
        f"{_fig(d.top_parent_share, why('top_parent_share'))} (both arms, cut-offs "
        "included)"
    )
    console.print(
        f"    packs per task {_fig(d.packs_per_task, why('packs_per_task'))}; "
        f"{d.tasks_with_several_packs} tasks with several packs; "
        f"{d.tasks_with_both_arms} with calls in both arms"
    )
    shares = d.cut_off_share_by_arm
    console.print(
        f"    cut-off share {_fig(d.cut_off_share, why('cut_off_share'))} (served "
        f"{_fig(shares.served, why('cut_off_share_by_arm.served'))}, withheld "
        f"{_fig(shares.withheld, why('cut_off_share_by_arm.withheld'))}); PR base "
        f"rate (served arm) {_fig(d.pr_base_rate_served, why('pr_base_rate_served'))}"
        f", mean PRs created (both arms) "
        f"{_fig(d.prs_created_mean, why('prs_created_mean'))}"
    )
    console.print(
        f"    served / withheld: eligible {d.eligible_by_arm.served} / "
        f"{d.eligible_by_arm.withheld}, cut-offs {d.cut_offs_by_arm.served} / "
        f"{d.cut_offs_by_arm.withheld}, analysed {d.analysed_by_arm.served} / "
        f"{d.analysed_by_arm.withheld}"
    )
    console.print(f"    post-hoc share {_fig(d.post_hoc_share, why('post_hoc_share'))}")
    for check in d.arm_ratio:
        console.print(
            f"    arm ratio, {escape(check.population)}: {check.withheld} of "
            f"{check.n} withheld against {check.expected_share:g}, binomial p "
            f"{_num(check.p_value, '.4g')}"
        )
    console.print(
        f"    task MDE ({report.power.target_power:.0%} power, alpha "
        f"{report.inference.alpha:g} two-sided, "
        f"{d.mde_withheld_share:g} withheld share, within-parent SD, "
        "N = analysed tasks per 30 days x days / 30):"
    )
    _render_horizons(d.mde_by_horizon, "the served mean")
    console.print(
        "    N for a 10% effect (x0.9 on a log1p outcome, 10% of the served mean "
        f"otherwise): {_fig(d.n_for_10pct_effect, why('n_for_10pct_effect'), ',')}"
    )
    _render_holdout_sessions(report)


_ADJUSTMENT_LABELS = {
    "brief_length": "brief-length (pre-registered)",
    "brief_length_and_agent_type": "brief-length and agent type (pre-registered)",
}


def _secondary_line(label: str, inference: HoldoutSecondaryInference) -> str:
    """One secondary test on a line: difference, interval and p."""
    return (
        f"    {label}: served minus withheld {_num(inference.difference)}, 95% CI "
        f"{_num(inference.ci_low)} to {_num(inference.ci_high)}, "
        f"two-sided p {_num(inference.p_value, '.4g')}"
    )


def _render_holdout_secondary(report: HoldoutReport) -> None:
    """The covariate-adjusted fits, each on a few lines, marked as not decisive."""
    for adjustment in report.covariate_adjusted.adjustments:
        label = _ADJUSTMENT_LABELS.get(adjustment.name, adjustment.name)
        inference = adjustment.inference
        unadjusted = adjustment.unadjusted_same_subset
        caveat = " (CI ignores coefficient uncertainty)" if inference else ""
        console.print()
        console.print(
            f"  [bold]Secondary (covariate-adjusted, not decisive)[/bold]: "
            f"{escape(label)}{caveat}"
        )
        if inference is None:
            console.print(f"    not measurable: {escape(adjustment.reason or '')}")
        elif inference.p_value is not None:
            console.print(_secondary_line("adjusted", inference))
        if unadjusted is not None and unadjusted.p_value is not None:
            console.print(_secondary_line("unadjusted, same tasks", unadjusted))
        # A refused fit still says how many tasks it had, which is often why
        # it was refused. Only its R2 may be absent: the fit is refused for
        # too few tasks or no two-arm stratum before the R2 is computed.
        balance = (
            f"; arm balance R2 {_num(adjustment.arm_balance_r2, '.2f')}"
            if adjustment.arm_balance_r2 is not None
            else ""
        )
        console.print(
            f"    {adjustment.n_used} tasks used, "
            f"{adjustment.n_missing_covariate} missing a covariate{balance}"
        )


def _render_holdout_inference(report: HoldoutReport) -> None:
    inference = report.inference
    console.print()
    console.print(f"  [bold]Inference: {escape(inference.verdict)}[/bold]")
    _render_settled_window(report.settled_window)
    console.print(
        f"    mean served {_num(inference.mean_served)}, withheld "
        f"{_num(inference.mean_withheld)}"
    )
    if inference.p_value is not None:
        console.print(
            f"    served minus withheld {_num(inference.difference)}, 95% CI "
            f"{_num(inference.ci_low)} to {_num(inference.ci_high)} from "
            f"{inference.bootstraps:,} stratified bootstraps"
        )
        console.print(
            f"    two-sided p {_num(inference.p_value, '.4g')} from "
            f"{inference.permutations:,} within-stratum permutations"
        )
    console.print(
        f"    strata (parent session x ISO week) {inference.strata}: "
        f"{inference.strata_both_arms} with both arms, {inference.strata_one_arm} "
        f"with one arm, whose {inference.tasks_in_one_arm_strata} tasks carry "
        "zero weight"
    )
    if inference.top_stratum_weight_share is not None:
        console.print(
            "    heaviest stratum holds "
            f"{inference.top_stratum_weight_share:.1%} of the estimator's weight"
        )
    _render_holdout_secondary(report)
    power = report.power
    console.print()
    console.print(f"  [bold]Power[/bold] ({escape(power.status)})")
    console.print(
        f"    planned: MDE {power.planned_mde:g} at N {power.planned_n} for "
        f"{power.target_power:.0%} power"
    )
    console.print(
        f"    achieved: N {power.realised_n}, SD within parent "
        f"{_num(power.realised_sd)}; power at the planned MDE "
        f"{_num(power.power_at_planned_mde)}; MDE at {power.target_power:.0%} "
        f"power {_num(power.mde_at_target_power)} ({power.sims} simulated "
        f"experiments of {power.sim_permutations} permutations, withheld share "
        f"{power.withheld_share:g})"
    )


def _guardrail_arm(arm: HoldoutGuardrailArm, reads: str) -> str:
    """One arm's guardrail value with its n and any tasks lacking the field."""
    detail = f"n {arm.n}"
    if arm.value is not None and arm.missing:
        detail += f", {arm.missing} without {escape(reads)}"
    return f"{_fig(arm.value, arm.not_measurable)} ({detail})"


def _render_settled_window(settled: HoldoutSettledWindow) -> None:
    """The settled-window line of a read that was computed.

    A read whose window is not settled is refused and never reaches here.
    """
    if not settled.checked:
        console.print(
            "    window not checked: no --until was given, so whether the "
            "capture sweeps have settled is not known"
        )
        return
    console.print("    window settled: the capture sweeps have run past the window end")


def _render_holdout_refusal(refusal: HoldoutRefusal) -> None:
    """The refusal of a read whose window is not settled: no figure, no count."""
    rate = "none" if refusal.rate is None else f"{refusal.rate:g}"
    cut_offs = "kept (ITT)" if refusal.itt else "excluded"
    console.print(
        f"[bold]Pack Holdout[/bold] (rate {rate}, outcome "
        f"{escape(refusal.outcome)}, cut-offs {cut_offs})"
    )
    console.print(
        f"  window {escape(refusal.since)} to {escape(refusal.until)} "
        f"({refusal.window_days} days)"
    )
    settled = refusal.settled_window
    console.print()
    console.print(
        "  [bold]INCOMPLETE READ: window not settled.[/bold] "
        f"{escape(settled.reason or '')}"
    )
    if settled.needs_sweep_after:
        console.print(
            "    re-run once a completed sweep has reached "
            f"{escape(settled.needs_sweep_after)} (latest sweep "
            f"{escape(settled.latest_sweep or 'none')})"
        )
    for note in refusal.notes:
        console.print(f"  [dim]note: {escape(note)}[/dim]")


def _render_holdout_by_commit(report: HoldoutReport) -> None:
    """The per-build table of the analysed tasks, descriptive only."""
    from trellis.analyze.holdout import OTHER_BUILD  # noqa: PLC0415

    table = report.by_commit
    if table is None:
        return
    console.print()
    console.print(
        "  [bold]By serving build[/bold] (descriptive, non-decisive, no inference)"
    )
    width = max([len("build"), *(len(row.build) for row in table.rows)])
    if not table.rows:
        console.print("    no analysed task")
    else:
        console.print(
            f"    {'build'.ljust(width)}  {'first':10}  {'last':10}  "
            f"{'served n/mean':13}  {'withheld n/mean':15}  served - withheld"
        )
    for row in table.rows:
        served = f"{row.served.n} / {_num(row.served.outcome_mean)}"
        withheld = f"{row.withheld.n} / {_num(row.withheld.outcome_mean)}"
        console.print(
            f"    {escape(row.build.ljust(width))}  {escape(row.first_seen[:10])}  "
            f"{escape(row.last_seen[:10])}  {served:13}  {withheld:15}  "
            f"{_num(row.difference)}"
        )
    console.print(
        f"    {table.units_spanning_builds} task(s) span builds, each counted "
        "under its first pack's build"
    )
    if table.pooled_builds:
        console.print(
            f"    {table.pooled_builds} build(s) with fewer than "
            f"{table.pool_threshold} withheld tasks are pooled in "
            f"'{escape(OTHER_BUILD)}'"
        )
    console.print(f"    [dim]{escape(table.note)}[/dim]")


def _render_parent_figure(label: str, figure: HoldoutParentSubset) -> None:
    value = _num(figure.difference) if figure.reason is None else escape(figure.reason)
    console.print(
        f"    {label}: served {figure.n.served}, withheld {figure.n.withheld}, "
        f"served - withheld {value}"
    )


def _render_holdout_parent_concentration(report: HoldoutReport) -> None:
    """The declared parent-concentration sensitivity: counts and differences."""
    block = report.parent_concentration
    console.print()
    console.print(
        "  [bold]Parent concentration[/bold] (descriptive, non-decisive, no inference)"
    )
    _render_parent_figure("top parent", block.top_parent)
    _render_parent_figure("other parents", block.other_parents)
    mean = block.equal_parent_weight
    value = _num(mean.mean_difference) if mean.reason is None else escape(mean.reason)
    console.print(
        f"    each parent weighted equally: served {mean.n.served}, withheld "
        f"{mean.n.withheld}, mean served - withheld {value} over "
        f"{mean.parents_both_arms} parent(s) with both arms; "
        f"{mean.parents_one_arm} with one arm left out"
    )
    console.print(f"    [dim]{escape(block.note)}[/dim]")


def _render_holdout_guardrails(report: HoldoutReport) -> None:
    block = report.guardrails
    status = "" if block.status == "ok" else f": {escape(block.status)}"
    console.print()
    console.print(
        "  [bold]Guardrails[/bold] (reported, never decisive: no p-value, no "
        f"verdict){status}"
    )
    for guardrail in block.measures:
        line = (
            f"    {escape(guardrail.label)} ({escape(guardrail.task_set)}): served "
            f"{_guardrail_arm(guardrail.served, guardrail.reads)}"
        )
        if guardrail.withheld is not None:
            line += f", withheld {_guardrail_arm(guardrail.withheld, guardrail.reads)}"
        console.print(line)
    console.print(f"    [dim]{escape(block.note)}[/dim]")


def _render_holdout_title(
    report: HoldoutReport | HoldoutOperationalReport, qualifiers: str
) -> None:
    """The title and windows both modes open with.

    ``qualifiers`` is the markup after the rate in the title: the full report
    names its outcome and cut-off handling, the operational one neither.
    """
    rate = "none" if report.rate is None else f"{report.rate:g}"
    console.print(f"[bold]Pack Holdout[/bold] (rate {rate}, {qualifiers})")
    console.print(
        f"  window {escape(report.since)} to {escape(report.until)} "
        f"({report.window_days} days)"
    )
    console.print(
        f"  task window {escape(report.task_window_since)} to "
        f"{escape(report.until)} ({report.task_window_days:g} days)"
    )


def _render_holdout_header(report: HoldoutReport, qualifiers: str) -> None:
    """The title, window, row counts and funnel of the full report."""
    _render_holdout_title(report, qualifiers)
    if report.scan.truncated:
        console.print(
            f"  [yellow]window[/yellow] evidence covers "
            f"{report.effective_window_days:g} of {report.window_days} days"
        )
    rows = report.rows
    console.print(
        f"  PACK_ASSEMBLED rows {rows.scanned}: {rows.without_holdout_key} without "
        f"a holdout key, {rows.at_rate} at the analysed rate "
        f"({rows.withheld_at_rate} withheld)"
    )
    f = report.funnel
    console.print()
    console.print("  [bold]Funnel[/bold]")
    console.print(
        f"    {f.joins_scanned} capture joins, {f.sessions} sessions: "
        f"{f.main_sessions} main sessions, {f.no_outcome} without an outcome, "
        f"{f.no_retrieval} without a pack ({f.no_retrieval_never_called} never "
        f"retrieved, {f.no_retrieval_errored} errored, "
        f"{f.no_retrieval_unparsed} unparsed, {f.no_retrieval_empty_answer} "
        f"empty answer), {f.first_pack_not_found} first pack "
        f"not found, {f.outside_window} outside the window, "
        f"{f.first_pack_old_build} from a build without the holdout, "
        f"{f.other_rate} at another rate, {f.empty_first_pack} with an empty "
        f"first pack, {f.unfinished} unfinished, {f.pre_treatment_excluded} "
        "first retrieval after a stop hook's feedback or a commit"
    )


def _render_holdout_exclusions(
    report: HoldoutReport | HoldoutOperationalReport,
) -> None:
    console.print()
    console.print("  [bold]Exclusions[/bold]")
    for exclusion in report.exclusions:
        console.print(
            f"    {escape(exclusion.timing)} ({escape(exclusion.name)}): "
            f"{_holdout_exclusion_state(exclusion)}. {escape(exclusion.note)}"
        )


def _render_holdout(report: HoldoutReport) -> None:
    cut_offs = "kept (ITT)" if report.itt else "excluded"
    _render_holdout_header(
        report, f"outcome {escape(report.outcome)}, cut-offs {cut_offs}"
    )
    f = report.funnel
    console.print(
        f"    eligible {f.eligible} "
        f"({escape(str(f.eligible_with_unparsed_pack_ids))} with an unparsed "
        f"pack id, {f.pre_treatment_unknown} with no retrieval timing), "
        f"cut-offs excluded {f.cut_offs_excluded}, outcome "
        f"missing {f.outcome_missing}, analysed {f.analysed}"
    )
    _render_holdout_descriptive(report)
    _render_holdout_by_commit(report)
    _render_holdout_parent_concentration(report)
    _render_holdout_exclusions(report)
    _render_holdout_inference(report)
    _render_holdout_guardrails(report)
    for note in report.notes:
        console.print(f"  [dim]note: {escape(note)}[/dim]")


def _render_holdout_operational(report: HoldoutOperationalReport) -> None:
    """The operational view: counts fixed by each task's first pack, no outcome."""
    _render_holdout_title(report, "operational")
    f = report.funnel
    console.print()
    console.print(
        "  [bold]Funnel[/bold] (sub-agent joins, admitted on their first pack)"
    )
    console.print(
        f"    {f.no_outcome} without an outcome, "
        f"{f.no_retrieval} without a pack ({f.no_retrieval_never_called} never "
        f"retrieved, {f.no_retrieval_errored} errored, "
        f"{f.no_retrieval_unparsed} unparsed, {f.no_retrieval_empty_answer} "
        f"empty answer), {f.first_pack_not_found} first pack not found, "
        f"{f.first_pack_old_build} from a build without the holdout, "
        f"{f.other_rate} at another rate, {f.empty_first_pack} with an empty "
        f"first pack, {f.pre_treatment_excluded} first retrieval after a stop "
        "hook's feedback or a commit"
    )
    console.print(
        f"    eligible {f.eligible} "
        f"({f.pre_treatment_unknown} with no retrieval timing)"
    )
    d = report.descriptive
    why = d.not_measurable.get
    console.print()
    console.print("  [bold]Counts[/bold] (no outcome value read)")
    console.print(
        f"    eligible tasks {d.eligible_tasks} "
        f"({_per_30_days(d.eligible_per_30d, why('eligible_per_30d'))})"
    )
    console.print(
        "    top parent's share of eligible tasks "
        f"{_fig(d.top_parent_share, why('top_parent_share'))}"
    )
    console.print(
        f"    served / withheld eligible: {d.eligible_by_arm.served} / "
        f"{d.eligible_by_arm.withheld}"
    )
    for check in d.arm_ratio:
        console.print(
            f"    arm ratio, {escape(check.population)}: {check.withheld} of "
            f"{check.n} withheld against {check.expected_share:g}, binomial p "
            f"{_num(check.p_value, '.4g')}"
        )
    s = d.sessions
    swhy = s.not_measurable.get
    with_pack = _per_30_days(s.with_first_pack_per_30d, swhy("with_first_pack_per_30d"))
    eligible = _per_30_days(s.eligible_per_30d, swhy("eligible_per_30d"))
    console.print(
        f"    main transcripts with a first pack {s.with_first_pack} "
        f"({with_pack}), with a non-empty first pack {s.eligible} ({eligible})"
    )
    console.print(f"    [dim]{escape(s.note)}[/dim]")
    console.print()
    console.print("  [bold]Covariate coverage[/bold] (eligible tasks, no fit)")
    for item in report.covariate_coverage:
        label = _ADJUSTMENT_LABELS.get(item.name, item.name)
        console.print(
            f"    {escape(label)}: {item.n_used} tasks used, "
            f"{item.n_missing_covariate} missing a covariate"
        )
    _render_holdout_operational_by_commit(report)
    _render_holdout_exclusions(report)
    for note in report.notes:
        console.print(f"  [dim]note: {escape(note)}[/dim]")


def _render_holdout_operational_by_commit(report: HoldoutOperationalReport) -> None:
    """The per-build counts of eligible tasks."""
    table = report.by_commit
    if table is None:
        return
    console.print()
    console.print("  [bold]By serving build[/bold] (eligible task counts only)")
    width = max([len("build"), *(len(row.build) for row in table.rows)])
    if not table.rows:
        console.print("    no eligible task")
    else:
        console.print(
            f"    {'build'.ljust(width)}  {'first':10}  {'last':10}  "
            f"{'served':>6}  withheld"
        )
    for row in table.rows:
        console.print(
            f"    {escape(row.build.ljust(width))}  {escape(row.first_seen[:10])}  "
            f"{escape(row.last_seen[:10])}  {row.served:>6}  {row.withheld}"
        )
    console.print(f"    [dim]{escape(table.note)}[/dim]")


def _holdout_exclusion_state(exclusion: HoldoutExclusion) -> str:
    """``not applied``, ``applied`` or ``partially applied``, with what it removed."""
    if not exclusion.applied:
        return "not applied"
    state = "partially applied" if exclusion.unknown else "applied"
    if exclusion.excluded is not None:
        state += f", {exclusion.excluded} excluded"
    if exclusion.unknown:
        state += f", {exclusion.unknown} undecidable and kept"
    return state


def _refuse_sealed_holdout(
    sealed: HoldoutReadoutSealedError, output_format: str
) -> NoReturn:
    """Answer a sealed outcome read: the horizon and the way to the operational read.

    Nothing else rides the refusal. The exit sits below the format branch, so
    json and text exit alike.
    """
    from trellis.analyze.holdout_gate import OPERATIONAL_HINT  # noqa: PLC0415

    if output_format == "json":
        emit_json(
            {
                "status": "refused",
                "reason": "outcome_sealed",
                "horizon": sealed.horizon.isoformat(),
                "message": sealed.message,
                "hint": OPERATIONAL_HINT,
            }
        )
    else:
        console.print(f"[red]{escape(sealed.message)}[/red]", soft_wrap=True)
    raise typer.Exit(code=exit_code_for(sealed)) from sealed


@analyze_app.command("holdout")
def holdout(
    days: int = typer.Option(
        60, help="Days of history; a task belongs to the window by its first pack."
    ),
    until: str | None = typer.Option(
        None, "--until", help="Window end, ISO-8601 (default: now; naive is UTC)."
    ),
    rate: float | None = typer.Option(
        None,
        "--rate",
        help="The holdout_rate to analyse (default: the single rate present).",
    ),
    outcome: str = typer.Option(
        "log1p_turns",
        "--outcome",
        help=(
            "log1p_turns, prs_created, log1p_tokens or commits; log1p_commits "
            "and any_commit are the prereg's commit guardrails."
        ),
    ),
    itt: bool = typer.Option(
        False, "--itt", help="Keep usage-limit cut-offs (first sensitivity analysis)."
    ),
    by_commit: bool = typer.Option(
        False,
        "--by-commit",
        help=(
            "Add a table of the analysed tasks per arm and serving build, with "
            "each arm's outcome mean; no interval, no p-value, no other figure "
            "changes."
        ),
    ),
    operational: bool = typer.Option(
        False,
        "--operational",
        help=(
            "Check the experiment is running without reading its outcomes: the "
            "funnel, arm counts and ratio checks and covariate coverage. It "
            "reads the capture joins, the capture sweeps and each join's "
            "first pack, fetched by id, and does not scan the pack stream, so "
            "no later pack or pack count reaches a figure. A task is admitted "
            "on its first pack, so its counts can differ from the full "
            "report's. No outcome value is read (only whether a join has an "
            "outcome block), and no mean, estimate, CI, p-value, power, SD, "
            "guardrail or fit is computed. --outcome, --itt, --permutations, "
            "--bootstraps, --power-sims, --planned-* and --seed are validated "
            "as for the full report and change no figure; with --by-commit the "
            "table holds counts only. --limit does not apply and is refused."
        ),
    ),
    permutations: int = typer.Option(
        10_000, "--permutations", help="Within-stratum permutations for the p-value."
    ),
    bootstraps: int = typer.Option(
        4_000, "--bootstraps", help="Stratified bootstrap replicates for the 95% CI."
    ),
    power_sims: int = typer.Option(
        600, "--power-sims", help="Simulated experiments per power estimate."
    ),
    planned_mde: float = typer.Option(
        0.33, "--planned-mde", help="Planned MDE in outcome units (prereg: 0.33)."
    ),
    planned_n: int = typer.Option(
        114, "--planned-n", help="Planned analysed tasks (prereg: about 114)."
    ),
    settle_hours: float = typer.Option(
        3.0,
        "--settle-hours",
        help=(
            "Hours a completed capture sweep must follow a task's latest join "
            "before the task counts as finished."
        ),
    ),
    seed: int = typer.Option(20261004, "--seed", help="Seed for every random draw."),
    limit: int | None = typer.Option(
        None,
        "--limit",
        help=(
            "Max events to scan per event type (default "
            f"{DEFAULT_SCAN_LIMIT}). Raise it when the report says the evidence "
            "covers less than the window. Refused with --operational, which "
            "pages the joins and sweeps to completion."
        ),
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """The pack holdout experiment's pre-registered analysis. Read-only.

    One unit per finished sub-agent task whose first pack was non-empty in
    its own arm's terms; the arm is that first pack's holdout (ITT). Reports
    the descriptive [R] re-measure in every flag state, then the
    stratum-weighted difference served minus withheld (strata: parent
    session x ISO week) with a within-stratum permutation p-value, a
    stratified bootstrap CI and power at the realised N, and the
    guardrails per arm, which decide nothing. Counts and statistics only;
    writes nothing, not even a meta-trace.

    With --operational the report holds only what shows the experiment is
    running (funnel, arm counts, arm-ratio checks, coverage). It reads the
    capture joins, the capture sweeps and each join's first pack, and nothing
    else from the pack stream; the outcome-derived figures are not computed
    and no pack count is reported.

    When ``TRELLIS_HOLDOUT_READOUT_AFTER`` is set, the outcome report, with or
    without --by-commit, is refused until that instant (exit 3, status
    "refused", the horizon and nothing else); --operational is not sealed.
    """
    from trellis.analyze.holdout import (  # noqa: PLC0415
        HoldoutAnalysisError,
        HoldoutRefusal,
        analyze_holdout_operational,
    )
    from trellis.analyze.holdout_gate import analyze_holdout_gated  # noqa: PLC0415

    if operational and limit is not None:
        message = (
            "--limit does not apply with --operational: it reads no pack scan "
            "and pages the joins and sweeps to completion."
        )
        if output_format == "json":
            emit_json({"status": "error", "message": message})
        else:
            console.print(f"[red]{escape(message)}[/red]", soft_wrap=True)
        raise typer.Exit(code=EXIT_VALIDATION)

    try:
        if operational:
            operational_report = analyze_holdout_operational(
                get_event_log(),
                days=days,
                until=_parse_window_end(until),
                rate=rate,
                outcome=outcome,
                itt=itt,
                by_commit=by_commit,
                permutations=permutations,
                bootstraps=bootstraps,
                power_sims=power_sims,
                planned_mde=planned_mde,
                planned_n=planned_n,
                settle_hours=settle_hours,
                seed=seed,
            )
            if output_format == "json":
                emit_json(operational_report.model_dump())
                return
            _render_holdout_operational(operational_report)
            return
        report = analyze_holdout_gated(
            get_event_log(),
            days=days,
            until=_parse_window_end(until),
            rate=rate,
            outcome=outcome,
            itt=itt,
            by_commit=by_commit,
            permutations=permutations,
            bootstraps=bootstraps,
            power_sims=power_sims,
            planned_mde=planned_mde,
            planned_n=planned_n,
            settle_hours=settle_hours,
            seed=seed,
            limit=DEFAULT_SCAN_LIMIT if limit is None else limit,
        )
    except HoldoutReadoutSealedError as sealed:
        _refuse_sealed_holdout(sealed, output_format)
    except HoldoutAnalysisError as exc:
        message = str(exc)
        if output_format == "json":
            emit_json({"status": "error", "message": message})
        else:
            console.print(f"[red]{escape(message)}[/red]", soft_wrap=True)
        raise typer.Exit(code=EXIT_VALIDATION) from exc

    if output_format == "json":
        emit_json(report.model_dump())
        return
    if isinstance(report, HoldoutRefusal):
        _render_holdout_refusal(report)
        return
    _render_holdout(report)


@analyze_app.command("cost")
def cost(
    days: int = typer.Option(7, help="Days of history to analyze"),
    model: str | None = typer.Option(
        None, "--model", help="Consuming model for pricing (e.g. claude-opus)"
    ),
    price_per_mtok: float | None = typer.Option(
        None, "--price-per-mtok", help="Override input price, USD per 1M tokens"
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Estimate Trellis's cost overhead — dollars of context it injected."""
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.cost",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = summarize_trellis_cost(
            event_log,
            days=days,
            model=model,
            price_per_mtok=price_per_mtok,
            limit=limit,
        )
        if _meta_record.enabled and report.overhead_events > 0:
            _meta_record.produced_finding(
                f"trellis-cost-report-d{days}",
                finding_type="TrellisCostReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    console.print(f"[bold]Trellis Cost Overhead[/bold] (last {days} days)")
    if report.scan.truncated:
        # #374, and it matters most here: this is the only surface that turns
        # a capped read into a dollar figure. A silently shortened window
        # understates spend, which is the direction nobody investigates.
        console.print(f"  [yellow]window[/yellow] {report.scan.note}")
    console.print(
        f"  Injected {report.overhead_tokens:,} tokens "
        f"across {report.overhead_events} retrievals"
    )
    console.print(
        f"  [green]≈ ${report.overhead_dollars:,.4f}[/green] "
        f"at ${report.price_per_mtok:g}/Mtok input "
        f"({escape(report.model)}, {report.price_source})"
    )
    console.print(
        "  [dim]This is the marginal input-token overhead memory adds to "
        "agent turns.\n"
        "  Compare against your provider's input bill for the overhead "
        "fraction.[/dim]"
    )

    if report.by_operation:
        console.print()
        op_table = Table(title="Cost by Operation")
        op_table.add_column("Operation", style="cyan")
        op_table.add_column("Layer", style="dim")
        op_table.add_column("Calls", justify="right")
        op_table.add_column("Tokens", justify="right")
        op_table.add_column("Dollars", justify="right")
        for op in report.by_operation:
            op_table.add_row(
                op["operation"],
                op["layer"],
                str(op["calls"]),
                f"{op['tokens']:,}",
                f"${op['dollars']:,.4f}",
            )
        console.print(op_table)

    if report.overhead_events == 0:
        console.print()
        console.print(
            "[dim]No token usage recorded yet. Trellis's context tools"
            " track it automatically once agents start retrieving.[/dim]"
        )


def _render_advisory_degradation(
    degraded: dict[str, Any] | None,
    target: Console | None = None,
    *,
    aftermath: str = (
        "Writes are refused so the file is intact. Advisories that parsed "
        "are still served in packs."
    ),
) -> None:
    """Print the advisory store's degraded state, or nothing at all.

    One renderer for every text surface — both ``analyze`` commands and
    ``worker curate`` — so a warning cannot exist in ``--format json``
    alone, and so the three cannot drift apart.

    **Every interpolated value is escaped.** ``detail`` is arbitrary
    exception text and ``path`` is an arbitrary filesystem path, and Rich
    reads ``[...]`` as markup: an unescaped ``detail`` of
    ``'expected [advisories] key'`` renders as ``expected  key``, and a path
    under ``/tmp/my [staging] dir/`` turns the recovery line into a command
    that does not run. The recovery command is the entire justification for
    this design — an operator at 03:00 needs the fix, not a diagnosis — so
    it is the one string that must survive rendering byte-for-byte.
    """
    if not degraded:
        return
    out = target if target is not None else console
    out.print(
        f"  [bold red]ADVISORY STORE DEGRADED[/bold red] — "
        f"{escape(str(degraded['reason']))}: {escape(str(degraded['detail']))}"
    )
    out.print(
        f"    file: [cyan]{escape(str(degraded['path']))}[/cyan] "
        f"({degraded['rows_loaded']} row(s) readable, "
        f"{escape(str(degraded['rows_skipped_display']))} not)"
    )
    out.print(f"    {aftermath}")
    # ``soft_wrap`` for the same reason everything above is escaped, one
    # step further: Rich also *folds* a line at the console width, and the
    # default advisory path makes this command 100 characters — so on an
    # 80-column terminal it arrives split across two lines, and a copied
    # ``mv <source>`` with the destination on the next line is not a
    # command that runs. The width comes from the terminal, so the same
    # incident is paste-able for one operator and not for the next.
    # ``soft_wrap`` disables wrapping and cropping while keeping the
    # markup; ``no_wrap`` alone would *truncate* the path instead.
    out.print(
        f"    To reset: [bold]{escape(str(degraded['recovery']))}[/bold]",
        soft_wrap=True,
    )


def _exit_on_refused_advisory_write(
    exc: StoreWriteRefusedError, output_format: str
) -> None:
    """Render a refused advisory write and exit, instead of a traceback.

    Covers the refusal no pre-check can: :meth:`AdvisoryStore.refuse_if_stale`
    fires when another process wrote the file between this command's load
    and its save, and the store was perfectly healthy when the pre-check
    ran (#438). There is no ``LoadDegradation`` to render in that
    case, so this reads the exception rather than the store.

    :data:`~trellis_cli.exit_codes.EXIT_STORE`, which is at once what
    :func:`_exit_if_advisory_store_degraded` uses — the two advisory
    refusals must agree with each other, since a cron wrapper branches on
    the code without knowing which of them it hit — and what
    :func:`~trellis_cli.exit_codes.exit_code_for` already maps a
    ``StoreWriteRefusedError`` to. It used to write ``2`` out, which
    *overrode* that canonical map, so one condition had two codes: ``2``
    here and ``5`` from ``trellis policy list`` meeting the sibling file
    damaged the same way (#489). ``2`` is the value the two rules actually
    conflict at — it means "fix your input, retry", and a wrapper that
    retries with corrected arguments against a file no argument can fix
    loops forever.
    """
    if output_format == "json":
        emit_json(
            {
                "status": "refused",
                "code": exc.code,
                "message": exc.message,
                "path": exc.path,
                "recovery": exc.recovery,
            }
        )
    else:
        console.print(
            f"  [bold yellow]ADVISORY WRITE REFUSED[/bold yellow] — "
            f"{escape(str(exc.message))}",
            soft_wrap=True,
        )
        console.print(
            "    Another process wrote the file after this command read it; "
            "its rows are intact. Re-run to pick them up.",
            soft_wrap=True,
        )
    raise typer.Exit(code=EXIT_STORE)


def _exit_if_advisory_store_degraded(store: AdvisoryStore, output_format: str) -> None:
    """Stop a command that cannot act on a store which loaded degraded.

    Non-zero rather than 0-with-a-warning: the caller asked for work that
    did not happen, and a cron wrapper that only checks the status code has
    to be able to see that.

    The code is :data:`~trellis_cli.exit_codes.EXIT_STORE` — the
    deployment's state is wrong and a human has to change it — and it is
    what ``trellis policy list`` already exits when the *sibling*
    ``DegradableJsonStore`` file loads degraded the same way. One root
    cause, one code (#489). Both ``analyze`` advisory commands use this,
    ``generate-advisories`` reaches the same value inline off
    ``report.store_degradation`` (its generator returns early rather than
    raising, so there is no exception to catch), and
    ``trellis worker curate`` exits it off ``CurateCycleResult.status``.
    """
    degradation = store.degradation
    if degradation is None:
        return
    degraded = degradation.to_dict()
    if output_format == "json":
        emit_json({"status": "degraded", "store_degradation": degraded})
    else:
        _render_advisory_degradation(degraded)
    raise typer.Exit(code=EXIT_STORE)


def _check_keyword_df(value: float | None) -> None:
    """Reject a ``--max-keyword-df`` the generator would refuse, as a usage error."""
    if value is not None and not 0.0 < value <= 1.0:
        msg = f"must be greater than 0 and at most 1, got {value}"
        raise typer.BadParameter(msg, param_hint="--max-keyword-df")


def _render_query_filter(report: AdvisoryReport) -> None:
    """Print the QUERY-keyword filter's counts, when it did anything."""
    withheld = report.query_keywords_withheld
    if any(withheld.values()):
        console.print(
            "  Query keywords withheld:"
            f" {withheld['stop_list']} stop-list,"
            f" {withheld['document_frequency']} document frequency"
        )
    preview = report.query_keyword_df_preview
    if report.query_keyword_df_rule == "off":
        # Said plainly, not left as a null: an owner reading this run decides
        # whether to turn the frequency rule on.
        console.print(
            "  Document-frequency rule: off"
            + (
                f" (at {preview['ceiling']} it would withhold"
                f" {preview['keywords_would_withhold']} keywords and suppress"
                f" {preview['rows_would_retire']} active rows;"
                f" enable with --max-keyword-df {preview['ceiling']})"
                if preview
                else " (window too small to preview it)"
            )
        )
    elif report.query_keyword_df_rule == "stood_down":
        console.print("  Document-frequency rule: stood down (window too small)")
    retired = report.query_rows_retired
    if any(retired.values()) or report.query_rows_unretired:
        console.print(
            "  Query rows suppressed (keyword no longer emitted):"
            f" {retired['stop_list']} stop-list,"
            f" {retired['document_frequency']} document frequency,"
            f" {retired['unnormalised_keyword']} edge punctuation;"
            f" {report.query_rows_unretired} restored"
        )


@analyze_app.command("generate-advisories")
def generate_advisories(
    days: int = typer.Option(30, help="Days of history to analyze"),
    min_sample: int | None = typer.Option(
        None,
        "--min-sample",
        help="Min sample size for advisory generation; default is the configured value",
    ),
    min_effect: float | None = typer.Option(
        None,
        "--min-effect",
        help="Min effect size to emit an advisory; defaults to the configured setting",
    ),
    max_keyword_df: float | None = typer.Option(
        DEFAULT_MAX_KEYWORD_DOC_FREQ,
        "--max-keyword-df",
        help=(
            "Skip a query keyword found in more than this share of the analysed"
            " packs' intents (0-1). Off by default; the report previews what"
            f" {SUGGESTED_MAX_KEYWORD_DOC_FREQ} would withhold."
        ),
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Generate advisories from outcome data.

    Analyzes PACK_ASSEMBLED and FEEDBACK_RECORDED events to find patterns
    that correlate with success or failure, then stores deterministic
    advisories that can be delivered alongside future context packs.
    """
    _check_keyword_df(max_keyword_df)
    event_log = get_event_log()
    # Off the cached registry (:func:`_get_registry`), not
    # ``get_data_dir()``: that builds a second ``StoreRegistry`` and
    # re-parses config.yaml, re-logging its warnings on every call.
    stores_dir = _get_registry().stores_dir
    assert stores_dir is not None  # from_config_dir always sets it
    # #373: resolve through the one seam, so this writer lands on the file
    # every pack-assembling reader opens.
    store = AdvisoryStore(resolve_advisory_path(stores_dir))
    settings_values = load_settings_values(stores_dir)
    default_min_sample, default_min_effect = resolve_advisory_thresholds(
        settings_values
    )
    effective_min_sample = min_sample if min_sample is not None else default_min_sample
    effective_min_effect = min_effect if min_effect is not None else default_min_effect

    try:
        with wrap_cli_meta_analysis(
            agent_suffix="analyze",
            analyzer_name="cli.analyze.generate-advisories",
            disabled=no_meta_trace,
        ) as _meta_record:
            generator = AdvisoryGenerator(
                event_log,
                store,
                min_sample_size=effective_min_sample,
                min_effect_size=effective_min_effect,
                max_keyword_doc_freq=max_keyword_df,
            )
            report = generator.generate(days=days)
            if _meta_record.enabled and report.advisories_generated > 0:
                _meta_record.produced_finding(
                    f"advisories-generated-d{days}",
                    finding_type="AdvisoryGenerationReport",
                )
    except StoreWriteRefusedError as exc:
        # The store's own guards, surfaced as a refusal rather than as a
        # traceback. ``generate`` returns early on a *degraded* store, so in
        # practice this is the stale one (#438): another process regenerated
        # advisories while this command was analysing, and the analysis it
        # was about to write is the same analysis, one round later.
        _exit_on_refused_advisory_write(exc, output_format)

    if output_format == "json":
        print(json.dumps(report.model_dump(), indent=2, default=str))
        # Same rule *and the same code* as ``advisory-effectiveness``: the
        # caller asked for advisories and got none, so a wrapper reading
        # only the status code has to see it. The report is emitted first,
        # so the payload stays parseable either way (#393). These two arms
        # do not route through ``_exit_if_advisory_store_degraded`` —
        # ``generate`` returns a report rather than raising, and the
        # degradation is rendered inside each arm's own layout — so they
        # were the two sites a helper-only fix would have left on ``2``
        # (#489).
        if report.store_degradation:
            raise typer.Exit(code=EXIT_STORE)
    else:
        console.print(f"[bold]Advisory Generation Report[/bold] (last {days} days)")
        # Before the counts, not after: every number below is zero because
        # the run refused, and a reader who meets the zeros first has
        # already drawn the wrong conclusion. Rendering it here also keeps
        # the two formats honest with each other — the JSON branch carries
        # ``store_degradation`` whether or not this branch prints it (#393).
        _render_advisory_degradation(report.store_degradation)
        console.print(f"  Packs analyzed: {report.total_packs}")
        console.print(f"  Feedback events: {report.total_feedback}")
        console.print(f"  Advisories generated: {report.advisories_generated}")
        console.print(f"  Advisories stored: {report.advisories_stored}")
        if report.findings_refused_no_comparison_arm:
            console.print(
                "  Findings refused (no comparison arm):"
                f" {report.findings_refused_no_comparison_arm}"
            )
        _render_query_filter(report)
        if report.coverage.note:
            console.print(f"  [yellow]{report.coverage.note}[/yellow]")

        if report.advisories_generated > 0:
            console.print()
            advisories = store.list()
            table = Table(title="Generated Advisories")
            table.add_column("Category", style="cyan")
            table.add_column("Confidence", justify="right")
            table.add_column("Message", max_width=60)
            table.add_column("Scope", style="dim")

            for adv in advisories:
                conf_style = (
                    "green"
                    if adv.confidence >= _RATE_GREEN
                    else "yellow"
                    if adv.confidence >= _RATE_YELLOW
                    else "dim"
                )
                table.add_row(
                    adv.category.value,
                    f"[{conf_style}]{adv.confidence:.2f}[/{conf_style}]",
                    adv.message[:60],
                    adv.scope,
                )
            console.print(table)

        # Gated on the degradation: a refused run reports ``total_feedback=0``
        # because it never read the event log, so this hint would fire and
        # tell the operator to go record feedback — the exact misdiagnosis
        # the banner above it exists to prevent.
        if report.total_feedback == 0 and not report.store_degradation:
            console.print()
            console.print(
                "[dim]No feedback recorded yet. Record outcomes via"
                " 'trellis curate feedback' or the MCP record_feedback"
                " tool to enable advisory generation.[/dim]"
            )

        # The text arm's half of the pair above — same condition, same
        # code, below the rendering rather than inside it.
        if report.store_degradation:
            raise typer.Exit(code=EXIT_STORE)


@analyze_app.command("advisory-effectiveness")
def advisory_effectiveness(  # noqa: PLR0912 - CLI rendering branches per report section
    days: int = typer.Option(30, help="Days of history to analyze"),
    min_presentations: int = typer.Option(
        3, "--min-presentations", help="Min advisory presentations to score"
    ),
    suppress_below: float = typer.Option(
        0.1, "--suppress-below", help="Suppress advisories below this confidence"
    ),
    blend_weight: float = typer.Option(
        0.3, "--blend-weight", help="Weight of observed fitness in confidence update"
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Analyze without adjusting confidence; records no meta-Activity",
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Analyze advisory effectiveness and adjust confidence.

    Measures how each advisory correlates with pack outcomes, then
    adjusts confidence scores accordingly.  Advisories that consistently
    correlate with success gain confidence; those that correlate with
    failure lose confidence and may be suppressed.
    """
    from trellis.retrieve.effectiveness import (  # noqa: PLC0415
        analyze_advisory_effectiveness,
    )

    event_log = get_event_log()
    # #373: same seam as ``generate-advisories`` — the fitness loop must
    # score the advisories that were actually served. Off the cached
    # registry, not ``get_data_dir()``, for the same reason as there.
    stores_dir = _get_registry().stores_dir
    assert stores_dir is not None  # from_config_dir always sets it
    store = AdvisoryStore(resolve_advisory_path(stores_dir))

    # The fitness loop writes (put / suppress / restore), and every one of
    # those raises on a store that could not read its file. Exiting here
    # turns a traceback into the recovery command (#393). ``--dry-run`` is
    # read-only and would not raise, but it would score a set that is
    # missing whatever failed to parse, so it stops too.
    _exit_if_advisory_store_degraded(store, output_format)

    try:
        with wrap_cli_meta_analysis(
            agent_suffix="analyze",
            analyzer_name="cli.analyze.advisory-effectiveness",
            disabled=no_meta_trace,
            dry_run=dry_run,
        ) as _meta_record:
            if dry_run:
                report = analyze_advisory_effectiveness(
                    event_log,
                    store,
                    days=days,
                    min_presentations=min_presentations,
                )
            else:
                report = run_advisory_fitness_loop(
                    event_log,
                    store,
                    days=days,
                    min_presentations=min_presentations,
                    suppress_below=suppress_below,
                    blend_weight=blend_weight,
                )
            if _meta_record.enabled and report.advisory_scores:
                _meta_record.produced_finding(
                    f"advisory-fitness-d{days}",
                    finding_type="AdvisoryFitnessReport",
                )
    except StoreWriteRefusedError as exc:
        # The pre-check above cannot see this one: the store loaded clean
        # and another process wrote the file while the loop was scoring
        # (#438). The loop writes per advisory, so some adjustments may
        # already have landed — the refusal stops the rest rather than
        # letting them replace the other process's rows.
        _exit_on_refused_advisory_write(exc, output_format)

    if output_format == "json":
        print(json.dumps(report.model_dump(), indent=2, default=str))
    else:
        console.print(f"[bold]Advisory Effectiveness Report[/bold] (last {days} days)")
        console.print(f"  Packs with advisories: {report.total_packs_with_advisories}")
        console.print(f"  Feedback events: {report.total_feedback}")

        if report.advisory_scores:
            console.print()
            table = Table(title="Advisory Fitness")
            table.add_column("Advisory ID", style="cyan", max_width=15)
            table.add_column("Presentations", justify="right")
            table.add_column("Success Rate", justify="right")
            table.add_column("Baseline", justify="right")
            table.add_column("Lift", justify="right")

            for score in report.advisory_scores:
                lift_style = "green" if score.lift > 0 else "red"
                table.add_row(
                    escape(score.advisory_id[:15]),
                    str(score.presentations),
                    f"{score.success_rate:.1%}",
                    f"{score.baseline_rate:.1%}",
                    f"[{lift_style}]{score.lift:+.1%}[/{lift_style}]",
                )
            console.print(table)

        if report.advisories_boosted:
            console.print()
            console.print(f"[green]Boosted ({len(report.advisories_boosted)}):[/green]")
            for adv_id in report.advisories_boosted:
                console.print(f"  + {escape(adv_id)}")

        if report.advisories_suppressed:
            console.print()
            console.print(
                f"[red]Suppressed ({len(report.advisories_suppressed)}):[/red]"
            )
            for adv_id in report.advisories_suppressed:
                console.print(f"  - {escape(adv_id)}")

        if not dry_run and not report.advisory_scores:
            console.print()
            console.print(
                "[dim]No advisories had enough presentations to score."
                " Run 'trellis analyze generate-advisories' first, then"
                " record pack outcomes to build fitness data.[/dim]"
            )


@analyze_app.command("pack-sections")
def pack_sections(
    days: int = typer.Option(30, help="Days of history to analyze"),
    empty_rate_threshold: float = typer.Option(
        0.5,
        "--empty-rate-threshold",
        help="Flag sections whose empty rate meets or exceeds this value",
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        PACK_SECTIONS_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Audit sectioned pack composition across recent assemblies.

    Reads ``PACK_ASSEMBLED`` events emitted by sectioned pack builds and
    reports per-section item counts, empty rates, and unique item counts.
    Useful for spotting sections that consistently miss their target
    content or deliver far fewer items than their budget allows.
    """
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.pack-sections",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_pack_sections(
            event_log,
            days=days,
            empty_rate_threshold=empty_rate_threshold,
            limit=limit,
        )
        if _meta_record.enabled and report.section_stats:
            _meta_record.produced_finding(
                f"pack-sections-report-d{days}",
                finding_type="PackSectionsReport",
            )

    if output_format == "json":
        rows = [
            {
                "name": s.name,
                "packs_count": s.packs_count,
                "total_items": s.total_items,
                "empty_count": s.empty_count,
                "unique_items": s.unique_items,
                "empty_rate": s.empty_rate,
                "avg_items": s.avg_items,
            }
            for s in report.section_stats
        ]
        print(
            json.dumps(
                {
                    "total_sectioned_packs": report.total_sectioned_packs,
                    "section_stats": rows,
                    "empty_section_flags": report.empty_section_flags,
                    # Hand-assembled rather than `report.model_dump()`, so
                    # a new report field reaches this surface only when
                    # named here — which is why the coverage is explicit.
                    "scan": report.scan.model_dump(),
                },
                indent=2,
            )
        )
        return

    console.print(f"[bold]Pack Sections Report[/bold] (last {days} days)")
    if report.scan.truncated:
        # #374. Worth reading twice here: the cap applies to ALL pack
        # events and sectioned packs are filtered out of the result
        # afterwards, so on a deployment where they are a minority this
        # report shrinks by far more than the cap suggests.
        console.print(f"  [yellow]window[/yellow] {report.scan.note}")
    console.print(f"  Sectioned packs analyzed: {report.total_sectioned_packs}")

    if not report.section_stats:
        console.print()
        console.print(
            "[dim]No sectioned packs recorded in this window."
            " Use get_sectioned_context (MCP) or PackBuilder.build_sectioned()"
            " to emit telemetry.[/dim]"
        )
        return

    console.print()
    table = Table(title="Per-Section Composition")
    table.add_column("Section", style="cyan")
    table.add_column("Packs", justify="right")
    table.add_column("Avg items", justify="right")
    table.add_column("Total items", justify="right")
    table.add_column("Unique items", justify="right")
    table.add_column("Empty rate", justify="right")

    for section in report.section_stats:
        rate_style = (
            "red"
            if section.empty_rate >= empty_rate_threshold
            else "yellow"
            if section.empty_rate >= _RATE_YELLOW
            else "green"
        )
        table.add_row(
            section.name,
            str(section.packs_count),
            f"{section.avg_items:.1f}",
            str(section.total_items),
            str(section.unique_items),
            f"[{rate_style}]{section.empty_rate:.1%}[/{rate_style}]",
        )
    console.print(table)

    if report.empty_section_flags:
        console.print()
        console.print(
            f"[red]Frequently empty (empty rate >= {empty_rate_threshold:.0%}):[/red]"
        )
        for name in report.empty_section_flags:
            console.print(f"  ! {name}")


# ---------------------------------------------------------------------------
# Pack Quality Evaluation (scenario mode)
# ---------------------------------------------------------------------------


_MISSING_COVERAGE_PREVIEW = 8


def _load_scenarios(path: Path) -> list[EvaluationScenario]:
    """Parse a YAML fixture file into a list of EvaluationScenario.

    Accepts either a top-level list of scenario dicts or a dict with a
    top-level ``scenarios:`` key holding the list.
    """
    import yaml  # noqa: PLC0415

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "scenarios" in raw:
        raw = raw["scenarios"]
    if not isinstance(raw, list):
        msg = f"{path}: expected a list of scenarios or a top-level 'scenarios' key"
        raise typer.BadParameter(msg)
    scenarios: list[EvaluationScenario] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, dict):
            msg = f"{path}: scenarios[{idx}] is not a mapping"
            raise typer.BadParameter(msg)
        scenarios.append(EvaluationScenario(**entry))
    return scenarios


def _resolve_profile(profile_name: str | None) -> EvaluationProfile | None:
    if profile_name is None:
        return None
    try:
        return BUILTIN_PROFILES[profile_name]
    except KeyError as exc:
        names = ", ".join(sorted(BUILTIN_PROFILES))
        msg = f"unknown profile {profile_name!r}; choose from: {names}"
        raise typer.BadParameter(msg) from exc


def _assemble_pack_for_scenario(scenario: EvaluationScenario) -> object:
    """Build a Pack for a scenario by running PackBuilder against live stores.

    Imported inline to keep the CLI module light and avoid pulling
    PackBuilder's strategy graph into non-quality commands.
    """
    from trellis.retrieve.builder_factory import build_pack_builder  # noqa: PLC0415
    from trellis_cli.stores import _get_registry  # noqa: PLC0415

    # "Mirror the MCP server / API wire-up" used to be a comment over a
    # hand-copied argument list, and the copy had drifted: this one passed
    # no ``advisory_store``, so a scenario was scored against a builder
    # production does not use. It is the same call now (#410).
    builder = build_pack_builder(_get_registry(), surface="cli.analyze.pack-quality")
    filters: dict[str, object] | None = (
        {"domain": scenario.domain} if scenario.domain else None
    )
    return builder.build(
        clearance="restricted",  # operator replay, trusted-local
        intent=scenario.intent,
        domain=scenario.domain,
        filters=filters,
    )


@analyze_app.command("pack-quality")
def pack_quality(
    scenarios_path: Path = typer.Option(  # noqa: B008 - typer option default
        ...,
        "--scenarios",
        "-s",
        help="YAML file defining EvaluationScenario fixtures.",
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
    ),
    profile_name: str | None = typer.Option(
        None,
        "--profile",
        help=(
            "Named weight profile to aggregate dimensions. "
            "One of: code_generation, domain_context. "
            "Omit for a simple mean across dimensions."
        ),
    ),
    assemble: bool = typer.Option(
        True,
        "--assemble/--no-assemble",
        help=(
            "Assemble a live pack per scenario via PackBuilder and score it. "
            "Set --no-assemble to validate scenario parsing only."
        ),
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Score packs against declared scenarios across 6 quality dimensions.

    Scenario mode only: loads ``EvaluationScenario`` fixtures, assembles
    packs via ``PackBuilder``, and scores each on completeness, relevance,
    noise, breadth, efficiency, and (opt-in via ``expected_shapes``)
    shape_composition. Event-log mode (joining to ``PACK_ASSEMBLED``
    events) is tracked as follow-up work.
    """
    scenarios = _load_scenarios(scenarios_path)
    profile = _resolve_profile(profile_name)

    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.pack-quality",
        disabled=no_meta_trace,
    ) as _meta_record:
        if not assemble:
            if output_format == "json":
                print(
                    json.dumps(
                        {"scenarios": [s.model_dump() for s in scenarios]},
                        default=str,
                    )
                )
            else:
                console.print(f"[green]Parsed {len(scenarios)} scenario(s).[/green]")
                for s in scenarios:
                    console.print(f"  - {s.name}: {s.intent[:60]}")
            return

        reports: list[QualityReport] = []
        for scenario in scenarios:
            pack = _assemble_pack_for_scenario(scenario)
            report = evaluate_pack(pack, scenario, profile=profile)  # type: ignore[arg-type]
            reports.append(report)
        if _meta_record.enabled and reports:
            _meta_record.produced_finding(
                f"pack-quality-report-{len(reports)}-scenarios",
                finding_type="PackQualityReport",
            )

    if output_format == "json":
        print(
            json.dumps(
                {"reports": [r.model_dump() for r in reports]},
                default=str,
            )
        )
        return

    console.print(
        f"[bold]Pack Quality Report[/bold] "
        f"(profile: {profile.name if profile else 'mean'})"
    )
    table = Table(title="Quality Scores by Scenario")
    table.add_column("Scenario", style="cyan")
    table.add_column("Complete", justify="right")
    table.add_column("Relevance", justify="right")
    table.add_column("Noise", justify="right")
    table.add_column("Breadth", justify="right")
    table.add_column("Efficiency", justify="right")
    table.add_column("Weighted", justify="right", style="bold")

    for report in reports:
        dims = report.dimensions
        weighted_style = (
            "green"
            if report.weighted_score >= _RATE_GREEN
            else "yellow"
            if report.weighted_score >= _RATE_YELLOW
            else "red"
        )
        table.add_row(
            report.scenario_name,
            f"{dims.get('completeness', 0.0):.2f}",
            f"{dims.get('relevance', 0.0):.2f}",
            f"{dims.get('noise', 0.0):.2f}",
            f"{dims.get('breadth', 0.0):.2f}",
            f"{dims.get('efficiency', 0.0):.2f}",
            f"[{weighted_style}]{report.weighted_score:.2f}[/{weighted_style}]",
        )
    console.print(table)

    for report in reports:
        if not (report.missing_coverage or report.findings):
            continue
        console.print()
        console.print(f"[bold]{report.scenario_name}[/bold]")
        if report.missing_coverage:
            cap = _MISSING_COVERAGE_PREVIEW
            preview = ", ".join(report.missing_coverage[:cap])
            extra = len(report.missing_coverage) - cap
            more = "" if extra <= 0 else f" (+{extra} more)"
            console.print(f"  [yellow]missing coverage:[/yellow] {preview}{more}")
        for finding in report.findings:
            console.print(f"  [dim]- {finding}[/dim]")


# ---------------------------------------------------------------------------
# Dimension Predictiveness (Pack Quality P3 — validation before calibration)
# ---------------------------------------------------------------------------


_SIGNAL_STYLES: dict[str, str] = {
    "strong": "green",
    "moderate": "green",
    "weak": "yellow",
    "noise": "red",
    "insufficient_data": "dim",
}


def _format_optional_float(value: float | None, fmt: str = "{:+.2f}") -> str:
    return "-" if value is None else fmt.format(value)


@analyze_app.command("dimension-predictiveness")
def dimension_predictiveness(
    days: int = typer.Option(30, help="Days of history to analyze"),
    success_threshold: float = typer.Option(
        0.5, help="Rating threshold to consider a pack successful"
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Validate which quality dimensions actually predict task success.

    Joins ``PACK_QUALITY_SCORED`` events (emitted when a ``PackBuilder``
    evaluator is wired) with ``FEEDBACK_RECORDED`` events by ``pack_id``
    and reports per-dimension point-biserial correlation.

    Read-only analytics. No mutation of profiles, scorers, or classifier
    state — auto-calibration of profile weights is separate P3 work that
    depends on this report as its substrate.
    """
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.dimension-predictiveness",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_dimension_predictiveness(
            event_log,
            days=days,
            success_threshold=success_threshold,
            limit=limit,
        )
        if _meta_record.enabled and report.dimensions:
            _meta_record.produced_finding(
                f"dimension-predictiveness-d{days}",
                finding_type="DimensionPredictivenessReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump(), default=str))
        return

    console.print(f"[bold]Dimension Predictiveness Report[/bold] (last {days} days)")
    console.print(f"  Packs scored: {report.total_packs_scored}")
    console.print(f"  Matched feedback: {report.total_matched_feedback}")
    console.print(f"  Overall success rate: {report.overall_success_rate:.1%}")

    if not report.dimensions and report.weighted_score_predictiveness is None:
        console.print()
        console.print(
            "[dim]No dimensions observed. Wire a PackBuilder evaluator "
            "(see docs/agent-guide/pack-quality-evaluation.md) and record "
            "feedback before this report becomes useful.[/dim]"
        )
        for note in report.notes:
            console.print(f"  [dim]- {note}[/dim]")
        return

    console.print()
    table = Table(title="Per-Dimension Predictiveness")
    table.add_column("Dimension", style="cyan")
    table.add_column("Samples", justify="right")
    table.add_column("Correlation", justify="right")
    table.add_column("Mean|success", justify="right")
    table.add_column("Mean|failure", justify="right")
    table.add_column("Signal")

    rows = list(report.dimensions)
    if report.weighted_score_predictiveness is not None:
        rows.append(report.weighted_score_predictiveness)

    for entry in rows:
        style = _SIGNAL_STYLES.get(entry.signal_classification, "dim")
        table.add_row(
            entry.dimension,
            str(entry.sample_count),
            _format_optional_float(entry.correlation),
            _format_optional_float(entry.mean_score_on_success, "{:.2f}"),
            _format_optional_float(entry.mean_score_on_failure, "{:.2f}"),
            f"[{style}]{entry.signal_classification}[/{style}]",
        )
    console.print(table)

    if report.notes:
        console.print()
        for note in report.notes:
            console.print(f"  [dim]- {note}[/dim]")


# ---------------------------------------------------------------------------
# Pack Telemetry (Gap 3.4 — close-the-loop consumption of PACK_ASSEMBLED)
# ---------------------------------------------------------------------------


@analyze_app.command("pack-telemetry")
def pack_telemetry(
    days: int = typer.Option(7, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Aggregate rejection / budget / strategy signals from PACK_ASSEMBLED.

    Operator surface for the telemetry that ``PackBuilder`` already emits.
    Highlights budget saturation rates, rejection-reason distribution, and
    per-strategy yield so tuning decisions (budget raise, filter audit,
    strategy retire) can be made from data rather than intuition.
    """
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.pack-telemetry",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_pack_telemetry(event_log, days=days, limit=limit)
        if _meta_record.enabled and report.total_packs > 0:
            _meta_record.produced_finding(
                f"pack-telemetry-report-d{days}",
                finding_type="PackTelemetryReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    console.print(f"[bold]Pack Telemetry Report[/bold] (last {days} days)")
    # Above the numbers, and unconditional. These notes used to render only
    # inside the `total_packs == 0` branch below — but a truncated scan has
    # `total_packs == limit`, so the branch that printed the truncation
    # caveat was exactly the branch truncation guarantees is not taken
    # (#374). Every count below is computed over `report.scan.scanned`
    # packs, not over the window the header just claimed.
    for note in report.notes:
        console.print(f"  [dim]- {note}[/dim]")
    console.print(f"  Packs assembled: {report.total_packs}")
    if report.total_packs == 0:
        return

    console.print(
        f"  Mean items/pack: {report.mean_items_per_pack:.1f} | "
        f"Mean rejected/pack: {report.mean_rejected_per_pack:.1f}"
    )

    def _rate_style(rate: float) -> str:
        if rate >= _RATE_GREEN:
            return "red"
        if rate >= _RATE_YELLOW:
            return "yellow"
        return "green"

    console.print()
    budget_table = Table(title="Budget Saturation")
    budget_table.add_column("Signal", style="cyan")
    budget_table.add_column("Hit rate", justify="right")
    for label, rate in [
        ("max_items", report.max_items_hit_rate),
        ("token_budget", report.max_tokens_hit_rate),
        ("any budget", report.any_budget_hit_rate),
    ]:
        style = _rate_style(rate)
        budget_table.add_row(label, f"[{style}]{rate:.1%}[/{style}]")
    console.print(budget_table)

    if report.rejection_reason_counts:
        console.print()
        rej_table = Table(title="Rejection Reasons")
        rej_table.add_column("Reason", style="cyan")
        rej_table.add_column("Count", justify="right")
        rej_table.add_column("Share", justify="right")
        sorted_reasons = sorted(
            report.rejection_reason_counts.items(),
            key=lambda kv: kv[1],
            reverse=True,
        )
        for reason, count in sorted_reasons:
            share = report.rejection_reason_rates.get(reason, 0.0)
            rej_table.add_row(reason, str(count), f"{share:.1%}")
        console.print(rej_table)

    if report.strategy_contributions:
        console.print()
        strat_table = Table(title="Strategy Contribution")
        strat_table.add_column("Strategy", style="cyan")
        strat_table.add_column("Injected", justify="right")
        strat_table.add_column("Rejected", justify="right")
        strat_table.add_column("Yield", justify="right")
        strat_table.add_column("Top rejections")
        for entry in report.strategy_contributions:
            yield_style = (
                "green"
                if entry.yield_rate >= _RATE_GREEN
                else "yellow"
                if entry.yield_rate >= _RATE_YELLOW
                else "red"
            )
            top = ", ".join(f"{r}:{c}" for r, c in entry.top_rejection_reasons)
            strat_table.add_row(
                entry.strategy,
                str(entry.injected),
                str(entry.rejected),
                f"[{yield_style}]{entry.yield_rate:.1%}[/{yield_style}]",
                top,
            )
        console.print(strat_table)

    if report.findings:
        console.print()
        console.print("[bold]Findings[/bold]")
        for finding in report.findings:
            console.print(f"  [yellow]- {finding}[/yellow]")


# ---------------------------------------------------------------------------
# Extractor Fallbacks (Gap 4.3 — graduation tracking substrate)
# ---------------------------------------------------------------------------


@analyze_app.command("extractor-fallbacks")
def extractor_fallbacks(
    days: int = typer.Option(30, help="Days of history to analyze"),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT,
        "--limit",
        help=(
            "Max events to scan. Raise it when the report says TRUNCATED; "
            "the newest events are kept, so the note names what was cut."
        ),
    ),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Summarize extractor fallback telemetry per source_hint.

    Reads ``EXTRACTOR_FALLBACK`` + ``EXTRACTION_DISPATCHED`` events emitted
    by :class:`~trellis.extract.dispatcher.ExtractionDispatcher` and reports
    overall fallback rate, reason distribution, and per-source aggregates.
    Read-only — surfaces candidates for graduation (``empty_result``
    dominates) or audit (``prefer_tier_override`` dominates).
    """
    event_log = get_event_log()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.extractor-fallbacks",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_extractor_fallbacks(event_log, days=days, limit=limit)
        if _meta_record.enabled and report.total_dispatches > 0:
            _meta_record.produced_finding(
                f"extractor-fallbacks-report-d{days}",
                finding_type="ExtractorFallbackReport",
            )

    if output_format == "json":
        print(json.dumps(report.model_dump()))
        return

    console.print(f"[bold]Extractor Fallback Report[/bold] (last {days} days)")
    # Same hoist as `pack-telemetry`, same reason: the truncation caveat used
    # to render only when `total_dispatches == 0`, and a truncated scan has
    # `total_dispatches == limit` (#374).
    for note in report.notes:
        console.print(f"  [dim]- {note}[/dim]")
    console.print(f"  Total dispatches: {report.total_dispatches}")
    console.print(f"  Total fallbacks: {report.total_fallbacks}")
    console.print(f"  Overall fallback rate: {report.overall_fallback_rate:.1%}")

    if report.total_dispatches == 0:
        return

    if report.reason_counts:
        console.print()
        reason_table = Table(title="Fallback Reasons")
        reason_table.add_column("Reason", style="cyan")
        reason_table.add_column("Count", justify="right")
        for reason, count in sorted(
            report.reason_counts.items(), key=lambda kv: kv[1], reverse=True
        ):
            reason_table.add_row(reason, str(count))
        console.print(reason_table)

    if report.per_source:
        console.print()
        source_table = Table(title="Per-Source Fallback Rates")
        source_table.add_column("source_hint", style="cyan")
        source_table.add_column("Dispatches", justify="right")
        source_table.add_column("Fallbacks", justify="right")
        source_table.add_column("Rate", justify="right")
        source_table.add_column("Top reasons")
        for stats in sorted(
            report.per_source,
            key=lambda s: s.fallback_rate,
            reverse=True,
        ):
            rate_style = (
                "red"
                if stats.fallback_rate >= _FALLBACK_RATE_RED
                else "yellow"
                if stats.fallback_rate >= _FALLBACK_RATE_YELLOW
                else "green"
            )
            top_reasons = ", ".join(
                f"{r}:{c}"
                for r, c in sorted(
                    stats.reasons.items(), key=lambda kv: kv[1], reverse=True
                )[:3]
            )
            source_table.add_row(
                stats.source_hint,
                str(stats.total_dispatches),
                str(stats.fallback_events),
                f"[{rate_style}]{stats.fallback_rate:.1%}[/{rate_style}]",
                top_reasons,
            )
        console.print(source_table)

    if report.findings:
        console.print()
        console.print("[bold]Findings[/bold]")
        for finding in report.findings:
            console.print(f"  [yellow]- {finding}[/yellow]")


# ---------------------------------------------------------------------------
# Domain Usage (WP7 — observability for the primary retrieval slice)
# ---------------------------------------------------------------------------


@analyze_app.command("domains")
def domains(
    days: int = typer.Option(30, help="Days of pack/feedback history to analyze"),
    limit: int = typer.Option(
        1000, help="Max traces, documents, and events per source to scan"
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Report observed ``domain`` usage across traces, documents, and packs.

    ``domain`` is the primary retrieval slice. This read-only report joins the
    three places a domain surfaces — ``TraceContext.domain`` (TraceStore),
    ``ContentTags.domain`` in document metadata (DocumentStore), and pack +
    feedback events (EventLog, grouped by the pack payload's domain) — and
    tallies, per domain: document count, trace count, packs served, graded
    packs, and success rate from ``FEEDBACK_RECORDED``. Items, traces, and
    packs with no domain are surfaced under ``(none)`` so coverage gaps stay
    visible.

    **Out of scope:** automatic domain discovery / clustering and a domain
    *promotion* analyzer. Those follow the column-leaf pattern (contract
    first, gated on production telemetry) — see
    ``docs/design/adr-column-leaf-modeling-guardrails.md`` and
    ``docs/design/adr-autonomy-ladder.md`` tier 2. This report is the empirical
    substrate a future ADR amendment would build on.
    """
    trace_store = get_trace_store()
    document_store = get_document_store()
    event_log = get_event_log()

    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.domains",
        disabled=no_meta_trace,
    ) as _meta_record:
        report = analyze_domains(
            trace_store,
            document_store,
            event_log,
            days=days,
            scan_limit=limit,
        )
        if _meta_record.enabled and report.domains:
            _meta_record.produced_finding(
                f"domain-usage-report-d{days}",
                finding_type="DomainUsageReport",
            )

    if output_format == "json":
        emit_json(report.to_payload())
        return

    console.print(f"[bold]Domain Usage Report[/bold] (last {days} days)")
    console.print(f"  Domains observed: {len(report.domains)}")

    if not report.domains:
        console.print()
        console.print(
            "[dim]No domains observed. Ingest traces or documents that carry a"
            " domain, or run 'trellis demo load' to populate sample data.[/dim]"
        )
        return

    console.print()
    table = Table(title="Per-Domain Usage")
    table.add_column("Domain", style="cyan")
    table.add_column("Documents", justify="right")
    table.add_column("Traces", justify="right")
    table.add_column("Packs served", justify="right")
    table.add_column("Graded packs", justify="right")
    table.add_column("Success rate", justify="right")

    for entry in report.domains:
        if entry.success_rate is None:
            rate_cell = "[dim]-[/dim]"
        else:
            rate_style = (
                "green"
                if entry.success_rate >= _RATE_GREEN
                else "yellow"
                if entry.success_rate >= _RATE_YELLOW
                else "red"
            )
            rate_cell = f"[{rate_style}]{entry.success_rate:.1%}[/{rate_style}]"
        domain_cell = (
            f"[dim]{entry.domain}[/dim]" if entry.domain == "(none)" else entry.domain
        )
        table.add_row(
            domain_cell,
            str(entry.document_count),
            str(entry.trace_count),
            str(entry.packs_served),
            str(entry.graded_packs),
            rate_cell,
        )
    console.print(table)
    _print_domain_resolution(report.to_payload())


def _print_domain_resolution(payload: dict[str, Any]) -> None:
    """The recording-only ``domain_resolution`` tallies, one line per bucket."""
    captures = payload["capture_domain_resolution"]
    packs = payload["pack_domain_resolution"]
    console.print()
    console.print(
        f"[bold]Capture project records[/bold] ({captures['captures']} captures,"
        " recording only)"
    )
    for title, counts in (
        ("by how", captures["by_how"]),
        ("by resolved", captures["by_resolved"]),
        ("by rule version", captures["by_version"]),
    ):
        console.print(f"  {title}: {_top_counts(counts)}")
    console.print(
        f"[bold]Pack domain records[/bold] ({packs['packs']} packs):"
        f" {_top_counts(packs['by_how'])}"
    )
    audit = payload["domain_resolution_audit"]
    console.print(
        "[bold]Record audit[/bold] (should be 0 before own_project):"
        f" non-capture rows with a record {audit['non_capture_rows_with_record']},"
        f" captures not sweep-shaped {audit['captures_not_sweep_shaped']}"
        f" ({audit['with_record']} with a record)"
    )


#: Most buckets one text line of the domain-resolution counts shows. JSON
#: carries every bucket.
_DOMAIN_RESOLUTION_TOP_N = 10


def _top_counts(counts: dict[str, int]) -> str:
    """The first :data:`_DOMAIN_RESOLUTION_TOP_N` buckets, then "and N more"."""
    items = list(counts.items())
    shown = ", ".join(f"{escape(k)} {v}" for k, v in items[:_DOMAIN_RESOLUTION_TOP_N])
    hidden = len(items) - _DOMAIN_RESOLUTION_TOP_N
    if hidden > 0:
        shown += f", and {hidden} more (--format json lists all)"
    return shown or "-"


# ---------------------------------------------------------------------------
# Graph shape (K2 — the base rates an actuator has to quote before it exists)
# ---------------------------------------------------------------------------


def _print_graph_types(report: GraphShapeReport) -> None:
    """Canonical type buckets, and the splits the alias map does not cover."""
    table = Table(title="Node types (bucketed through the alias map)")
    table.add_column("Canonical", style="cyan")
    table.add_column("Nodes", justify="right")
    table.add_column("Share", justify="right")
    table.add_column("Raw spellings")
    for bucket in report.type_buckets:
        raws = ", ".join(
            f"{raw}({count})" if raw != bucket.canonical else raw
            for raw, count in bucket.raw_types.items()
        )
        table.add_row(
            bucket.canonical,
            str(bucket.total),
            f"{bucket.share:.1%}",
            escape(raws) if len(bucket.raw_types) > 1 else "[dim]—[/dim]",
        )
    console.print(table)

    if not report.uncovered_splits:
        console.print(
            "[dim]  No uncovered splits: every raw type that shares a bucket"
            " once lowercased landed in that bucket.[/dim]"
        )
        return
    console.print()
    console.print(
        "[yellow]Uncovered splits[/yellow] — raw types that share a canonical"
        " bucket once lowercased, but landed in different ones."
    )
    console.print(
        "[dim]  ENTITY_TYPE_ALIASES is keyed on lowercase legacy names, so a"
        " PascalCase spelling misses the alias and becomes its own type. The"
        " halves need not differ only in case.[/dim]"
    )
    for split in report.uncovered_splits:
        halves = ", ".join(
            f"{canonical}={count}" for canonical, count in split.buckets.items()
        )
        raws = ", ".join(f"{raw}({n})" for raw, n in split.raw_types.items())
        console.print(
            f"    {escape(raws)} -> {escape(halves)} "
            f"({split.nodes} nodes, {split.share:.1%})"
        )


def _print_graph_collisions(collisions: NameCollisions) -> None:
    """Name collisions on both keys, and the gap between them.

    Both counts are printed because the difference *is* an answer: it is how
    many cross-type collisions the alias map already resolves. #594 inferred
    that number from two adjacent result sets and got it wrong.
    """
    console.print(
        f"[bold]Name collisions[/bold] — {collisions.distinct_names} distinct"
        f" names over {collisions.named_nodes} named nodes"
    )
    console.print(
        f"  {collisions.canonical} span more than one canonical type; "
        f"{collisions.raw_type} span more than one raw type "
        f"({collisions.explained_by_alias_map} resolved by the alias map)"
    )
    console.print(
        f"  {collisions.same_type_duplicates} names are carried by several"
        " nodes that agree on the type"
    )
    if not collisions.groups:
        return
    console.print(
        f"[dim]  showing {collisions.groups_listed} of {collisions.canonical}[/dim]"
    )
    for group in collisions.groups:
        types = ", ".join(f"{name}={n}" for name, n in group.canonical_types.items())
        console.print(f"    {escape(group.name)}: {escape(types)}")


def _print_graph_degree(degree: DegreeDistribution) -> None:
    """The degree distribution, with the hubs named.

    The hubs are named because an unlabelled max-degree number invites the
    #594 reading — that a hub is a defect. An Agent carrying one
    ``wasAssociatedWith`` edge per activity it ran is the PROV-O shape
    working, and only the node's type and name make that visible.
    """
    console.print(
        f"[bold]Degree[/bold] over {degree.nodes} nodes / {degree.edges} edges: "
        f"min {degree.degree_min}, p50 {degree.degree_p50}, "
        f"p90 {degree.degree_p90}, p99 {degree.degree_p99}, "
        f"max {degree.degree_max}, mean {degree.mean:.2f}"
    )
    buckets = "  ".join(
        f"{label}:{count}" for label, count in degree.histogram.items() if count
    )
    console.print(f"  {buckets}")
    if degree.dangling_endpoints:
        console.print(
            f"  [yellow]{degree.dangling_endpoints} edge endpoints[/yellow] name"
            " a node the read did not return"
        )
    for hub in degree.top_hubs:
        label = hub.name or hub.node_id
        console.print(
            f"    {hub.degree:>4}  {escape(label)} [dim]({hub.canonical_type})[/dim]"
        )


def _print_graph_isolation(isolation: IsolationReport) -> None:
    """Degree-zero share overall and for the types that carry it."""
    console.print(
        f"[bold]Isolated[/bold] (degree 0): {isolation.isolated}/{isolation.nodes} "
        f"({isolation.share:.1%})"
    )
    offenders = [row for row in isolation.by_type if row.isolated]
    for row in offenders[:_GRAPH_ISOLATION_ROWS]:
        style = "red" if row.share >= _GRAPH_ISOLATED_RED else "yellow"
        console.print(
            f"    [{style}]{row.isolated:>4}/{row.total:<5}[/{style}] "
            f"{row.canonical} ({row.share:.0%})"
        )
    if len(offenders) > _GRAPH_ISOLATION_ROWS:
        console.print(
            f"[dim]    ... {len(offenders) - _GRAPH_ISOLATION_ROWS} more types"
            " with isolated nodes[/dim]"
        )


def _print_graph_referents(referents: ReferentCoverage) -> None:
    """External-referent coverage, with the unread mechanism named.

    The two measures are printed on their own lines and never added
    together: they overlap, and a node can satisfy both.
    """
    console.print(
        f"[bold]External referents[/bold]: {referents.any_referent}/"
        f"{referents.nodes} nodes ({referents.any_share:.1%}) point outside"
        " Trellis"
    )
    console.print(
        f"    {referents.well_known:>4} by well-known dataset property "
        f"({referents.well_known_share:.1%})"
    )
    console.print(
        f"    {referents.locator_shape:>4} by locator-shaped value "
        f"({referents.locator_share:.1%})"
    )
    if referents.by_property:
        keys = ", ".join(
            f"{key}({count})" for key, count in referents.by_property.items()
        )
        console.print(f"    keys: {escape(keys)}")
    console.print(
        "[dim]    entity_aliases not read: get_aliases is keyed by entity_id,"
        " so reading it here would be one query per node. Absence of alias"
        " evidence above is not evidence of absent aliases.[/dim]"
    )


def _print_graph_documents(documents: DocumentLinkage) -> None:
    """The graph-to-memory join — what makes this a provenance map at all."""
    console.print(
        f"[bold]Document linkage[/bold]: {documents.linked}/{documents.nodes} "
        f"nodes ({documents.share:.1%}) carry document_ids; "
        f"{documents.total_links} links, max {documents.max_per_node} per node"
    )
    buckets = "  ".join(
        f"{label}:{count}" for label, count in documents.histogram.items() if count
    )
    console.print(f"    {buckets}")
    if documents.by_type:
        top = ", ".join(
            f"{name}({count})" for name, count in list(documents.by_type.items())[:8]
        )
        console.print(f"    linked types: {escape(top)}")


@analyze_app.command("graph-shape")
def graph_shape(
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """Report the shape of the graph: one read pass, no per-node queries.

    The graph is the one plane with no instrument, so every proposal to
    reshape it has been argued from a hand-written probe that ran once and
    was then quoted in prose. This is that probe as a command: type buckets
    and the case splits the alias map does not cover, cross-type name
    collisions counted on both the raw and canonical keys, the degree
    distribution with its hubs named, isolated share per type, external
    referent coverage, and document linkage.

    These are the base rates. An actuator that proposes to reshape the graph
    past some threshold states its trigger in this report's terms, and states
    what fraction of nodes its rule would fire on, *before* it is built.

    Read-only: two counts and two queries, no ``get_edges``, no meta-Activity
    node, no events. Exits ``EXIT_STORE`` when the read raced a writer and
    came back at its limit, because every rate in a truncated report was
    computed over the newest rows rather than the graph.
    """
    report = analyze_graph_shape(get_graph_store())

    if output_format == "json":
        emit_json(report.model_dump(mode="json"))
    else:
        console.print(
            f"[bold]Graph Shape[/bold] — {report.nodes} nodes, {report.edges} edges"
        )
        roles = ", ".join(f"{name}={n}" for name, n in report.node_roles.items())
        console.print(f"  roles: {escape(roles)}")
        if report.scan.truncated:
            console.print(f"  [red]truncated[/red] {report.scan.note}", soft_wrap=True)
        console.print()
        _print_graph_types(report)
        console.print()
        _print_graph_collisions(report.collisions)
        console.print()
        _print_graph_degree(report.degree)
        console.print()
        _print_graph_isolation(report.isolation)
        console.print()
        _print_graph_referents(report.referents)
        console.print()
        _print_graph_documents(report.documents)
        if report.edge_types:
            console.print()
            edges = ", ".join(
                f"{name}({count})"
                for name, count in list(report.edge_types.items())[:12]
            )
            console.print(f"[bold]Edge kinds[/bold]: {escape(edges)}")

    # Below the format branch, deliberately (#437): a truncated census is the
    # same fact on both surfaces, and an exit reachable from one arm only is
    # how the machine surface ends up reporting success for a failed read.
    if report.status == "truncated":
        raise typer.Exit(EXIT_STORE)


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{value:.0%}"


def _print_trend_table(report: TrendReport) -> None:
    """The weekly series as one compact table, build changes listed under it."""
    console.print(
        f"[bold]Weekly trend[/bold]: {report.window.weeks} ISO weeks to "
        f"{report.window.end:%Y-%m-%d} ({escape(report.status)}). Leading "
        "indicators only; the holdout outcome is sealed and not read.",
        soft_wrap=True,
    )
    table = Table(box=None, pad_edge=False, padding=(0, 1), header_style="bold")
    table.add_column("week", no_wrap=True)
    for name in (
        "packs",
        "adopt",
        "follow",
        "useful",
        "unhelp",
        "attrib",
        "cited",
        "cap rej",
        "prec",
    ):
        table.add_column(name, justify="right", no_wrap=True)
    for week in report.weeks:
        marks = ("*" if week.partial else "") + ("!" if week.truncated else "")
        table.add_row(
            escape(week.week + marks),
            str(week.packs),
            _pct(week.retrieval_adoption.adoption),
            _pct(week.follow_up.follow_up_rate),
            _pct(week.pack_value.useful_token_fraction),
            _pct(week.pack_value.unhelpful_token_fraction),
            _pct(week.serve_attribution.pack_attribution_rate),
            _pct(week.judged_outcomes.cited_share),
            _pct(week.write_health.capture_rejection_rate),
            str(week.precedents.precedent_items_served),
        )
    console.print(table)
    console.print("  * partial week   ! scan hit its cap   - nothing to rate")
    for week in report.weeks:
        commits = ", ".join(c or "unidentified" for c in week.commits) or "-"
        console.print(
            f"  {escape(week.week)} commits: {escape(commits)}", soft_wrap=True
        )
    for build in report.builds:
        console.print(
            f"  build {escape(build.label)}: {build.packs} packs, first served "
            f"{escape(build.first_seen_week)} ({build.first_seen:%Y-%m-%d})",
            soft_wrap=True,
        )
    if report.graph_shape is not None:
        graph = report.graph_shape
        console.print(
            f"[bold]Graph shape[/bold]: {graph.nodes} nodes, {graph.edges} edges, "
            f"semantic edges {_pct(graph.semantic_edge_share)}, isolated nodes "
            f"{_pct(graph.isolated_node_share)}",
            soft_wrap=True,
        )
    for week in report.weeks:
        for note in week.truncation_notes:
            console.print(
                f"  [red]{escape(week.week)}[/red] {escape(note)}", soft_wrap=True
            )
    for omission in report.omitted:
        console.print(
            f"  not included, {escape(omission.metric)}: {escape(omission.reason)}",
            soft_wrap=True,
        )


@analyze_app.command("trend")
def trend(
    weeks: int = typer.Option(
        8, "--weeks", help="ISO weeks to report, 1 to 26, oldest first."
    ),
    until: str | None = typer.Option(
        None,
        "--until",
        help="End of the window (exclusive), an ISO date or time in UTC; default now.",
    ),
    limit: int = typer.Option(
        DEFAULT_SCAN_LIMIT, "--limit", help="Per-event-type scan cap, per week."
    ),
    output_format: str = typer.Option(
        "text", "--format", help="Output format: text, json or markdown."
    ),
) -> None:
    """Weekly leading-indicator series, split at build boundaries.

    Composes the existing readers (pack value, serve attribution, judged
    outcomes, write health, retrieval adoption, serving builds) windowed to
    each ISO week, adds follow-up retrieval and precedents served, and ends
    with one graph-shape row. The pack holdout's outcome is sealed until its
    pre-registered horizon and is not read here: no covariate, no arm split.

    Read-only. Exits ``EXIT_VALIDATION`` for a bad ``--weeks`` or ``--until``
    and ``EXIT_STORE`` when any week's scan, or the graph read, hit its cap,
    on every ``--format``, because a truncated series is a shorter series.
    """
    from trellis.analyze.trend import (  # noqa: PLC0415
        STATUS_TRUNCATED,
        TrendError,
        parse_until,
        render_markdown,
        summarize_trend,
    )

    try:
        report = summarize_trend(
            get_event_log(),
            get_graph_store(),
            weeks=weeks,
            until=parse_until(until),
            limit=limit,
        )
    except TrendError as exc:
        if output_format == "json":
            emit_json({"status": "error", "message": str(exc)})
        else:
            console.print(f"[red]{escape(str(exc))}[/red]", soft_wrap=True)
        raise typer.Exit(code=EXIT_VALIDATION) from exc

    if output_format == "json":
        emit_json(report.model_dump(mode="json"))
    elif output_format == "markdown":
        emit_machine_text(render_markdown(report))
    else:
        _print_trend_table(report)

    # Below the format branch, deliberately (#437): one fact, one exit.
    if report.status == STATUS_TRUNCATED:
        raise typer.Exit(EXIT_STORE)


# ---------------------------------------------------------------------------
# Learning Candidates (H2.3 — operator surface for the promote half)
# ---------------------------------------------------------------------------


@analyze_app.command("learning-candidates")
def learning_candidates(
    output_dir: Path | None = typer.Option(  # noqa: B008 - typer option default
        None,
        "--output-dir",
        "-o",
        help=(
            "Directory for the candidates JSON + decisions template. "
            "Created if it doesn't exist. Defaults to "
            "TRELLIS_LEARNING_ARTIFACTS_DIR when set, else <data_dir>/learning: "
            "the directory the API's Review queue reads."
        ),
    ),
    days: int = typer.Option(30, help="Days of EventLog history to scan"),
    min_support: int = typer.Option(
        2,
        "--min-support",
        help=(
            "Minimum times an item must appear in graded packs, within one "
            "intent family, to score as a candidate for that family"
        ),
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
    no_meta_trace: bool = typer.Option(
        False,
        "--no-meta-trace",
        help="Skip recording this run as a meta-Activity (Item 6 Phase 2).",
    ),
) -> None:
    """Score the EventLog into learning candidates for human review.

    Joins ``PACK_ASSEMBLED`` + ``FEEDBACK_RECORDED`` events into
    learning observations, scores them against the promote /
    investigate-noise thresholds, and writes two artifacts to
    ``--output-dir``:

      * ``intent_learning_candidates.json`` — the scored report.
      * ``promotion_decisions.template.json`` — a blank approval form.
        Edit this file and set ``approved: true`` on candidates you
        want to promote, then pass it to ``trellis curate
        promote-learning``.

    ``--format json`` adds ``by_recommendation_type`` (a count per
    ``recommendation_type``; a type with no candidate is absent) and
    ``promotion_ready_count``; the text form prints the same.
    ``promotion_ready_count`` counts the candidates this run lists that
    pass ``is_promotion_ready``, the one predicate ``trellis curate
    review-ready`` selects through: ``promote_guidance`` with at least one
    helpful citation and none unhelpful. It is a count of the list written by
    *this* run, so ``--min-support`` and ``--days`` change it, and it
    is not what ``promote-learning`` would act on. That command plans a
    promotion for any ``promote_*`` candidate you approve,
    ``promote_precedent`` included, while ``review-ready`` also refuses a
    candidate already promoted or contradicted by a noise candidate under
    another intent family.

    Promotes nothing; the promote step does that after a human review pass.
    Not a pure read: besides the two artifacts, a run records itself as a
    meta-Activity in the graph unless ``--no-meta-trace`` is passed.
    """
    output_dir = _resolve_learning_output_dir(output_dir)
    event_log = get_event_log()
    document_store = get_document_store()
    registry = _build_learning_registry_or_exit()
    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.learning-candidates",
        disabled=no_meta_trace,
    ) as _meta_record:
        observations = build_learning_observations_from_event_log(event_log, days=days)
        report = analyze_learning_observations(
            observations=observations,
            registry=registry,
            min_support=min_support,
            artifacts_root=output_dir,
        )
        # ``document_store`` lets the write apply the readable-name
        # fallback (#845) before it computes ``report["promotion_ready"]`` —
        # see ``write_learning_review_artifacts``.
        paths = write_learning_review_artifacts(
            report=report, output_dir=output_dir, document_store=document_store
        )
        if _meta_record.enabled and report.get("candidate_count", 0) > 0:
            _meta_record.produced_finding(
                f"learning-candidates-d{days}-m{min_support}",
                finding_type="LearningCandidatesReport",
            )

    # Counted over the very list both surfaces print, after the artifact write
    # (which only renames candidates), so the breakdown cannot describe a
    # different set than the one listed.
    breakdown = summarize_learning_candidates(report["candidates"])

    if output_format == "json":
        print(
            json.dumps(
                {
                    "status": "ok",
                    "observation_count": report["observation_count"],
                    "candidate_count": report["candidate_count"],
                    "by_recommendation_type": breakdown["by_recommendation_type"],
                    "promotion_ready_count": breakdown["promotion_ready_count"],
                    "candidates_path": paths["candidates_path"],
                    "decisions_template_path": paths["decisions_template_path"],
                    "candidates": report["candidates"],
                }
            )
        )
        return

    console.print(
        f"[bold]Learning Candidates Report[/bold] (last {days} days, "
        f"min_support={min_support})"
    )
    console.print(f"  Observations scanned: {report['observation_count']}")
    console.print(f"  Candidates generated: {report['candidate_count']}")
    console.print(f"  Candidates JSON: [cyan]{escape(paths['candidates_path'])}[/cyan]")
    console.print(
        f"  Decisions template: [cyan]{escape(paths['decisions_template_path'])}[/cyan]"
    )
    if breakdown["by_recommendation_type"]:
        by_type = ", ".join(
            f"{name} {count}"
            for name, count in breakdown["by_recommendation_type"].items()
        )
        # ``soft_wrap`` so a long type list stays one copyable line instead of
        # being broken at the console width.
        console.print(
            f"  By recommendation: {escape(by_type)}", soft_wrap=True, highlight=False
        )
    promotion_ready_count = breakdown["promotion_ready_count"]
    noun = "candidate" if promotion_ready_count == 1 else "candidates"
    if promotion_ready_count:
        # Surfacing only (#845) — nothing here promotes anything.
        console.print(
            f"  {promotion_ready_count} {noun} promotion-ready — review with "
            "[bold]trellis curate promote-learning[/bold] or the Review tab"
        )
    else:
        console.print(f"  0 {noun} promotion-ready")

    if not report["candidates"]:
        console.print()
        console.print(
            "[dim]No candidates met the threshold. Either no graded packs "
            "in this window, or no item appeared often enough to score. "
            "Lower --min-support or wait for more feedback.[/dim]"
        )
        return

    console.print()
    table = Table(title="Candidates by Recommendation")
    table.add_column("Candidate ID", style="cyan", max_width=24)
    table.add_column("Recommendation", style="bold")
    table.add_column("Item type", style="dim")
    table.add_column("Served", justify="right")
    table.add_column("Success rate", justify="right")
    table.add_column("Retry rate", justify="right")
    for candidate in report["candidates"]:
        metrics = candidate["metrics"]
        rec_style = (
            "green"
            if candidate["recommendation_type"].startswith("promote_")
            else "yellow"
        )
        # ``retry_rate`` is ``None`` whenever no feedback event in the
        # window reported ``had_retry`` at all (scoring.py's
        # ``metrics_coverage``) — a sparse-signal fact, not a zero. Render
        # "n/a" rather than formatting ``None`` as a percentage.
        retry_rate = metrics["retry_rate"]
        table.add_row(
            escape(candidate["candidate_id"]),
            f"[{rec_style}]{escape(candidate['recommendation_type'])}[/{rec_style}]",
            escape(str(candidate.get("item_type") or "-")),
            str(metrics["times_served"]),
            f"{metrics['success_rate']:.1%}",
            "n/a" if retry_rate is None else f"{retry_rate:.1%}",
        )
    console.print(table)
    console.print()
    console.print(
        "[dim]Edit the decisions template to approve promotions, then run "
        "[bold]trellis curate promote-learning[/bold] with both files.[/dim]"
    )


# ---------------------------------------------------------------------------
# Schema Evolution — well-known promotion candidates (self-improvement item 5)
# ---------------------------------------------------------------------------
#
# Note: ``_InMemoryParameterStore`` is defined once at the top of this module
# (originally added for the learning-candidates path in Item 3). The
# schema-evolution registry reuses it — keeping a single in-process
# ParameterStore implementation avoids the merge-time duplication we saw
# when Items 3 and 5 landed in parallel.


def _build_schema_evolution_registry() -> ParameterRegistry:
    """Construct a ParameterRegistry for ``learning.schema_evolution``.

    Resolution order:

    1. Persistent ParameterStore from the configured registry, if an
       active snapshot exists for the schema-evolution component and
       carries every key in :data:`SCHEMA_EVOLUTION_SEED_DEFAULTS`.
    2. In-memory snapshot seeded with the recommended defaults
       (count=500, distinct extractors=2, distinct domains=2,
       signal_quality=standard, window=7d, cooldown=7d). One WARN log
       line so operators notice they're running unseeded.
    """
    persistent_store = get_parameter_store()
    persistent_registry = ParameterRegistry(persistent_store)
    persistent_snapshot = persistent_registry.get_values(
        ParameterScope(component_id=SCHEMA_EVOLUTION_PARAM_COMPONENT_ID)
    )
    if all(k in persistent_snapshot for k in SCHEMA_EVOLUTION_SEED_DEFAULTS):
        return persistent_registry

    logger.warning(
        "schema_evolution.parameter_registry.seeded_defaults",
        component=SCHEMA_EVOLUTION_PARAM_COMPONENT_ID,
        defaults=dict(SCHEMA_EVOLUTION_SEED_DEFAULTS),
        remediation=(
            "seed via ParameterStore.put() with a ParameterSet "
            "containing the keys in "
            "trellis.learning.RECOMMENDED_SEED_VALUES"
        ),
    )
    store = _InMemoryParameterStore()
    store.put(
        ParameterSet(
            scope=ParameterScope(component_id=SCHEMA_EVOLUTION_PARAM_COMPONENT_ID),
            values=dict(SCHEMA_EVOLUTION_SEED_DEFAULTS),
            source="cli:analyze",
            notes="seeded by trellis_cli.analyze._build_schema_evolution_registry",
        )
    )
    return ParameterRegistry(store=store)


@analyze_app.command("schema-evolution")
def schema_evolution(
    kinds: str = typer.Option(
        "entity_type,edge_kind",
        "--kinds",
        help=(
            "Comma-separated subset of candidate kinds to analyze. "
            "Choices: 'entity_type', 'edge_kind'."
        ),
    ),
    no_emit: bool = typer.Option(
        False,
        "--no-emit",
        help=(
            "Dry-run: surface candidates without emitting "
            "WELL_KNOWN_CANDIDATE events to the EventLog."
        ),
    ),
    strict: bool = typer.Option(
        False,
        "--strict",
        help=(
            "Exit non-zero (code 1) when any new candidate is surfaced. "
            "Useful for CI gates that want to flag potential schema growth."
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
    """Surface open-string types eligible for canonical promotion.

    Reads the GraphStore for current ``node_type`` / ``edge_type``
    values, joins them against the EventLog's ``MUTATION_EXECUTED``
    history, and reports values that crossed the operator-tunable
    promotion thresholds (count, distinct extractors, distinct domains,
    signal quality, evidence window). Surfaced candidates are emitted
    as ``WELL_KNOWN_CANDIDATE`` events unless ``--no-emit`` is set.

    The loop is **surface-only** — it never auto-mutates
    :mod:`trellis.schemas.well_known`. The promotion path is a
    human-authored ADR amendment; use ``trellis admin
    draft-promotion-adr <candidate_id>`` to scaffold one.

    See ``docs/design/adr-well-known-promotion-loop.md``.
    """
    parsed_kinds = tuple(k.strip() for k in kinds.split(",") if k.strip())
    valid_kinds = {"entity_type", "edge_kind"}
    invalid = [k for k in parsed_kinds if k not in valid_kinds]
    if invalid:
        msg = (
            f"--kinds: invalid value(s) {invalid!r}; choose from {sorted(valid_kinds)}"
        )
        raise typer.BadParameter(msg)

    graph_store = get_graph_store()
    event_log = get_event_log()
    registry = _build_schema_evolution_registry()

    with wrap_cli_meta_analysis(
        agent_suffix="analyze",
        analyzer_name="cli.analyze.schema-evolution",
        disabled=no_meta_trace,
    ) as _meta_record:
        candidates = analyze_well_known_candidates(
            graph_store=graph_store,
            event_log=event_log,
            registry=registry,
            candidate_kinds=parsed_kinds,  # type: ignore[arg-type]
            emit_events=not no_emit,
        )
        if _meta_record.enabled:
            for cand in candidates:
                _meta_record.produced_finding(
                    cand.candidate_id,
                    finding_type="WellKnownCandidate",
                )

    if output_format == "json":
        print(
            json.dumps(
                {
                    "status": "ok",
                    "candidate_count": len(candidates),
                    "emitted": (not no_emit) and len(candidates) > 0,
                    "candidates": [c.to_event_payload() for c in candidates],
                }
            )
        )
    else:
        mode = "DRY-RUN" if no_emit else "EMIT"
        console.print(
            f"[bold]Schema-evolution candidates[/bold]  ({mode})  "
            f"{len(candidates)} surfaced"
        )
        if not candidates:
            console.print(
                "[dim]No open-string types crossed the promotion thresholds. "
                "Adjust thresholds via the ParameterRegistry "
                f"('{SCHEMA_EVOLUTION_PARAM_COMPONENT_ID}' component) if this is "
                "unexpected.[/dim]"
            )
        else:
            table = Table(title="Promotion Candidates")
            table.add_column("Kind", style="cyan")
            table.add_column("Open string", style="bold")
            table.add_column("Count", justify="right")
            table.add_column("Extractors", justify="right")
            table.add_column("Domains", justify="right")
            table.add_column("Suggested", style="green")
            table.add_column("candidate_id", style="dim")
            for c in candidates:
                suggested = c.suggested_canonical_name
                if c.naming_collision:
                    suggested = f"[yellow]{suggested}[/yellow]"
                table.add_row(
                    c.candidate_kind,
                    c.open_string_value,
                    str(c.count),
                    str(len(c.distinct_extractors)),
                    str(len(c.distinct_domains)),
                    suggested,
                    escape(c.candidate_id),
                )
            console.print(table)
            for c in candidates:
                if c.notes:
                    console.print(
                        f"[dim]{escape(c.candidate_id)}: {'; '.join(c.notes)}[/dim]"
                    )

    if strict and candidates:
        raise typer.Exit(code=EXIT_INTERNAL)


from trellis_cli.analyze_pack_judge import register as _reg_judge  # noqa: E402

_reg_judge(analyze_app)

from trellis_cli.analyze_intent_families import (  # noqa: E402
    register as _reg_intent_families,
)

_reg_intent_families(analyze_app)

from trellis_cli.analyze_session_repeats import (  # noqa: E402
    register as _reg_session_repeats,
)

_reg_session_repeats(analyze_app)

from trellis_cli.analyze_near_duplicates import (  # noqa: E402
    register as _reg_near_duplicates,
)

_reg_near_duplicates(analyze_app)

from trellis_cli.analyze_pack_scenario import (  # noqa: E402
    register as _reg_pack_scenario,
)

_reg_pack_scenario(analyze_app)
