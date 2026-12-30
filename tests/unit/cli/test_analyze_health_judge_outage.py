"""``trellis analyze health`` reports a capture judge outage (#1329)."""

from __future__ import annotations

import io
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.ops.capture_coverage import CaptureCoverageReport, CaptureFunnel
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli import analyze as analyze_cli
from trellis_cli.main import app
from trellis_cli.output import build_console
from trellis_cli.stores import _reset_registry

runner = CliRunner()


@pytest.fixture(autouse=True)
def temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    _reset_registry()
    return StoreRegistry(stores_dir=stores_dir)


def _sweep(registry: StoreRegistry, at: datetime, **payload: object) -> None:
    registry.operational.event_log.append(
        Event(
            event_type=EventType.CAPTURE_SWEEP_COMPLETED,
            source="worker:session-capture",
            entity_id="capture:claude-code",
            entity_type="capture_sweep",
            occurred_at=at,
            recorded_at=at,
            payload={"dry_run": False, **payload},
        )
    )


def _outage_after_a_good_week(registry: StoreRegistry) -> None:
    now = datetime.now(tz=UTC)
    _sweep(
        registry,
        now - timedelta(days=2),
        sessions_triggered=20,
        sessions_with_memory=17,
    )
    _sweep(
        registry,
        now - timedelta(hours=1),
        sessions_triggered=0,
        sessions_judge_unavailable=9,
        sessions_judge_unavailable_by_reason={"billing": 9},
        sessions_with_memory=0,
    )


def test_json_names_the_outage_and_warns(temp_stores: StoreRegistry) -> None:
    _outage_after_a_good_week(temp_stores)

    result = runner.invoke(app, ["analyze", "health", "--format", "json"])

    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["status"] == "warn"
    assert data["capture"]["state"] == "degraded"
    assert data["capture"]["judge_outage"] is True
    assert data["capture"]["judge_outage_cause"] == "billing"
    assert data["capture"]["funnel"]["sessions_judge_unavailable_by_reason"] == {
        "billing": 9
    }
    assert any("judge outage" in reason for reason in data["reasons"])


def test_text_prints_the_outage_and_the_by_reason_line(
    temp_stores: StoreRegistry,
) -> None:
    _outage_after_a_good_week(temp_stores)

    result = runner.invoke(app, ["analyze", "health"])

    assert result.exit_code == 0, result.output
    text = plain(result.stdout)
    assert "judge outage" in text
    assert "judge down by reason: 9 billing" in text


def test_exit_code_does_not_depend_on_format(temp_stores: StoreRegistry) -> None:
    _outage_after_a_good_week(temp_stores)

    text = runner.invoke(app, ["analyze", "health"])
    as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

    assert text.exit_code == as_json.exit_code


# --- the capture section's own lines ------------------------------------------
#
# ``analyze health`` also prints every warn reason, and the outage's reason
# carries the same text as ``degraded_reason``. An end-to-end assertion that
# the text appears somewhere is satisfied by that reasons line alone, so these
# render the capture section by itself, at a width that never wraps.

#: Markup and an emoji shortcode, as a payload's per-reason key could carry.
_HOSTILE = "judge outage: dominant cause: [red]boom[/red] :smile:, 9 of 9"


def _render_capture(
    monkeypatch: pytest.MonkeyPatch, report: CaptureCoverageReport
) -> list[str]:
    buffer = io.StringIO()
    monkeypatch.setattr(
        analyze_cli, "console", build_console(file=buffer, width=10_000)
    )
    analyze_cli._print_capture_coverage(report)
    return plain(buffer.getvalue()).splitlines()


def test_a_measured_rate_with_an_outage_prints_the_degraded_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = CaptureCoverageReport(
        window_days=7,
        state="degraded",
        eligible_sessions=20,
        sessions_with_memory=17,
        capture_rate=0.85,
        judge_outage=True,
        degraded_reason="judge outage: the most recent capture sweep failed",
    )
    lines = _render_capture(monkeypatch, report)
    assert lines[0].startswith("  Capture: 17/20 eligible sessions")
    assert "    degraded judge outage: the most recent capture sweep failed" in lines


@pytest.mark.parametrize("rate", [None, 0.85])
def test_a_payload_derived_cause_prints_literally(
    monkeypatch: pytest.MonkeyPatch, rate: float | None
) -> None:
    """Rich would eat ``[red]`` and turn ``:smile:`` into an emoji."""
    report = CaptureCoverageReport(
        window_days=7,
        state="degraded",
        eligible_sessions=20 if rate else 0,
        sessions_with_memory=17 if rate else 0,
        capture_rate=rate,
        judge_outage=True,
        degraded_reason=_HOSTILE,
    )
    lines = _render_capture(monkeypatch, report)
    assert any(line.endswith(_HOSTILE) for line in lines[1:]), lines


def test_a_payload_derived_note_prints_literally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    notes = [
        "3 session(s) left unjudged ([red]boom[/red] 3, :smile: 1)",
        "2 more ([bold]bang[/bold] 2, :fire: 1)",
    ]
    report = CaptureCoverageReport(
        window_days=7,
        state="measured",
        eligible_sessions=20,
        sessions_with_memory=17,
        capture_rate=0.85,
        notes=notes,
    )
    lines = _render_capture(monkeypatch, report)
    for note in notes:
        assert f"    {note}" in lines


def test_a_hostile_cause_from_a_sweep_payload_reaches_the_text_report(
    temp_stores: StoreRegistry,
) -> None:
    """End to end: the per-reason key is the text the escaping protects."""
    now = datetime.now(tz=UTC)
    _sweep(
        temp_stores,
        now - timedelta(hours=1),
        sessions_triggered=0,
        sessions_judge_unavailable=9,
        sessions_judge_unavailable_by_reason={"[red]boom[/red]": 9},
        sessions_with_memory=0,
    )
    result = runner.invoke(app, ["analyze", "health", "--format", "json"])
    data = json.loads(result.stdout)
    assert data["capture"]["judge_outage_cause"] == "[red]boom[/red]"
    assert "[red]boom[/red]" in data["capture"]["degraded_reason"]


@pytest.mark.parametrize("refused", [0, 3])
def test_refused_supersessions_get_a_line_only_when_there_are_some(
    monkeypatch: pytest.MonkeyPatch, refused: int
) -> None:
    """#1457: the funnel's refusal count is shown, and silent at zero."""
    report = CaptureCoverageReport(
        window_days=7,
        state="measured",
        eligible_sessions=20,
        sessions_with_memory=10,
        capture_rate=0.5,
        funnel=CaptureFunnel(sweeps=2, supersessions_refused=refused),
    )
    lines = [ln for ln in _render_capture(monkeypatch, report) if "supersession" in ln]
    assert len(lines) == (1 if refused else 0)
    if refused:
        assert f"{refused} refused" in lines[0]
