"""``trellis analyze health`` reports a capture judge outage (#1329)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.main import app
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
