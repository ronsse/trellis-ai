"""An unusable ``TRELLIS_GRAPH_SEED_NAMESPACES`` is visible on two CLI reports.

A pack built with the default seed namespaces, because the configured list
was unusable, carries ``graph_seed_namespaces_state`` =
``invalid_fallback_default`` on its axes and its ``PACK_ASSEMBLED`` row.
``trellis retrieve pack`` prints one line when its own pack carries it, and
``trellis analyze value`` counts the packs in the window that did
(``graph_seed_namespaces_fallback_packs``), printing one line when any did.
Neither line appears otherwise. JSON gains a key only.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.retrieve import builder_factory, pack_value
from trellis.retrieve.builder_factory import (
    GRAPH_SEED_NAMESPACES_ENV,
    GRAPH_SEED_NAMESPACES_INVALID,
    GRAPH_SEEDING_ENV,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

runner = CliRunner()

#: Wide enough that no report line wraps, so one line is one line.
_WIDE = {"COLUMNS": "250"}

_STATE_KEY = "graph_seed_namespaces_state"


@pytest.fixture(autouse=True)
def _temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    monkeypatch.delenv(GRAPH_SEEDING_ENV, raising=False)
    monkeypatch.delenv(GRAPH_SEED_NAMESPACES_ENV, raising=False)
    _reset_registry()
    return StoreRegistry(stores_dir=stores_dir)


def _marker_lines(output: str) -> list[str]:
    return [line for line in plain(output).splitlines() if _STATE_KEY in line]


def test_the_value_report_spells_the_builder_marker() -> None:
    assert (
        pack_value.GRAPH_SEED_NAMESPACES_FALLBACK_STATE
        == builder_factory.GRAPH_SEED_NAMESPACES_INVALID
    )


class TestRetrievePack:
    def _pack(self, *extra: str) -> Any:
        return runner.invoke(
            app,
            ["retrieve", "pack", "--intent", "deploy the widget", *extra],
            env=_WIDE,
        )

    def test_a_fallback_pack_prints_one_line(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,bogus")
        result = self._pack()
        assert result.exit_code == 0, result.output
        lines = _marker_lines(result.output)
        assert len(lines) == 1
        assert GRAPH_SEED_NAMESPACES_INVALID in lines[0]

    def test_the_json_axes_carry_the_state(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,bogus")
        result = self._pack("--format", "json")
        assert result.exit_code == 0, result.output
        body = json.loads(result.stdout)
        assert body["axes"][_STATE_KEY] == GRAPH_SEED_NAMESPACES_INVALID

    @pytest.mark.parametrize("value", [None, "domain"])
    def test_no_line_without_the_state(
        self, monkeypatch: pytest.MonkeyPatch, value: str | None
    ) -> None:
        if value is not None:
            monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, value)
        result = self._pack()
        assert result.exit_code == 0, result.output
        assert _marker_lines(result.output) == []


def _emit_pack(registry: StoreRegistry, pack_id: str, state: str | None) -> None:
    payload: dict[str, Any] = {
        "intent_family": "general_context",
        "injected_items": [
            {
                "item_id": f"{pack_id}_a",
                "item_type": "document",
                "strategy_source": "keyword",
                "estimated_tokens": 10,
                "rank": 0,
            }
        ],
    }
    if state is not None:
        payload[_STATE_KEY] = state
    registry.operational.event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload=payload,
    )


class TestAnalyzeValue:
    def _value(self, *extra: str) -> Any:
        return runner.invoke(
            app, ["analyze", "value", "--no-meta-trace", *extra], env=_WIDE
        )

    def test_counts_fallback_packs_in_json_and_prints_one_line(
        self, _temp_stores: StoreRegistry
    ) -> None:
        _emit_pack(_temp_stores, "p0", GRAPH_SEED_NAMESPACES_INVALID)
        _emit_pack(_temp_stores, "p1", GRAPH_SEED_NAMESPACES_INVALID)
        _emit_pack(_temp_stores, "p2", None)
        _emit_pack(_temp_stores, "p3", "some_later_state")
        result = self._value("--format", "json")
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout)
        assert data["graph_seed_namespaces_fallback_packs"] == 2
        text = self._value()
        assert text.exit_code == 0, text.output
        lines = _marker_lines(text.output)
        assert len(lines) == 1
        assert "2" in lines[0].split()

    def test_zero_and_no_line_when_no_pack_fell_back(
        self, _temp_stores: StoreRegistry
    ) -> None:
        _emit_pack(_temp_stores, "p0", None)
        result = self._value("--format", "json")
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout)["graph_seed_namespaces_fallback_packs"] == 0
        text = self._value()
        assert text.exit_code == 0, text.output
        assert _marker_lines(text.output) == []
