"""``analyze apply-noise-tags`` reports the noise-lift cut-off (#1456).

Keys and counts only.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

import trellis.retrieve.effectiveness as eff_mod
from tests.cli_output import plain
from trellis.classify.demotion_gate import CITATION_SCOPE_ENV
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

runner = CliRunner()

ITEM = "capture:lifted"


@pytest.fixture(autouse=True)
def temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    monkeypatch.delenv(CITATION_SCOPE_ENV, raising=False)
    _reset_registry()
    return StoreRegistry(stores_dir=stores_dir)


def _seed(registry: StoreRegistry, *, lifts: int = 1) -> None:
    """Five unhelpful citations of one item, then ``lifts`` lift events."""
    registry.knowledge.document_store.put(ITEM, "synthetic body", {})
    log = registry.operational.event_log
    for n in range(5):
        pack_id = f"pack-{n}"
        log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={"injected_item_ids": [ITEM]},
        )
        log.emit(
            EventType.FEEDBACK_RECORDED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "pack_id": pack_id,
                "success": False,
                "unhelpful_item_ids": [ITEM],
            },
        )
    for n in range(lifts):
        log.emit(
            EventType.CONTENT_TAGS_NOISE_LIFTED,
            source="test",
            entity_id=f"cmd-{n}",
            entity_type="content_tags_lift",
            payload={"doc_id": ITEM, "doc_lifted": True, "lifted_chunk_ids": []},
        )
    registry.close()


def test_json_and_text_report_the_cut_off(temp_stores: StoreRegistry) -> None:
    _seed(temp_stores)
    as_json = runner.invoke(app, ["analyze", "apply-noise-tags", "--format", "json"])
    assert as_json.exit_code == 0, as_json.output
    report = json.loads(as_json.stdout.strip())
    assert report["noise_tags_written"] == 0
    assert report["noise_lifts_read"] == 1
    assert report["noise_lift_scan_truncated"] is False
    screen = report["demotion_screen"]
    assert screen["refused_by_reason"] == {"citations_predate_noise_lift": 1}
    assert screen["scope_comparison"]["unhelpful_predate_noise_lift"] == 5
    (decision,) = screen["decisions"]
    assert decision["unhelpful_predate_noise_lift"] == 5

    text = runner.invoke(app, ["analyze", "apply-noise-tags"])
    assert text.exit_code == 0, text.output
    out = plain(text.stdout)
    assert "citations_predate_noise_lift: 1" in out
    assert "TRUNCATED" not in out


def test_a_truncated_lift_read_is_said_in_text(
    temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(temp_stores, lifts=2)
    monkeypatch.setattr(eff_mod, "NOISE_LIFT_SCAN_LIMIT", 1)
    text = runner.invoke(app, ["analyze", "context-effectiveness"])
    assert text.exit_code == 0, text.output
    assert "TRUNCATED" in plain(text.stdout)
    as_json = runner.invoke(
        app, ["analyze", "context-effectiveness", "--format", "json"]
    )
    assert json.loads(as_json.stdout.strip())["noise_lift_scan_truncated"] is True


def test_apply_noise_tags_text_prints_the_cut_off_and_a_truncated_read(
    temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(temp_stores, lifts=2)
    monkeypatch.setattr(eff_mod, "NOISE_LIFT_SCAN_LIMIT", 1)
    text = runner.invoke(app, ["analyze", "apply-noise-tags"])
    assert text.exit_code == 0, text.output
    out = plain(text.stdout)
    assert "Noise lifts read: 1;" in out
    assert "(not counted): 5" in out
    assert "TRUNCATED" in out
