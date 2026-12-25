"""``trellis analyze context-effectiveness`` shows both citation scopes.

The read-only dry run of ``apply-noise-tags``: demoted under ``all``, under
``own_project``, the difference both ways and the unhelpful citations split
by side. Asserted on counts, ids and keys, not on wording.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.classify.demotion_gate import CITATION_SCOPE_ENV
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

runner = CliRunner()

ALPHA = "alpha-svc"
BETA = "beta-svc"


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


def _record(project: str | None) -> dict[str, Any] | None:
    if project is None:
        return None
    return {"raw": project, "resolved": project, "how": "exact"}


def _seed(registry: StoreRegistry) -> None:
    """Foreign, same-project and unknown-side citations on three captures."""
    docs = registry.knowledge.document_store
    for item_id in ("capture:foreign", "capture:same"):
        docs.put(item_id, "synthetic body", {"domain_resolution": _record(ALPHA)})
    docs.put("capture:unrecorded", "synthetic body", {})
    log = registry.operational.event_log
    citations = [
        ("capture:foreign", BETA),
        ("capture:foreign", BETA),
        ("capture:same", ALPHA),
        ("capture:same", ALPHA),
        ("capture:unrecorded", BETA),
        ("capture:unrecorded", BETA),
    ]
    for n, (item_id, project) in enumerate(citations):
        pack_id = f"pack-{n}"
        log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "injected_item_ids": [item_id],
                "domain": project,
                "domain_resolution": _record(project),
            },
        )
        log.emit(
            EventType.FEEDBACK_RECORDED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "pack_id": pack_id,
                "success": False,
                "rating": 0.0,
                "unhelpful_item_ids": [item_id],
            },
        )
    registry.close()


@pytest.mark.parametrize("scope", ["all", "own_project"])
def test_json_carries_both_scopes(
    temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch, scope: str
) -> None:
    _seed(temp_stores)
    monkeypatch.setenv(CITATION_SCOPE_ENV, scope)
    result = runner.invoke(
        app, ["analyze", "context-effectiveness", "--format", "json"]
    )
    assert result.exit_code == 0, result.output
    screen = json.loads(result.stdout.strip())["demotion_screen"]
    assert screen["citation_scope"] == scope
    cmp = screen["scope_comparison"]
    assert sorted(cmp["demoted_under_all"]) == [
        "capture:foreign",
        "capture:same",
        "capture:unrecorded",
    ]
    assert sorted(cmp["demoted_under_own_project"]) == [
        "capture:same",
        "capture:unrecorded",
    ]
    assert cmp["demoted_only_under_all"] == ["capture:foreign"]
    assert cmp["demoted_only_under_own_project"] == []
    assert (
        cmp["unhelpful_citations"],
        cmp["unhelpful_same_project"],
        cmp["unhelpful_foreign_project"],
        cmp["unhelpful_unknown_side"],
    ) == (6, 2, 2, 2)
    expected = cmp[
        "demoted_under_all" if scope == "all" else "demoted_under_own_project"
    ]
    assert screen["admitted"] == expected


def test_text_prints_the_difference_ids_and_counts(
    temp_stores: StoreRegistry,
) -> None:
    _seed(temp_stores)
    result = runner.invoke(app, ["analyze", "context-effectiveness"])
    assert result.exit_code == 0, result.output
    text = plain(result.stdout)
    # Every candidate is listed once already; the one id demoted only under
    # ``all`` is listed once more, in the difference.
    assert text.count("capture:foreign") == text.count("capture:same") + 1
    assert text.count("capture:unrecorded") == text.count("capture:same")
    assert "6" in re.findall(r"\d+", text)


def test_exit_code_does_not_depend_on_format(temp_stores: StoreRegistry) -> None:
    _seed(temp_stores)
    text = runner.invoke(app, ["analyze", "context-effectiveness"])
    as_json = runner.invoke(
        app, ["analyze", "context-effectiveness", "--format", "json"]
    )
    assert text.exit_code == as_json.exit_code == 0


@pytest.mark.parametrize("dry_run", [True, False])
def test_curate_noise_stage_dry_run_matches_live_under_own_project(
    temp_stores: StoreRegistry, dry_run: bool
) -> None:
    """The nightly stage reads item records on both arms, so its dry run
    previews what its live run writes under ``own_project``."""
    from trellis_cli.worker import _curate_stage_noise_tags  # noqa: PLC0415

    _seed(temp_stores)
    registry = StoreRegistry(stores_dir=temp_stores.stores_dir)
    try:
        counts = _curate_stage_noise_tags(
            registry.operational.event_log,
            registry.knowledge.document_store,
            vector_store=None,
            days=30,
            dry_run=dry_run,
            skip=False,
            no_meta_trace=True,
            skipped=[],
            settings={"noise_demotion_citation_scope": "own_project"},
        )
    finally:
        registry.close()
    assert counts["noise_tagged"] == 2
