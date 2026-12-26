"""Tests for the parent-concentration block of ``trellis analyze holdout``.

Each case runs the same store state through both format arms and compares the
exit codes. The text section follows the per-build table, carries counts and
differences only and names no parent session. Every id the fixture writes is
synthetic.
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from tests.unit.analyze._holdout_fixture import MONDAY, UNTIL, HoldoutLog
from trellis.analyze import holdout_gate
from trellis.analyze.holdout_gate import HOLDOUT_READOUT_AFTER_ENV
from trellis.stores.registry import StoreRegistry
from trellis_cli.exit_codes import EXIT_OK
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

if TYPE_CHECKING:
    from click.testing import Result

runner = CliRunner()

WINDOW = ["--until", UNTIL.isoformat(), "--days", "60"]
FAST = ["--permutations", "99", "--bootstraps", "50", "--power-sims", "5"]
#: Parent session ids no output may print.
TOP = "zz-parent-top-0001"
OTHER = "zz-parent-other-0002"
SECTION = "Parent concentration (descriptive, non-decisive, no inference)"


@pytest.fixture(autouse=True)
def _temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    """Point CLI stores at a temp directory and return the registry."""
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    monkeypatch.delenv(HOLDOUT_READOUT_AFTER_ENV, raising=False)
    _reset_registry()

    return StoreRegistry(stores_dir=stores_dir)


@pytest.fixture
def log(_temp_stores: StoreRegistry) -> HoldoutLog:
    return HoldoutLog(_temp_stores.operational.event_log)


def _run(*args: str) -> tuple[Result, Result]:
    """The command in text and in JSON over the same store."""
    base = ["analyze", "holdout", *WINDOW, *FAST, "--outcome", "commits", *args]
    return runner.invoke(app, base), runner.invoke(app, [*base, "--format", "json"])


def _payload(result: Result) -> dict[str, Any]:
    return json.loads(result.stdout.strip())


def _flat(result: Result) -> str:
    return " ".join(plain(result.stdout).split())


def _seed(log: HoldoutLog) -> None:
    """Top parent: served 5, 5 and withheld 1, 1. Other: served 2, withheld 2."""
    layout = [(TOP, False, 5), (TOP, False, 5), (TOP, True, 1), (TOP, True, 1)]
    layout += [(OTHER, False, 2), (OTHER, True, 2)]
    for hour, (parent, withheld, commits) in enumerate(layout):
        log.task(
            start=MONDAY + timedelta(hours=hour),
            parent=parent,
            arms=[withheld],
            commits=commits,
        )
    log.sweep()


@pytest.mark.parametrize("extra", [[], ["--by-commit"], ["--itt"]])
def test_the_block_reaches_json_and_text_after_the_build_table(
    log: HoldoutLog, extra: list[str]
) -> None:
    _seed(log)

    text, machine = _run(*extra)

    assert text.exit_code == machine.exit_code == EXIT_OK
    block = _payload(machine)["parent_concentration"]
    assert block["top_parent"]["n"] == {"served": 2, "withheld": 2}
    assert block["top_parent"]["difference"] == pytest.approx(4.0)
    assert block["other_parents"]["difference"] == pytest.approx(0.0)
    assert block["equal_parent_weight"]["mean_difference"] == pytest.approx(2.0)
    assert block["equal_parent_weight"]["parents_both_arms"] == 2
    flat = _flat(text)
    assert SECTION in flat
    assert flat.index("re-measure") < flat.index(SECTION)
    assert flat.index(SECTION) < flat.index("Exclusions")
    if "--by-commit" in extra:
        assert flat.index("By serving build") < flat.index(SECTION)
    for parent in (TOP, OTHER):
        assert parent not in text.stdout
        assert parent not in machine.stdout


def test_a_null_figure_prints_its_reason_not_a_number(log: HoldoutLog) -> None:
    log.task(start=MONDAY, parent=TOP, arms=[False], commits=3)
    log.sweep()

    text, machine = _run()

    assert text.exit_code == machine.exit_code == EXIT_OK
    block = _payload(machine)["parent_concentration"]
    assert block["top_parent"]["difference"] is None
    assert block["top_parent"]["reason"] == "no withheld arm"
    flat = _flat(text)
    section = flat[flat.index(SECTION) : flat.index("Exclusions")]
    assert "no withheld arm" in section
    assert "no parent with analysed tasks in both arms" in section


def test_sealed_reads_print_no_block(
    log: HoldoutLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    _seed(log)
    horizon = UNTIL + timedelta(days=30)
    monkeypatch.setenv(HOLDOUT_READOUT_AFTER_ENV, horizon.isoformat())
    monkeypatch.setattr(holdout_gate, "_now", lambda: horizon - timedelta(seconds=1))

    text, machine = _run()

    assert text.exit_code == machine.exit_code != EXIT_OK
    assert "parent_concentration" not in _payload(machine)
    assert "Parent concentration" not in _flat(text)


def test_an_unsettled_read_prints_no_block(log: HoldoutLog) -> None:
    log.task(start=MONDAY, parent=TOP, arms=[False], commits=3)
    log.task(start=MONDAY + timedelta(hours=1), parent=TOP, arms=[True], commits=1)

    text, machine = _run()

    assert text.exit_code == machine.exit_code
    payload = _payload(machine)
    assert payload["status"] == "window not settled"
    assert "parent_concentration" not in payload
    assert "Parent concentration" not in _flat(text)
