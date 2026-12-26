"""Tests for the holdout report's declared parent-concentration sensitivity.

The block describes how far one parent session carries the primary: the
primary statistic on the top parent's analysed tasks, the same on every other
parent's, and the per-parent differences averaged with each parent weighted
equally. It is descriptive, non-decisive and reads no new data. Every figure
here is worked out by hand on a synthetic store, with ``outcome="commits"`` so
the arithmetic is exact; every id the fixture writes is synthetic.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import timedelta
from pathlib import Path

import pytest

from tests.unit.analyze._holdout_fixture import (
    DAYS,
    MONDAY,
    UNTIL,
    HoldoutLog,
    seed_experiment,
)
from trellis.analyze import holdout, holdout_gate
from trellis.analyze.holdout_gate import HOLDOUT_READOUT_AFTER_ENV
from trellis.errors import HoldoutReadoutSealedError
from trellis.stores.sqlite.event_log import SQLiteEventLog

FAST = {"permutations": 199, "bootstraps": 100, "power_sims": 10}


@pytest.fixture
def log(tmp_path: Path):
    event_log = SQLiteEventLog(tmp_path / "events.db")
    yield HoldoutLog(event_log)
    event_log.close()


def _analyze(log: HoldoutLog, **kwargs: object) -> holdout.HoldoutReport:
    options: dict[str, object] = {
        "days": DAYS,
        "until": UNTIL,
        "seed": 7,
        "outcome": "commits",
        **FAST,
    }
    options.update(kwargs)
    report = holdout.analyze_holdout(log.event_log, **options)  # type: ignore[arg-type]
    assert isinstance(report, holdout.HoldoutReport)
    return report


class _Hours:
    """Hands out one start hour per task, so every task is in one ISO week."""

    def __init__(self) -> None:
        self.next = 0

    def __call__(self) -> int:
        self.next += 1
        return self.next


def _tasks(
    log: HoldoutLog,
    hours: _Hours,
    parent: str,
    *,
    served: Sequence[int] = (),
    withheld: Sequence[int] = (),
    week: int = 0,
    cut_off: Sequence[int] = (),
) -> None:
    """One task per commit count: served, then withheld, then withheld cut-offs."""
    layout = [(False, c, False) for c in served] + [(True, c, False) for c in withheld]
    layout += [(True, c, True) for c in cut_off]
    for is_withheld, commits, ended in layout:
        log.task(
            start=MONDAY + timedelta(weeks=week, hours=hours()),
            parent=parent,
            arms=[is_withheld],
            commits=commits,
            ended_on_error=ended,
        )


def _block(report: holdout.HoldoutReport) -> holdout.HoldoutParentConcentration:
    return report.parent_concentration


def _n(arms: holdout.ArmCounts) -> tuple[int, int]:
    return arms.served, arms.withheld


def test_an_effect_in_the_top_parent_alone_separates_figures_one_and_two(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    # Top parent (6 eligible): served 5, 5, 5 and withheld 1, 1, 1: +4.
    _tasks(log, hours, "parent-top", served=(5, 5, 5), withheld=(1, 1, 1))
    # Two others with no effect, of unequal size: each arm's mean is equal.
    _tasks(log, hours, "parent-b", served=(1, 3), withheld=(2, 2))
    _tasks(log, hours, "parent-c", served=(4,), withheld=(2, 6))
    log.sweep()

    report = _analyze(log)
    block = _block(report)

    assert report.descriptive.top_parent_share == pytest.approx(6 / 13)
    assert _n(block.top_parent.n) == (3, 3)
    assert block.top_parent.difference == pytest.approx(4.0)
    assert block.top_parent.reason is None
    assert _n(block.other_parents.n) == (3, 4)
    assert block.other_parents.difference == pytest.approx(0.0)
    assert block.other_parents.reason is None
    mean = block.equal_parent_weight
    assert mean.mean_difference == pytest.approx(4 / 3)
    assert (mean.parents_both_arms, mean.parents_one_arm) == (3, 0)
    assert _n(mean.n) == (6, 7)
    assert mean.reason is None
    # The primary over all three, for contrast: weights 1.5, 1 and 2/3.
    assert report.inference.difference == pytest.approx(
        (1.5 * 4 + 1 * 0 + (2 / 3) * 0) / (1.5 + 1 + 2 / 3)
    )


def test_other_parents_use_the_primary_weights_and_equal_weight_does_not(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    _tasks(log, hours, "parent-top", served=(2, 2, 2), withheld=(2, 2, 2))
    # parent-b: +1 at weight 2*2/4 = 1; parent-c: +4 at weight 1*2/3.
    _tasks(log, hours, "parent-b", served=(2, 4), withheld=(2, 2))
    _tasks(log, hours, "parent-c", served=(8,), withheld=(4, 4))
    log.sweep()

    block = _block(_analyze(log))

    assert block.top_parent.difference == pytest.approx(0.0)
    assert block.other_parents.difference == pytest.approx(
        (1 * 1 + (2 / 3) * 4) / (1 + 2 / 3)
    )
    assert block.equal_parent_weight.mean_difference == pytest.approx((0 + 1 + 4) / 3)


def test_the_strata_inside_a_parent_are_the_primarys(log: HoldoutLog) -> None:
    """Two weeks in the top parent: the subset keeps the parent x week strata."""
    hours = _Hours()
    # Week 0: +2 at weight 1; week 1: +6 at weight 1*2/3.
    _tasks(log, hours, "parent-top", served=(3, 3), withheld=(1, 1))
    _tasks(log, hours, "parent-top", served=(9,), withheld=(3, 3), week=1)
    _tasks(log, hours, "parent-b", served=(1,), withheld=(1,))
    log.sweep()

    block = _block(_analyze(log))

    assert block.top_parent.difference == pytest.approx(
        (1 * 2 + (2 / 3) * 6) / (1 + 2 / 3)
    )
    # The equal-weight figure reads plain means: (3+3+9)/3 - (1+1+3+3)/4.
    assert block.equal_parent_weight.mean_difference == pytest.approx(((5 - 2) + 0) / 2)


def test_one_parent_leaves_the_others_null_with_a_reason(log: HoldoutLog) -> None:
    hours = _Hours()
    _tasks(log, hours, "parent-only", served=(4, 6), withheld=(1, 3))
    log.sweep()

    report = _analyze(log)
    block = _block(report)

    assert block.top_parent.difference == pytest.approx(3.0)
    assert block.top_parent.difference == report.inference.difference
    assert _n(block.other_parents.n) == (0, 0)
    assert block.other_parents.difference is None
    assert block.other_parents.reason == holdout.NO_TASKS
    assert block.equal_parent_weight.mean_difference == pytest.approx(3.0)
    assert block.equal_parent_weight.parents_both_arms == 1


def test_a_parent_with_one_arm_is_left_out_of_the_mean_and_counted(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    _tasks(log, hours, "parent-top", served=(5, 5), withheld=(1, 1))
    _tasks(log, hours, "parent-served-only", served=(9, 9, 9))
    _tasks(log, hours, "parent-b", served=(2,), withheld=(2,))
    log.sweep()

    block = _block(_analyze(log))

    mean = block.equal_parent_weight
    assert (mean.parents_both_arms, mean.parents_one_arm) == (2, 1)
    assert mean.mean_difference == pytest.approx((4 + 0) / 2)
    assert _n(mean.n) == (3, 3)
    # The top parent has 4 eligible tasks, the served-only one 3.
    assert _n(block.other_parents.n) == (4, 1)
    assert block.other_parents.difference == pytest.approx(0.0)


def test_a_top_parent_with_one_arm_is_null_with_the_primarys_reason(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    _tasks(log, hours, "parent-top", served=(7, 7, 7, 7))
    _tasks(log, hours, "parent-b", served=(3,), withheld=(1,))
    log.sweep()

    block = _block(_analyze(log))

    assert _n(block.top_parent.n) == (4, 0)
    assert block.top_parent.difference is None
    assert block.top_parent.reason == holdout.NO_WITHHELD_ARM
    assert block.other_parents.difference == pytest.approx(2.0)
    assert block.equal_parent_weight.parents_one_arm == 1


def test_a_top_parent_whose_arms_sit_in_different_weeks_has_no_two_arm_stratum(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    _tasks(log, hours, "parent-top", served=(4, 4))
    _tasks(log, hours, "parent-top", withheld=(1,), week=1)
    _tasks(log, hours, "parent-b", served=(2,), withheld=(2,))
    log.sweep()

    block = _block(_analyze(log))

    assert block.top_parent.difference is None
    assert block.top_parent.reason == holdout.NO_BOTH_ARM_STRATUM
    assert _n(block.top_parent.n) == (2, 1)
    # Plain means do not stratify on the week, so the parent still counts here.
    assert block.equal_parent_weight.mean_difference == pytest.approx((3 + 0) / 2)


@pytest.mark.parametrize("first", ["parent-x", "parent-y"])
def test_a_tie_goes_to_the_parent_met_first_as_top_parent_share_counts(
    log: HoldoutLog, first: str
) -> None:
    hours = _Hours()
    effect = {"parent-x": (6, 2), "parent-y": (3, 3)}
    second = "parent-y" if first == "parent-x" else "parent-x"
    for parent in (first, second):
        served, withheld = effect[parent]
        _tasks(log, hours, parent, served=(served,), withheld=(withheld,))
    log.sweep()

    report = _analyze(log)
    block = _block(report)

    assert report.descriptive.top_parent_share == pytest.approx(0.5)
    expected_top = effect[first][0] - effect[first][1]
    expected_other = effect[second][0] - effect[second][1]
    assert block.top_parent.difference == pytest.approx(expected_top)
    assert block.other_parents.difference == pytest.approx(expected_other)


def test_the_top_parent_is_named_on_eligible_tasks_and_itt_moves_its_figures(
    log: HoldoutLog,
) -> None:
    hours = _Hours()
    # Top on eligible tasks (5) though only 3 are analysed without --itt.
    _tasks(log, hours, "parent-top", served=(5, 5), withheld=(1,), cut_off=(9, 9))
    _tasks(log, hours, "parent-b", served=(2, 2), withheld=(2, 4))
    log.sweep()

    plain = _block(_analyze(log))
    itt = _block(_analyze(log, itt=True))

    assert _n(plain.top_parent.n) == (2, 1)
    assert plain.top_parent.difference == pytest.approx(4.0)
    assert _n(itt.top_parent.n) == (2, 3)
    assert itt.top_parent.difference == pytest.approx(5 - (1 + 9 + 9) / 3)
    # The other parent's tasks are unchanged by --itt.
    assert plain.other_parents == itt.other_parents
    assert plain.other_parents.difference == pytest.approx(-1.0)
    assert itt.equal_parent_weight.mean_difference == pytest.approx(
        ((5 - 19 / 3) + (-1)) / 2
    )


def test_no_eligible_task_gives_every_figure_null_with_a_reason(
    log: HoldoutLog,
) -> None:
    for hours in (1, 25):
        log.sweep(at=UNTIL + timedelta(hours=hours))

    block = _block(_analyze(log))

    for figure in (block.top_parent, block.other_parents):
        assert figure.difference is None
        assert figure.reason is not None
        assert _n(figure.n) == (0, 0)
    assert block.equal_parent_weight.mean_difference is None
    assert block.equal_parent_weight.reason == holdout.NO_TASKS


def test_the_block_is_the_reports_last_key(log: HoldoutLog) -> None:
    """Appended last, so every key that was there keeps its place."""
    hours = _Hours()
    _tasks(log, hours, "parent-a", served=[1, 2], withheld=[3, 4])
    for hours_after in (1, 25):
        log.sweep(at=UNTIL + timedelta(hours=hours_after))

    keys = list(_analyze(log).model_dump())

    assert keys[-1] == "parent_concentration"
    assert keys[-2] == "notes"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        # inf in both arms of one parent: nan, not a figure.
        ([("a", False, float("inf")), ("a", True, float("inf"))], None),
        # opposite infinities across parents: fsum would raise here.
        (
            [
                ("a", False, float("inf")),
                ("a", True, 1.0),
                ("b", False, 1.0),
                ("b", True, float("inf")),
            ],
            None,
        ),
        # near-overflow values: the sum overflows, the report must not raise.
        ([("a", False, 1e308)] * 4 + [("a", True, 1e308)] * 4, None),
        ([("a", False, 3.0), ("a", True, 1.0)], 2.0),
    ],
)
def test_a_non_finite_outcome_is_null_with_a_reason_and_never_raises(
    values: list[tuple[str, bool, float]], expected: float | None
) -> None:
    from types import SimpleNamespace

    import numpy as np

    units = [SimpleNamespace(parent=p, withheld=w) for p, w, _ in values]
    y = np.array([v for _, _, v in values], dtype=np.float64)

    figure = holdout._equal_parent_weight(units, y)  # type: ignore[arg-type]

    assert figure.mean_difference == expected
    assert (figure.reason == "non-finite outcome") is (expected is None)

    served = np.array([not w for _, w, _ in values])
    strata = np.array(["s"] * len(values))
    subset = holdout._parent_subset(y, served, strata, np.ones(len(values), bool))
    assert subset.difference is None or subset.reason is None
    assert (subset.reason == "non-finite outcome") or subset.difference is not None


def test_the_block_carries_no_inference_and_names_no_parent(log: HoldoutLog) -> None:
    seed_experiment(log, effect=0.7, seed=3, parents=3)
    log.sweep()

    dumped = _analyze(log, outcome="log1p_turns").model_dump()["parent_concentration"]

    assert set(dumped) == {"top_parent", "other_parents", "equal_parent_weight", "note"}
    for figure in ("top_parent", "other_parents"):
        assert set(dumped[figure]) == {"n", "difference", "reason"}
    assert set(dumped["equal_parent_weight"]) == {
        "n",
        "parents_both_arms",
        "parents_one_arm",
        "mean_difference",
        "reason",
    }
    assert "parent-0" not in repr(dumped)
    assert "cannot overturn or rescue the primary" in dumped["note"]


def test_the_block_draws_nothing_at_random(log: HoldoutLog) -> None:
    seed_experiment(log, effect=0.7, seed=4, parents=3)
    log.sweep()

    one = _analyze(log, outcome="log1p_turns", seed=1)
    two = _analyze(log, outcome="log1p_turns", seed=2)

    assert one.parent_concentration == two.parent_concentration


def test_an_unsettled_window_is_refused_without_the_block(log: HoldoutLog) -> None:
    seed_experiment(log, effect=0.7, seed=5, parents=2)  # no settling sweep

    refused = holdout.analyze_holdout(log.event_log, days=DAYS, until=UNTIL, **FAST)

    assert isinstance(refused, holdout.HoldoutRefusal)
    assert "parent_concentration" not in refused.model_dump()
    assert not hasattr(refused, "parent_concentration")


def test_a_truncated_scan_is_refused_without_the_block(log: HoldoutLog) -> None:
    seed_experiment(log, effect=0.7, seed=6, parents=2)
    log.sweep()

    refused = holdout.analyze_holdout(
        log.event_log, days=DAYS, until=UNTIL, limit=5, **FAST
    )

    assert isinstance(refused, holdout.HoldoutRefusal)
    assert "parent_concentration" not in refused.model_dump()


def test_the_seal_refuses_the_block_with_the_rest(
    log: HoldoutLog, monkeypatch: pytest.MonkeyPatch
) -> None:
    seed_experiment(log, effect=0.7, seed=7, parents=2)
    log.sweep()
    horizon = UNTIL + timedelta(days=30)
    monkeypatch.setenv(HOLDOUT_READOUT_AFTER_ENV, horizon.isoformat())
    monkeypatch.setattr(holdout_gate, "_now", lambda: horizon - timedelta(seconds=1))

    with pytest.raises(HoldoutReadoutSealedError):
        holdout_gate.analyze_holdout_gated(
            log.event_log, days=DAYS, until=UNTIL, **FAST
        )

    monkeypatch.setattr(holdout_gate, "_now", lambda: horizon)
    opened = holdout_gate.analyze_holdout_gated(
        log.event_log, days=DAYS, until=UNTIL, **FAST
    )
    assert isinstance(opened, holdout.HoldoutReport)
    assert "parent_concentration" in opened.model_dump()


def test_the_operational_report_has_no_such_block(log: HoldoutLog) -> None:
    seed_experiment(log, effect=0.7, seed=8, parents=2)
    log.sweep()

    report = holdout.analyze_holdout_operational(log.event_log, days=DAYS, until=UNTIL)

    assert "parent_concentration" not in report.model_dump()
    assert "parent_concentration" not in holdout.HoldoutOperationalReport.model_fields
