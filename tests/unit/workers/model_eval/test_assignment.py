"""The maximum-weight assignment behind the judge eval's gold matcher (#1375)."""

from __future__ import annotations

import itertools
import random
from fractions import Fraction

import pytest

from trellis_workers.model_eval.assignment import Weight, max_weight_assignment


def _w(*parts: float) -> Weight:
    return tuple(Fraction(p) for p in parts)


def _total(weights: list[list[Weight | None]], pairs: list[tuple[int, int]]) -> Weight:
    width = len(next(c for line in weights for c in line if c is not None))
    total = (Fraction(0),) * width
    for row, col in pairs:
        cell = weights[row][col]
        assert cell is not None
        total = tuple(a + b for a, b in zip(total, cell, strict=True))
    return total


def _brute_best(weights: list[list[Weight | None]]) -> Weight:
    """The greatest total weight of any one-to-one assignment, by search."""
    rows = len(weights)
    cols = len(weights[0])
    width = len(next(c for line in weights for c in line if c is not None))
    best = (Fraction(0),) * width
    for k in range(min(rows, cols) + 1):
        for chosen in itertools.combinations(range(rows), k):
            for perm in itertools.permutations(range(cols), k):
                pairs = list(zip(chosen, perm, strict=True))
                if any(weights[r][c] is None for r, c in pairs):
                    continue
                best = max(best, _total(weights, pairs))
    return best


def _assert_valid(
    weights: list[list[Weight | None]], pairs: list[tuple[int, int]]
) -> None:
    assert pairs == sorted(pairs)
    assert len({r for r, _ in pairs}) == len(pairs)
    assert len({c for _, c in pairs}) == len(pairs)
    assert all(weights[r][c] is not None for r, c in pairs)


def test_it_matches_an_exhaustive_search_on_random_matrices() -> None:
    rng = random.Random(1375)  # noqa: S311 - a fixed test population
    for _ in range(400):
        rows, cols = rng.randint(1, 4), rng.randint(1, 4)
        weights: list[list[Weight | None]] = [
            [
                None
                if rng.random() < 0.35
                else _w(1, rng.choice([0.5, 0.6, 0.75, 1.0]), rng.randint(0, 1))
                for _ in range(cols)
            ]
            for _ in range(rows)
        ]
        if all(c is None for line in weights for c in line):
            continue
        pairs = max_weight_assignment(weights)
        _assert_valid(weights, pairs)
        assert _total(weights, pairs) == _brute_best(weights)


def test_more_pairs_beat_a_higher_score() -> None:
    # Pairing row 0 with column 0 alone scores 1.0; two pairs score 0.5 + 0.5
    # but are more pairs, which the first component ranks above score.
    weights: list[list[Weight | None]] = [
        [_w(1, 1.0), _w(1, 0.5)],
        [_w(1, 0.5), None],
    ]
    assert max_weight_assignment(weights) == [(0, 1), (1, 0)]


def test_a_greedy_trap_is_avoided() -> None:
    # Row 0 ties on both columns; row 1 can only take column 0. Greedy in
    # row order gives row 0 column 0 and leaves row 1 unpaired.
    weights: list[list[Weight | None]] = [
        [_w(1, 1.0), _w(1, 1.0)],
        [_w(1, 1.0), None],
    ]
    assert max_weight_assignment(weights) == [(0, 1), (1, 0)]


@pytest.mark.parametrize(
    "weights",
    [
        [],
        [[]],
        [[None, None], [None, None]],
    ],
)
def test_nothing_to_pair_gives_no_pairs(weights: list[list[Weight | None]]) -> None:
    assert max_weight_assignment(weights) == []


def test_a_tall_matrix_is_assigned_as_a_wide_one() -> None:
    weights: list[list[Weight | None]] = [[_w(1, 0.5)], [_w(1, 0.9)], [None]]
    assert max_weight_assignment(weights) == [(1, 0)]
