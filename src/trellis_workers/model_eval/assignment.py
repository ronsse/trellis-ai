"""Maximum-weight one-to-one assignment over small score matrices.

A greedy matcher that walks candidates in order and gives each its best
remaining reference depends on the order of both lists, and can score below
the best pairing: a candidate that ties on two references may take the one a
later candidate needed (#1375). This module finds an assignment of greatest
total weight instead, with the Hungarian algorithm (Kuhn-Munkres with
potentials, O(n^2 m)). The matrices an eval scores are a few dozen rows a
side, so a pure-Python implementation is enough and no dependency is added.

Weights are tuples of :class:`~fractions.Fraction` compared lexicographically
and added element-wise: an ordered abelian group, which is all the algorithm
needs. That lets a caller rank assignments by several criteria in turn (most
pairs, then highest total score, then ...) without a scaling constant that
a small score difference could fall under, and the arithmetic is exact, so
no tolerance decides a tie.
"""

from __future__ import annotations

from collections.abc import Sequence
from fractions import Fraction

#: One cell's weight: compared lexicographically, added element-wise.
Weight = tuple[Fraction, ...]


def _add(a: Weight, b: Weight) -> Weight:
    return tuple(x + y for x, y in zip(a, b, strict=True))


def _sub(a: Weight, b: Weight) -> Weight:
    return tuple(x - y for x, y in zip(a, b, strict=True))


def max_weight_assignment(  # noqa: PLR0912, PLR0915 - one textbook algorithm
    weights: Sequence[Sequence[Weight | None]],
) -> list[tuple[int, int]]:
    """Pairs ``(row, column)`` of a one-to-one assignment of greatest weight.

    *weights* is a rectangular matrix; ``None`` marks a pair that may not be
    made. Every weight must be non-negative (no element-wise sum of them can
    fall below the zero tuple), so leaving a row unpaired is never better
    than pairing it, and a ``None`` cell is treated as weight zero and left
    out of the result. Returned pairs are sorted by row.

    Among assignments of equal weight the one returned depends only on the
    matrix, so a caller that wants a result independent of its input order
    puts rows and columns in a canonical order first.
    """
    rows = len(weights)
    cols = len(weights[0]) if rows else 0
    if rows == 0 or cols == 0:
        return []
    width = next(
        (len(cell) for line in weights for cell in line if cell is not None), 0
    )
    if width == 0:
        return []
    zero: Weight = (Fraction(0),) * width
    transposed = rows > cols
    # The algorithm assigns every row of an n x m matrix with n <= m.
    if transposed:
        rows, cols = cols, rows
    # Cost is the negated weight, so a minimum-cost assignment is a
    # maximum-weight one.
    cost: list[list[Weight]] = []
    for i in range(rows):
        line: list[Weight] = []
        for j in range(cols):
            cell = weights[j][i] if transposed else weights[i][j]
            line.append(zero if cell is None else _sub(zero, cell))
        cost.append(line)
    # 1-indexed potentials; column 0 is the virtual start column.
    u: list[Weight] = [zero] * (rows + 1)
    v: list[Weight] = [zero] * (cols + 1)
    owner = [0] * (cols + 1)  # owner[j]: the row assigned to column j, 0 = none
    way = [0] * (cols + 1)
    for i in range(1, rows + 1):
        owner[0] = i
        j0 = 0
        min_slack: list[Weight | None] = [None] * (cols + 1)
        used = [False] * (cols + 1)
        while True:
            used[j0] = True
            i0 = owner[j0]
            delta: Weight | None = None
            j1 = 0
            for j in range(1, cols + 1):
                if used[j]:
                    continue
                slack = _sub(_sub(cost[i0 - 1][j - 1], u[i0]), v[j])
                current = min_slack[j]
                if current is None or slack < current:
                    min_slack[j] = slack
                    way[j] = j0
                    current = slack
                if delta is None or current < delta:
                    delta = current
                    j1 = j
            if delta is None:  # pragma: no cover - rows <= cols guarantees one
                msg = "no free column left for a row"
                raise RuntimeError(msg)
            for j in range(cols + 1):
                if used[j]:
                    u[owner[j]] = _add(u[owner[j]], delta)
                    v[j] = _sub(v[j], delta)
                else:
                    slack_j = min_slack[j]
                    if slack_j is not None:
                        min_slack[j] = _sub(slack_j, delta)
            j0 = j1
            if owner[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            owner[j0] = owner[j1]
            j0 = j1
    pairs: list[tuple[int, int]] = []
    for j in range(1, cols + 1):
        i = owner[j]
        if i == 0:
            continue
        row, col = (j - 1, i - 1) if transposed else (i - 1, j - 1)
        if weights[row][col] is not None:
            pairs.append((row, col))
    return sorted(pairs)
