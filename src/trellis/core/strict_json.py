"""Type-strict equality for JSON-shaped values.

Python's ``==`` calls ``True`` equal to ``1`` and ``2.0`` equal to ``2``, so a
"send the stored value back unchanged" rule built on it accepts a value that is
not the stored one and then stores the caller's spelling (#1448). Here two
values are equal only when they are the same JSON type and hold the same
values: a ``bool`` is never a number, an ``int`` never a ``float``, and a list
never a tuple. Mapping key order does not matter, as it does not in JSON.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def strict_json_equal(left: Any, right: Any) -> bool:
    """Whether ``left`` and ``right`` are the same JSON value, types included."""
    if isinstance(left, Mapping) or isinstance(right, Mapping):
        if not (isinstance(left, Mapping) and isinstance(right, Mapping)):
            return False
        if left.keys() != right.keys():
            return False
        return all(strict_json_equal(left[key], right[key]) for key in left)
    if isinstance(left, list) or isinstance(right, list):
        if not (isinstance(left, list) and isinstance(right, list)):
            return False
        return len(left) == len(right) and all(
            strict_json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    if type(left) is not type(right):
        return False
    return bool(left == right)


__all__ = ["strict_json_equal"]
