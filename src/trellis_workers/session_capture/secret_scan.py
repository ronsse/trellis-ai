"""Re-export of :mod:`trellis.core.secret_scan`, where the scan lives (#1318).

Kept so existing imports of this path keep working. Every name, private ones
included, resolves to the core module's own object, so both paths give the
same results. Patch the scan in :mod:`trellis.core.secret_scan`: setting an
attribute here does not reach the core module's callers.
"""

from __future__ import annotations

from typing import Any

from trellis.core import secret_scan as _core
from trellis.core.secret_scan import (
    HIGH_ENTROPY_CLASS,
    KEY_VALUE_CLASS,
    SECRET_CLASSES,
    contains_secret,
    scan,
)

__all__ = [
    "HIGH_ENTROPY_CLASS",
    "KEY_VALUE_CLASS",
    "SECRET_CLASSES",
    "contains_secret",
    "scan",
]


def __getattr__(name: str) -> Any:
    """Resolve any other name, private ones included, on the core module."""
    return getattr(_core, name)
