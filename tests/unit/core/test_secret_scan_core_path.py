"""The secret scan lives in core; the session-capture path re-exports it (#1318).

The scan's behaviour is pinned by
``tests/unit/workers/session_capture/test_secret_scan.py``, which imports the
old path. These tests hold that the two paths are one scan, so that file pins
both. Comparing the two paths' results would prove nothing more: with every name
the same object, the same call cannot answer differently (#1404).
"""

from __future__ import annotations

import types

from tests.unit.workers.session_capture import test_secret_scan as legacy_tests
from trellis.core import secret_scan as core_scan
from trellis_workers.session_capture import secret_scan as worker_scan


def _module_names(module: types.ModuleType) -> list[str]:
    return [
        name
        for name in vars(module)
        if not (name.startswith("__") and name.endswith("__"))
    ]


def test_every_core_name_resolves_to_the_same_object_on_the_old_path() -> None:
    names = _module_names(core_scan)
    # A floor read by hand: the public API plus the private names the
    # existing scan tests reach into.
    for name in (
        "scan",
        "contains_secret",
        "HIGH_ENTROPY_CLASS",
        "KEY_VALUE_CLASS",
        "SECRET_CLASSES",
        "_PATTERNS",
        "_TOKEN_RE",
        "_ENTROPY_THRESHOLD",
        "_shannon_entropy",
        "_has_high_entropy_token",
    ):
        assert name in names
    for name in names:
        assert getattr(worker_scan, name) is getattr(core_scan, name), name


def test_the_legacy_tests_import_the_old_path() -> None:
    """So running that file keeps pinning the re-export, not only core."""
    assert legacy_tests.secret_scan is worker_scan
