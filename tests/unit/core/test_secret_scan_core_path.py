"""The secret scan lives in core; the session-capture path re-exports it (#1318).

The scan's behaviour is pinned by
``tests/unit/workers/session_capture/test_secret_scan.py``, which imports the
old path. These tests hold that the two paths are one scan, so that file pins
both.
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


def test_the_existing_fixtures_scan_alike_on_both_paths() -> None:
    """Every string fixture the existing scan tests define, through both paths."""
    fixtures = [
        value
        for name in _module_names(legacy_tests)
        if isinstance(value := getattr(legacy_tests, name), str)
    ]
    assert len(fixtures) >= 20
    hits = 0
    for text in fixtures:
        result = core_scan.scan(text)
        assert worker_scan.scan(text) == result
        assert worker_scan.contains_secret(text) is core_scan.contains_secret(text)
        hits += bool(result)
    # Both sides of the gate are exercised, not only clean text.
    assert 0 < hits < len(fixtures)


def test_the_legacy_tests_import_the_old_path() -> None:
    """So running that file keeps pinning the re-export, not only core."""
    assert legacy_tests.secret_scan is worker_scan
