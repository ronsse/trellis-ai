"""Shared fixtures for the model-eval stage tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.structlog_isolation import reset_structlog_global_state

if TYPE_CHECKING:
    from collections.abc import Iterator


@pytest.fixture(autouse=True)
def _structlog_reset_around_each_test() -> Iterator[None]:
    """Reset structlog's global config before and after every test here.

    ``entry.main`` runs ``configure_stderr_logging``, which installs a
    level-filtering wrapper that ``capture_logs`` keeps. Without this reset a
    test that ran ``entry.main`` earlier in the process leaves every later
    ``capture_logs`` blind to debug events, so an assertion that a key or a
    row's text is absent from the logs passes without checking anything.
    """
    reset_structlog_global_state()
    try:
        yield
    finally:
        reset_structlog_global_state()
