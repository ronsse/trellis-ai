"""Shared fixtures for CLI tests."""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
import structlog

from tests.stdlib_logging_isolation import preserved_stdlib_logging
from tests.structlog_isolation import clear_cached_logger_proxies
from trellis.logging import configure_stderr_logging
from trellis_cli.stores import _reset_registry


@pytest.fixture(autouse=True)
def _reset_cli_registry() -> None:
    """Reset the cached StoreRegistry between tests to avoid stale connections."""
    _reset_registry()


@pytest.fixture(autouse=True)
def _restore_asyncio_logger_filters() -> Iterator[None]:
    """Put the ``asyncio`` logger's filters back after each CLI test.

    ``_BoundaryGroup.invoke`` installs the withholding filter on that logger
    on every in-process ``CliRunner.invoke`` and nothing removes it, so
    without this it would reach tests in other files.
    """
    asyncio_logger = logging.getLogger("asyncio")
    saved = list(asyncio_logger.filters)
    yield
    asyncio_logger.filters[:] = saved


@pytest.fixture(autouse=True)
def _restore_stdlib_logging() -> Iterator[None]:
    """Put the root and uvicorn loggers back after each CLI test.

    ``trellis serve`` calls ``trellis_api.logging.configure_logging``, which
    sets the root level from this suite's ``TRELLIS_LOG_LEVEL=CRITICAL``;
    left in place, it drops every ERROR record in later files.
    """
    with preserved_stdlib_logging():
        yield


@pytest.fixture(autouse=True)
def _suppress_structlog(monkeypatch: pytest.MonkeyPatch) -> None:
    """Silence structlog during CliRunner tests via ``TRELLIS_LOG_LEVEL=CRITICAL``.

    CliRunner merges stderr into ``result.output`` regardless of where
    the logger writes, so the env-var tuning knob is the cleanest mute.

    The explicit ``configure_stderr_logging()`` call makes the mute
    order-independent: tests that invoke a sub-Typer directly (e.g.
    ``runner.invoke(admin_app, ...)``) bypass the root callback that
    normally applies the env var, and structlog's unconfigured default
    prints INFO to stdout — which pollutes ``result.output`` and breaks
    JSON-parsing assertions when such a test runs first.
    """
    monkeypatch.setenv("TRELLIS_LOG_LEVEL", "CRITICAL")
    configure_stderr_logging()


@pytest.fixture(scope="package", autouse=True)
def _evict_structlog_proxy_cache_around_cli_suite():
    """Evict cached lazy-proxy binds entering AND leaving the CLI package.

    **Entry eviction:** tests that run before this package (e.g. the
    integration loop suites under ``pytest tests/``) instantiate stores
    without ``configure_stderr_logging``, so module-level proxies like
    ``trellis.stores.registry``'s cache an unconfigured INFO/stdout
    bind. That cache survives the CLI suite's CRITICAL reconfiguration
    and leaks ``store_instantiated`` lines into ``result.output``,
    breaking JSON-parsing assertions in ``test_migrate_graph_cli`` et
    al. Clearing on entry lets every proxy re-bind under the CLI
    suite's ``TRELLIS_LOG_LEVEL=CRITICAL``.

    **Exit eviction:** keeps the in-suite CRITICAL caching from leaking
    the other way — downstream packages (``extract``, ``feedback``,
    ``classify``, ``api``) get the structlog state they expect, and
    ``capture_logs`` works because no cached CRITICAL-filtering bind is
    in the way.
    """
    clear_cached_logger_proxies()
    structlog.reset_defaults()
    yield
    clear_cached_logger_proxies()
    structlog.reset_defaults()
