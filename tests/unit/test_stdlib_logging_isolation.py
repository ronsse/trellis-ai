"""``preserved_stdlib_logging`` puts back what ``configure_logging`` changes (#1408).

The helper guards every test that reaches ``trellis_api.logging.configure_logging``
(``trellis serve``, ``create_app``), so a gap in it leaks a root level or a
uvicorn handler into every later test in the worker. Nothing else pins it
directly: the asyncio tests notice only a lost root level, and only with
their own level pin removed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest

from tests.stdlib_logging_isolation import preserved_stdlib_logging
from tests.structlog_isolation import reset_structlog_global_state
from trellis_api.logging import _UVICORN_LOGGERS, configure_logging

_NAMES: tuple[str, ...] = ("", *_UVICORN_LOGGERS)


def _state(logger: logging.Logger) -> tuple[object, ...]:
    return (
        list(logger.handlers),
        list(logger.filters),
        logger.level,
        logger.propagate,
    )


class _Marker(logging.Filter):
    """A filter no configure path installs, so its presence is ours."""


@pytest.fixture
def _distinct_loggers() -> Iterator[None]:
    """Give root and each uvicorn logger state ``configure_logging`` replaces.

    Restored by hand, not by the helper under test, so a broken helper
    cannot hide its own leak.
    """
    saved = {name: _state(logging.getLogger(name)) for name in _NAMES}
    # ``configure_logging`` also strips the asyncio logger's withholding
    # filter, which the helper deliberately leaves alone.
    asyncio_filters = list(logging.getLogger("asyncio").filters)
    for name in _NAMES:
        logger = logging.getLogger(name)
        logger.handlers = [logging.NullHandler()]
        logger.filters = [_Marker()]
        logger.setLevel(logging.ERROR)
        logger.propagate = False
    try:
        yield
    finally:
        reset_structlog_global_state()
        logging.getLogger("asyncio").filters[:] = asyncio_filters
        for name, (handlers, filters, level, propagate) in saved.items():
            logger = logging.getLogger(name)
            logger.handlers = handlers  # type: ignore[assignment]
            logger.filters = filters  # type: ignore[assignment]
            logger.setLevel(level)  # type: ignore[arg-type]
            logger.propagate = propagate  # type: ignore[assignment]


@pytest.mark.usefixtures("_distinct_loggers")
def test_root_and_every_uvicorn_logger_come_back_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TRELLIS_LOG_LEVEL", "CRITICAL")
    before = {name: _state(logging.getLogger(name)) for name in _NAMES}

    with preserved_stdlib_logging():
        configure_logging()
        during = {name: _state(logging.getLogger(name)) for name in _NAMES}

    # Not vacuous: configure_logging changed each logger the helper restores.
    root_handlers, _, root_level, _ = during[""]
    assert root_handlers != before[""][0]
    assert root_level == logging.CRITICAL
    for name in _UVICORN_LOGGERS:
        handlers, _, level, propagate = during[name]
        assert (handlers, level, propagate) == ([], logging.NOTSET, True), name

    after = {name: _state(logging.getLogger(name)) for name in _NAMES}
    assert after == before
