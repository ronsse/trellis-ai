"""Put back the root and uvicorn loggers that ``configure_logging`` changes.

``trellis_api.logging.configure_logging`` replaces the root logger's handlers,
sets its level from ``TRELLIS_LOG_LEVEL`` and rewires every ``_UVICORN_LOGGERS``
logger. All of it is process-global and nothing in the function undoes it. A
test that reaches it (``trellis serve``, ``create_app``) and does not restore
it leaves the root level behind for every later test in the worker: under the
CLI suite's ``TRELLIS_LOG_LEVEL=CRITICAL`` that drops every ``asyncio`` ERROR
record before any handler sees it.

What :func:`preserved_stdlib_logging` restores, and nothing more: the root
logger's handlers, filters and level, and each ``_UVICORN_LOGGERS`` logger's
handlers, ``propagate`` flag and level. ``configure_logging`` also strips the
withholding filter from the ``asyncio`` logger (``remove_asyncio_withholding``);
this helper does not put it back. In the CLI suite the autouse
``_restore_asyncio_logger_filters`` fixture in ``tests/unit/cli/conftest.py``
does; any other test that needs it back must restore it itself. Structlog's
own state is not touched either (see ``tests/structlog_isolation.py``).
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator

from trellis_api.logging import _UVICORN_LOGGERS


@contextlib.contextmanager
def preserved_stdlib_logging() -> Iterator[None]:
    """Restore root's handlers, filters and level, and each uvicorn logger's
    handlers, ``propagate`` and level, on exit. Not the ``asyncio`` filters.
    """
    root = logging.getLogger()
    root_state = (list(root.handlers), list(root.filters), root.level)
    uvicorn = {name: logging.getLogger(name) for name in _UVICORN_LOGGERS}
    uvicorn_state = {
        name: (list(lg.handlers), lg.propagate, lg.level)
        for name, lg in uvicorn.items()
    }
    try:
        yield
    finally:
        handlers, filters, level = root_state
        root.handlers = handlers
        root.filters = filters
        root.setLevel(level)
        for name, (lg_handlers, propagate, lg_level) in uvicorn_state.items():
            uvicorn[name].handlers = lg_handlers
            uvicorn[name].propagate = propagate
            uvicorn[name].setLevel(lg_level)
