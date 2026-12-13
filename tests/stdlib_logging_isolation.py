"""Put back the stdlib logging state ``trellis_api.logging.configure_logging`` changes.

``configure_logging`` replaces the root logger's handlers, sets its level from
``TRELLIS_LOG_LEVEL`` and rewires every ``_UVICORN_LOGGERS`` logger. All of it
is process-global and nothing in the function undoes it. A test that reaches
it (``trellis serve``, ``create_app``) and does not restore it leaves the root
level behind for every later test in the worker: under the CLI suite's
``TRELLIS_LOG_LEVEL=CRITICAL`` that drops every ``asyncio`` ERROR record
before any handler sees it.
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterator

from trellis_api.logging import _UVICORN_LOGGERS


@contextlib.contextmanager
def preserved_stdlib_logging() -> Iterator[None]:
    """Restore the root logger and the uvicorn loggers on exit."""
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
