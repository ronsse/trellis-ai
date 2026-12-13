"""Structured logging configuration for the Trellis API.

Controlled by two env vars:

- ``TRELLIS_LOG_FORMAT``  — ``json`` (default in containers) or ``console``.
- ``TRELLIS_LOG_LEVEL``   — standard log-level name; defaults to ``INFO``.

JSON mode emits one structlog-rendered JSON object per line, suitable for
CloudWatch / container log drivers. Console mode uses structlog's colorized
dev renderer for local work.

Both Trellis's own ``structlog`` loggers and Uvicorn's stdlib ``logging``
loggers (``uvicorn``, ``uvicorn.error``, ``uvicorn.access``) flow through
the same processor chain via :class:`structlog.stdlib.ProcessorFormatter`.
That guarantees container log drivers see one shape per line — no half
of the stream in JSON and the other half in Uvicorn's default text.

That bridge holds only until uvicorn starts: ``uvicorn.run`` and
``uvicorn.Config`` apply uvicorn's own ``log_config`` with ``dictConfig``,
which gives the ``uvicorn`` and ``uvicorn.access`` loggers their own
handlers and turns propagation off. :func:`trellis_api.app.main` passes
:func:`trellis.logging.uvicorn_log_config` (uvicorn's default config plus
the driver-text filter, #1384), so in a served API uvicorn's lines keep
uvicorn's text format and stdout access log, and only trellis's own
structlog lines and other stdlib records go through this chain.

**One shape and one fd.** Both halves go to **stderr**, via the shared
write-time-resolved proxy from :func:`trellis.logging.lazy_stderr_stream`.
Neither part of that was true before #430, and both were accidents rather
than choices:

* The stdlib bridge used a bare ``logging.StreamHandler()``, which captures
  ``sys.stderr`` at construction and keeps writing to it afterwards. Unlike
  the structlog path, stdlib ``logging`` swallows the resulting
  ``ValueError`` in ``Handler.handleError``, so a configure call made under
  a redirection that later ends costs **silently lost log lines**.
* structlog went to *stdout* through ``PrintLoggerFactory()``. That half was
  the wrong **fd**, not a baked handle — and the distinction is written down
  because #430's text and the first draft of this docstring got it wrong in
  opposite directions. ``PrintLogger.__init__`` really does bind
  ``file or stdout`` against the ``from sys import stdout`` captured when
  structlog was imported; but ``msg`` then does
  ``f = self._file if self._file is not stdout else None`` and hands ``f`` to
  ``print``, and ``print(file=None)`` resolves ``sys.stdout`` at call time.
  So the *no-argument* factory is lazy (structlog 22.1.0, "switched to use
  ``print`` for better monkeypatchability"), and only
  ``PrintLoggerFactory(file=...)`` bakes — the #377 shape ``trellis.logging``
  already closed. Measured against the pre-#430 code: redirect ``sys.stdout``
  after ``configure_logging()`` and the structlog half follows it; redirect
  ``sys.stderr`` and the stdlib half does not.

So exactly one half carried the silent-loss defect, and the split across two
fds was a separate fault. The split was never load-bearing: the API writes no
payload on stdout — no ``print`` and no ``sys.stdout`` write anywhere in
``trellis_api`` — so there is no protocol channel here of the kind
``trellis.logging`` protects for the CLI and the MCP stdio server. What the
split cost was real, though: a collector reading one fd sees half the stream,
no collector preserves interleaving between two of them, and under
``trellis serve`` the CLI callback configures structlog to stderr and this
function then re-pointed it at stdout partway through boot, so one process's
log moved fds at startup. That last one is the strongest of the three and it
reproduces directly — ``configure_stderr_logging()`` followed by the pre-#430
``configure_logging()`` puts one logger on stderr and then on stdout.
Unifying on stderr also matches uvicorn's own default for its non-access
loggers.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import structlog

from trellis.logging import (
    lazy_stderr_stream,
    remove_asyncio_withholding,
    withhold_store_driver_text,
)

#: Uvicorn loggers we route through structlog. ``uvicorn`` is the
#: lifecycle/startup logger, ``uvicorn.error`` is general output, and
#: ``uvicorn.access`` is the per-request line. Pinning the list keeps
#: behaviour predictable when uvicorn adds new sub-loggers in future
#: releases — the cost of missing one is a single text line in JSON
#: mode, not a crash.
_UVICORN_LOGGERS: tuple[str, ...] = (
    "uvicorn",
    "uvicorn.error",
    "uvicorn.access",
)


def configure_logging() -> None:
    fmt = os.environ.get("TRELLIS_LOG_FORMAT", "json").strip().lower()
    level_name = os.environ.get("TRELLIS_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)

    # Shared chain: every event — structlog-native or stdlib-bridged —
    # passes through these processors before the renderer. Splitting
    # the shared section from the renderer lets the stdlib bridge
    # reuse the same enrichment without duplicating processor wiring.
    shared_processors: list[Any] = [
        structlog.contextvars.merge_contextvars,
        structlog.processors.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        structlog.processors.StackInfoRenderer(),
        # Before ``format_exc_info``, and in the shared chain so a stdlib
        # record that propagates to the root handler is covered too (#1384).
        # uvicorn's own lines do not come through here under ``uvicorn.run``,
        # which re-applies its ``log_config`` after this function; see the
        # module docstring.
        withhold_store_driver_text,
        structlog.processors.format_exc_info,
    ]
    renderer: Any = (
        structlog.processors.JSONRenderer()
        if fmt == "json"
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[*shared_processors, renderer],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # ``WriteLoggerFactory`` over the shared lazy proxy, for the two
        # reasons the module docstring gives: stderr rather than stdout, and
        # a rule ("whatever stderr is now") rather than a handle. ``Write``
        # rather than ``Print`` additionally keeps a rendered line to a
        # single ``write`` call — see the sibling comment in
        # ``trellis.logging`` for why two writes against a lazily-resolved
        # stream can tear a line across two fds.
        logger_factory=structlog.WriteLoggerFactory(file=lazy_stderr_stream()),
        cache_logger_on_first_use=True,
    )

    # Bridge stdlib ``logging`` (uvicorn et al) into the same renderer.
    # ``ProcessorFormatter`` consumes ``LogRecord``s and re-emits them
    # through the supplied processor chain. ``foreign_pre_chain``
    # replays ``shared_processors`` on records that did NOT originate
    # from a ``structlog`` BoundLogger, so a plain ``logging.info(...)``
    # gets the same level / timestamp keys as structlog calls.
    # ``ExtraAdder`` promotes stdlib ``extra={...}`` kwargs into the
    # event dict — without it, ``logger.info("x", extra={"k": "v"})``
    # would silently drop ``k`` from the JSON output.
    formatter = structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=[structlog.stdlib.ExtraAdder(), *shared_processors],
        processors=[
            # Drop the leftover ``_record`` / ``_from_structlog`` keys
            # that ProcessorFormatter injects for routing — they are
            # noise in the rendered output.
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    # NOT a bare ``StreamHandler()`` (#430): that resolves ``sys.stderr``
    # once, here, and the root handler then holds that object for the life
    # of the process. Passing the proxy makes every ``emit`` resolve the
    # stream afresh. The failure it closes is silent — ``Handler.emit``
    # routes the write error into ``Handler.handleError``, which prints
    # ``--- Logging error ---`` and returns, so the API and every bridged
    # uvicorn logger simply stop producing lines.
    handler = logging.StreamHandler(lazy_stderr_stream())
    handler.setFormatter(formatter)

    # Replace the root handler installed by the previous
    # ``logging.basicConfig`` call, then re-target uvicorn's
    # per-logger handlers at our formatter so its access lines and
    # startup messages render through the same chain.
    root = logging.getLogger()
    root.handlers = [handler]
    root.setLevel(level)
    # ``trellis serve`` runs this inside the CLI process, whose root group
    # filtered asyncio's logger for the loops CLI commands own. uvicorn owns
    # this loop, and that filter's empty ``exc_info`` triple would print here
    # in place of the traceback this chain already withholds (#1394).
    remove_asyncio_withholding()

    for name in _UVICORN_LOGGERS:
        uvicorn_logger = logging.getLogger(name)
        # Uvicorn installs its own handlers per logger when it boots;
        # clearing them and propagating to root ensures every line
        # flows through our single bridged handler. Setting level to
        # NOTSET defers to the root so ``TRELLIS_LOG_LEVEL`` controls
        # the floor uniformly.
        uvicorn_logger.handlers = []
        uvicorn_logger.propagate = True
        uvicorn_logger.setLevel(logging.NOTSET)
