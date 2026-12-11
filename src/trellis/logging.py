"""Shared structlog configuration for stdio-style processes.

Both the Trellis CLI and the MCP server reserve stdout for their
output (``--format json`` payloads and JSON-RPC frames respectively).
structlog's default ``PrintLoggerFactory`` writes to stdout, which
corrupts that channel. Routing logs to ``sys.stderr`` keeps them
visible to operators while leaving stdout exclusively for protocol /
payload traffic.

The stream is resolved **per write** rather than at configure time —
see :class:`_LazyStderr` for why that distinction is load-bearing.

The Trellis API uses a richer config (``trellis_api.logging``) that
bridges uvicorn's stdlib loggers and supports JSON output for log
shippers — this module is intentionally narrower.

Both configurations run :func:`withhold_store_driver_text` before the
exception renderer, so a logged ``StoreDriverError`` never prints the
driver text it was built to drop (#1384).
"""

from __future__ import annotations

import logging
import os
import sys
import traceback
from typing import TYPE_CHECKING, Any, TextIO, cast

import structlog

from trellis.errors import StoreDriverError

if TYPE_CHECKING:
    from structlog.typing import EventDict, WrappedLogger

#: What a withheld exception message reads as in a rendered traceback.
WITHHELD_MESSAGE = "<message withheld: below a StoreDriverError>"

_CAUSE_SEPARATOR = (
    "\nThe above exception was the direct cause of the following exception:\n\n"
)
_CONTEXT_SEPARATOR = (
    "\nDuring handling of the above exception, another exception occurred:\n\n"
)


def _logged_exception(exc_info: Any) -> BaseException | None:
    """The exception an event's ``exc_info`` value names, as structlog reads it.

    Mirrors ``structlog.processors._figure_out_exc_info``: an exception
    instance, an ``exc_info`` tuple, or any other true value meaning "the
    exception being handled now".
    """
    if isinstance(exc_info, BaseException):
        return exc_info
    if isinstance(exc_info, tuple):
        return exc_info[1] if len(exc_info) == 3 else None  # noqa: PLR2004
    if exc_info:
        return sys.exc_info()[1]
    return None


def _printed_chain(top: BaseException) -> list[tuple[BaseException, str]]:
    """The exceptions a traceback prints for *top*, top first.

    Each entry pairs an exception with the separator that links it to the one
    before it in the list (``""`` for *top*). The walk follows the rule the
    ``traceback`` module prints by: ``__cause__`` when set, otherwise
    ``__context__`` unless ``__suppress_context__``.
    """
    chain: list[tuple[BaseException, str]] = []
    seen: set[int] = set()
    current: BaseException | None = top
    link = ""
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append((current, link))
        if current.__cause__ is not None:
            current, link = current.__cause__, _CAUSE_SEPARATOR
        elif current.__context__ is not None and not current.__suppress_context__:
            current, link = current.__context__, _CONTEXT_SEPARATOR
        else:
            current = None
    return chain


def _class_name(exc: BaseException) -> str:
    """The exception's class as the ``traceback`` module names it."""
    cls = type(exc)
    module = cls.__module__
    if module in ("__main__", "builtins"):
        return cls.__qualname__
    return f"{module}.{cls.__qualname__}"


def _render_withholding(
    chain: list[tuple[BaseException, str]], first_withheld: int
) -> str:
    """Render *chain* as ``traceback`` would, withholding the lower messages.

    Every exception from index *first_withheld* on keeps its frames and its
    class name; its message and its notes are replaced by
    :data:`WITHHELD_MESSAGE`. The rest render exactly as
    ``traceback.format_exception`` renders them. The result drops one trailing
    newline, as ``structlog.processors.format_exc_info`` does.
    """
    parts: list[str] = []
    # Printed oldest (deepest) first, as the traceback module does.
    for index in range(len(chain) - 1, -1, -1):
        exc, _ = chain[index]
        if exc.__traceback__ is not None:
            parts.append("Traceback (most recent call last):\n")
            parts.extend(traceback.format_tb(exc.__traceback__))
        if index >= first_withheld:
            parts.append(f"{_class_name(exc)}: {WITHHELD_MESSAGE}\n")
        else:
            parts.extend(traceback.format_exception_only(type(exc), exc))
        if index > 0:
            parts.append(chain[index][1])
    rendered = "".join(parts)
    return rendered.removesuffix("\n")


def withhold_store_driver_text(
    _logger: WrappedLogger, _method_name: str, event_dict: EventDict
) -> EventDict:
    """Keep a wrapped driver error's text out of a rendered traceback (#1384).

    A :class:`~trellis.errors.StoreDriverError` carries a type-only message and
    keeps the driver's own exception, whose text can carry a connection
    string, as its ``__cause__``. A log call with ``exc_info`` renders that
    whole chain. When the event's exception, or any exception in the chain a
    traceback prints for it, is a ``StoreDriverError``, this replaces
    ``exc_info`` with an ``exception`` string that keeps every frame and class
    name and withholds the message of each exception printed below the first
    ``StoreDriverError``. It also adds that error's ``error_class`` and
    ``retryable`` to the event unless the call set them.

    Must run before the processor that renders ``exc_info``
    (``format_exc_info``, or ``ConsoleRenderer`` itself). Any other event is
    returned untouched.
    """
    exc = _logged_exception(event_dict.get("exc_info"))
    if exc is None:
        return event_dict
    chain = _printed_chain(exc)
    first = next(
        (i for i, (e, _) in enumerate(chain) if isinstance(e, StoreDriverError)),
        None,
    )
    if first is None:
        return event_dict
    driver_error = cast("StoreDriverError", chain[first][0])
    del event_dict["exc_info"]
    event_dict["exception"] = _render_withholding(chain, first + 1)
    event_dict.setdefault("error_class", driver_error.error_class)
    event_dict.setdefault("retryable", driver_error.retryable)
    return event_dict


def _current_stderr() -> TextIO | None:
    """The process's stderr *right now*, or ``None`` if it has none.

    ``sys.stderr`` is ``None`` in a detached GUI process (``pythonw.exe``,
    some frozen bundles), so ``sys.__stderr__`` is consulted second. When
    both are ``None`` there is genuinely nowhere to write.

    ``sys.stdout`` is deliberately **not** a fallback. It carries JSON-RPC
    frames under the MCP server and ``--format json`` payloads under the
    CLI; a log line on either corrupts the exact channel this module
    exists to protect. Dropping a log line is recoverable, corrupting a
    protocol stream is not.

    Nor is the drop announced, and that is not an oversight: the channel one
    would announce on is the channel that is missing. CPython makes the same
    call — ``warnings._showwarnmsg_impl`` reads ``sys.stderr`` and returns
    silently when it is ``None``, commenting that warnings are simply lost
    under ``pythonw``. Counting the drops was considered and rejected for
    the same reason: a counter needs a reader, the only reader would have to
    surface it on stdout, and read-side logging state has no home in
    ``write_config`` (which is write-behaviour only, by design). An explicit
    ``TRELLIS_LOG_FILE`` sink is the real answer if this host ever matters —
    that is a feature, not part of closing #377.
    """
    stream = sys.stderr
    if stream is None:
        stream = sys.__stderr__
    return stream


class _LazyStderr:
    """Write-only file proxy that resolves ``sys.stderr`` at write time.

    ``structlog.configure`` stores its ``logger_factory`` in *process-global*
    state, so ``PrintLoggerFactory(file=sys.stderr)`` captures whatever object
    ``sys.stderr`` named at configure time and keeps it alive far beyond the
    caller that configured it.

    That is a live defect, not a hypothetical (#377). Click's ``CliRunner``
    redirects ``sys.stderr`` to a temporary buffer for the duration of
    ``invoke()``; a Trellis CLI command calls :func:`configure_stderr_logging`
    on the way in, capturing that buffer into the global config; ``invoke()``
    returns and click **closes** it. Every later ``logger.*`` call anywhere in
    the process then raises ``ValueError: I/O operation on closed file`` — 109
    tests across 23 directories on one CI run, each failing at whatever logged
    next rather than at the ``CliRunner`` call responsible.

    Deferring the lookup means the global config holds a *rule* ("whatever
    stderr is now") instead of a *handle*, so a redirection that ends takes
    its stream with it. No caller needs a special ``CliRunner``, and the
    containment shipped in #370 becomes belt-and-braces rather than
    load-bearing.

    Only ``write`` and ``flush`` are implemented, which is the whole surface
    structlog's ``WriteLogger`` uses. One consequence, latent today: its
    ``__getstate__`` / ``__deepcopy__`` special-case ``sys.stdout`` and
    ``sys.stderr`` and raise for anything else, so a bound logger built from
    this factory can no longer be pickled across a ``multiprocessing``
    boundary. Nothing in ``src/`` does that; ``trellis_workers`` is where it
    would surface, and the error would not point here.
    A closed *real* stderr still raises, exactly as it did before — that is a
    genuine error, and swallowing it would trade a loud failure for a silent
    one.
    """

    def write(self, data: str) -> int:
        stream = _current_stderr()
        if stream is None:
            return 0
        return stream.write(data)

    def flush(self) -> None:
        stream = _current_stderr()
        if stream is not None:
            stream.flush()


#: Module-level singleton. structlog keys a per-file write lock off the file
#: object in a ``WeakKeyDictionary``, so a stable instance means one lock for
#: the process rather than a fresh one per ``configure_stderr_logging`` call.
_STDERR_PROXY = _LazyStderr()


def lazy_stderr_stream() -> TextIO:
    """The shared write-time-resolved stderr proxy.

    Any logging setup that would otherwise capture a stream *handle* should
    take this instead. ``logging.StreamHandler()``,
    ``structlog.PrintLoggerFactory(file=...)`` and
    ``structlog.WriteLoggerFactory(file=sys.stderr)`` all bake whatever object
    the stream named at construction time and keep writing to it after a
    redirection ends — the defect this module exists to close (#377), and the
    one :mod:`trellis_api.logging`'s stdlib bridge had (#430).

    Note which form is listed: ``PrintLoggerFactory()`` with **no** argument
    is the one member of that family that does *not* bake, because
    ``PrintLogger.msg`` passes ``file=None`` to ``print`` whenever its file is
    the import-time ``sys.stdout``. #430 was written up as though it did, and
    the correction is recorded in :mod:`trellis_api.logging`'s docstring
    rather than left to be re-derived.

    Deliberately the singleton rather than a fresh instance per caller:
    structlog keys its per-file write lock off the file object, and
    ``logging`` installs the handler process-wide, so a second instance would
    buy a second lock and nothing else.

    ``cast`` for the reason given at the ``WriteLoggerFactory`` call below —
    both structlog and ``logging.StreamHandler`` are typed against ``TextIO``
    while exercising only ``write`` and ``flush``.
    """
    return cast("TextIO", _STDERR_PROXY)


def configure_stderr_logging() -> None:
    """Route structlog output to stderr; honour ``TRELLIS_LOG_LEVEL``."""
    level_name = os.environ.get("TRELLIS_LOG_LEVEL", "INFO").strip().upper()
    level = getattr(logging, level_name, logging.INFO)

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            withhold_store_driver_text,
            structlog.processors.format_exc_info,
            structlog.dev.ConsoleRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(level),
        # ``WriteLogger`` rather than ``PrintLogger``: its ``msg`` is one
        # ``write(message + "\n")`` under the lock, where ``PrintLogger``
        # goes through ``print()`` and issues ``write(message)`` and
        # ``write("\n")`` separately. With a lazily-resolved stream those are
        # two lookups, so a ``sys.stderr`` swap landing between them (another
        # thread's ``redirect_stderr``) would tear one line across two
        # streams — structlog's per-file lock cannot help, being keyed on the
        # proxy while the swap is external. Same bytes out, one resolution
        # fewer, and structlog documents it as the faster of the two.
        #
        # ``cast`` because structlog types this as ``TextIO`` while only
        # exercising ``write`` / ``flush``; a full ``io.TextIOBase`` subclass
        # would add a dozen unreachable methods to satisfy a nominal type.
        logger_factory=structlog.WriteLoggerFactory(file=lazy_stderr_stream()),
        # Kept, and now free of the hazard it used to compound: the cached
        # logger holds the proxy, not a stream, so caching can no longer pin
        # a dead handle. It still caches the *level* filter, which is what
        # ``tests.structlog_isolation.clear_cached_logger_proxies`` is for.
        cache_logger_on_first_use=True,
    )


__all__ = [
    "WITHHELD_MESSAGE",
    "configure_stderr_logging",
    "lazy_stderr_stream",
    "withhold_store_driver_text",
]
