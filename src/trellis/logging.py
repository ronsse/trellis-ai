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
driver text it was built to drop (#1384). Stdlib handlers structlog does
not render through get the same withholding from
:class:`StoreDriverTextFilter`: uvicorn's own handlers through
:func:`uvicorn_log_config`, and fastmcp's handlers and
``logging.lastResort`` through :func:`install_store_driver_filter`.

Tracebacks printed outside logging, by an uncaught crash, use the same
rendering (#1387): :func:`install_crash_withholding` wraps
``sys.excepthook``, ``threading.excepthook`` and ``sys.unraisablehook``
(#1394) at every entry point, and the CLI's root group writes it through
:func:`write_withheld_crash_or_marker` before typer's pretty exceptions can
print. Where an entry point owns its event loop,
:func:`install_asyncio_withholding` covers asyncio's "Task exception was
never retrieved" record too.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import re
import sys
import threading
import traceback
from typing import TYPE_CHECKING, Any, TextIO, cast

import structlog

from trellis.errors import StoreDriverError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from structlog.typing import EventDict, WrappedLogger

#: What a withheld exception message reads as in a rendered traceback.
WITHHELD_MESSAGE = "<message withheld: below a StoreDriverError>"

#: Shortest withheld text the post-render guard searches a rendering for.
#: Shorter texts (``""``, ``"boom"``) occur in ordinary traceback text by
#: chance, so searching for them would only replace good renderings.
GUARD_MIN_CHARS = 8

#: The line the fail-closed fallback carries when the post-render guard
#: found withheld text in a finished rendering (#1387).
GUARD_FIRED_MARKER = (
    "store-driver-text guard fired: withheld text survived rendering, "
    "so the traceback was replaced"
)

#: Rendered lines the post-render guard never counts as a leak (#1398),
#: compared by exact equality after :func:`_guard_line`, never as a
#: substring or prefix. Each is a constant that carries no runtime data, so a
#: withheld text equal to one discloses nothing, and each prints in a safe
#: traceback on its own, where counting it would replace a good rendering.
#: A line that adds a host, port, user or DSN to one of these is not equal to
#: it and is still searched.
_GUARD_CONSTANT_LINES: frozenset[str] = frozenset(
    {
        # traceback's separator above an explicit ``__cause__``: fixed text.
        "The above exception was the direct cause of the following exception:",
        # traceback's separator above an implicit ``__context__``: fixed text.
        "During handling of the above exception, another exception occurred:",
        # traceback's header line: fixed text.
        "Traceback (most recent call last):",
        # libpq's hint under a refused TCP connection. The host, address and
        # port print on the line above it, never on this one.
        "Is the server running on that host and accepting TCP/IP connections?",
    }
)

#: A printed frame line that only marks a span (``^^^`` or ``~~^^``) under
#: the source line above it.
_CARET_LINE = re.compile(r"[\^~]+")

#: What Python 3.13 prints in place of the middle lines of a long statement.
_ELIDED_LINES = re.compile(r"\.\.\.<\d+ lines?>\.\.\.")

#: The ``TracebackException`` fields a ``SyntaxError`` prints its location
#: and source line from, besides ``msg``.
_SYNTAX_ERROR_FIELDS: tuple[str, ...] = (
    "filename",
    "lineno",
    "end_lineno",
    "offset",
    "end_offset",
    "text",
)

#: Set on the hooks :func:`install_crash_withholding` installs, so a second
#: call does not wrap a hook in itself.
_CRASH_HOOK_MARK = "_trellis_withholds_store_driver_text"

#: The ``filters`` key the stdlib filter is registered under in a
#: ``logging.config.dictConfig`` mapping (:func:`uvicorn_log_config`).
_FILTER_KEY = "withhold_store_driver_text"

#: Stdlib loggers that keep their own handlers and do not propagate, so a
#: record they log never reaches a handler trellis configures. ``fastmcp``
#: installs two ``RichHandler``s at import and logs a failed tool call with
#: ``exc_info``, chained from whatever the tool raised.
_OWN_HANDLER_LOGGERS: tuple[str, ...] = ("fastmcp",)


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


def _printed_children(
    te: traceback.TracebackException, exc: BaseException
) -> list[tuple[traceback.TracebackException, BaseException]]:
    """The exceptions a traceback prints under *te*, paired with their source.

    The chain link follows the rule ``TracebackException.format`` prints by:
    ``__cause__`` when set, otherwise ``__context__`` unless
    ``__suppress_context__``. An exception group's members follow, every
    one ``TracebackException`` built. It builds every member at every
    depth; only formatting truncates, at ``max_group_width`` and
    ``max_group_depth``, so a member walked here may never print (which
    costs nothing). It does stop at an exception it has already seen, which
    is how a cycle ends.
    """
    children: list[tuple[traceback.TracebackException, BaseException]] = []
    if te.__cause__ is not None and exc.__cause__ is not None:
        children.append((te.__cause__, exc.__cause__))
    elif (
        te.__context__ is not None
        and exc.__context__ is not None
        and not te.__suppress_context__
    ):
        children.append((te.__context__, exc.__context__))
    members = getattr(te, "exceptions", None)
    if members and isinstance(exc, BaseExceptionGroup):
        children.extend(zip(members, exc.exceptions, strict=False))
    return children


def _withhold(te: traceback.TracebackException, exc: BaseException) -> bool:
    """Replace *te*'s message and notes with :data:`WITHHELD_MESSAGE`.

    ``_str`` is the message ``TracebackException.format_exception_only``
    prints on 3.11 to 3.13. A ``SyntaxError`` (or subclass) does not print
    ``_str``: its text is built from ``msg``, ``filename``, ``lineno``,
    ``text`` and the offsets (#1387), so ``msg`` becomes the placeholder and
    the location and source-line fields are cleared, which prints the bare
    ``SyntaxError: <placeholder>`` line. Returns ``False`` when a field it
    must replace is missing, so the caller can fail closed rather than print
    a message it could not replace.
    """
    if not hasattr(te, "_str"):
        return False
    te._str = WITHHELD_MESSAGE
    te.__notes__ = None
    if isinstance(exc, SyntaxError):
        if not hasattr(te, "msg"):
            return False
        te.msg = WITHHELD_MESSAGE
        for field in _SYNTAX_ERROR_FIELDS:
            if hasattr(te, field):
                setattr(te, field, None)
    return True


def _withheld_texts(exc: BaseException) -> list[str]:
    """What the post-render guard must not find for a withheld *exc*.

    Its ``str()``, and for a ``SyntaxError`` its ``msg`` and source ``text``
    (``str()`` of one adds a location suffix that never prints verbatim).
    Its ``filename`` is left out: the same file can print as an ordinary
    frame. A ``str()`` that raises is skipped, as the traceback module
    itself prints a placeholder for it.

    Returned one line at a time, each normalized by :func:`_guard_line`,
    because an exception-group member prints every line of its message
    behind a ``|`` prefix, so a multi-line text never appears verbatim.
    Lines shorter than :data:`GUARD_MIN_CHARS` once normalized are left out.
    """
    candidates: list[object] = []
    # A ``str()`` that raises prints as a placeholder, so there is no text.
    with contextlib.suppress(Exception):
        candidates.append(str(exc))
    if isinstance(exc, SyntaxError):
        candidates.extend((exc.msg, exc.text))
    return [
        line
        for c in candidates
        if isinstance(c, str)
        for line in (_guard_line(raw) for raw in c.splitlines())
        if len(line) >= GUARD_MIN_CHARS
    ]


def _guard_line(line: str) -> str:
    """*line* without surrounding whitespace or an exception-group prefix.

    A group member's lines print behind ``    | `` (one ``|`` per nesting
    level), so leading whitespace and ``|`` are both stripped.
    """
    return line.lstrip(" \t|").strip()


def _frame_source_lines(te: traceback.TracebackException) -> set[str]:
    """The source lines *te*'s frames print, normalized by :func:`_guard_line`.

    Only lines that actually print (#1398). Python 3.11 and 3.12 print the
    first line of a statement. Python 3.13 prints a multi-line statement's
    significant lines and replaces the rest with ``...<N lines>...``, so its
    ``FrameSummary._original_lines`` holds lines that never print. Each frame
    is therefore formatted with ``StackSummary.format_frame_summary``, the
    method ``TracebackException.format`` prints every frame with on 3.11 to
    3.13, and its source lines are read from that output: the first line (the
    ``File "...", line N, in name`` header), caret lines and the elision
    marker are left out.
    """
    lines: set[str] = set()
    for frame in te.stack:
        printed = te.stack.format_frame_summary(frame)
        if not printed:
            continue
        for raw in printed.splitlines()[1:]:
            line = _guard_line(raw)
            if not line or _CARET_LINE.fullmatch(line):
                continue
            if _ELIDED_LINES.fullmatch(line):
                continue
            lines.add(line)
    return lines


def _survives_rendering(
    rendering: str, withheld: list[BaseException], frame_lines: set[str]
) -> bool:
    """Whether any withheld exception's text still appears in *rendering*.

    The post-render guard (#1387). ``_withhold`` replaces the fields the
    traceback module prints from today; a future Python that printed a
    message from somewhere else would leave it in the output, and only a
    check of the finished text notices.

    The check is line by line, both sides normalized by :func:`_guard_line`.
    A rendered line equal to a printed frame source line (*frame_lines*) is
    skipped: a driver that raises a fixed message, as psycopg's
    ``raise e.InterfaceError("the cursor is closed")`` does, prints that
    message on its own ``raise`` line, which is source text and no secret.
    So is a line in :data:`_GUARD_CONSTANT_LINES`, compared exactly (#1398).
    Each line of a withheld text is searched for on its own, and a line
    shorter than :data:`GUARD_MIN_CHARS` (8) characters is not searched for:
    texts such as ``""`` or ``"boom"`` occur in ordinary traceback text by
    chance, so searching for them would only replace good renderings.
    """
    needles = {text for exc in withheld for text in _withheld_texts(exc)}
    if not needles:
        return False
    for raw in rendering.splitlines():
        line = _guard_line(raw)
        if line in frame_lines or line in _GUARD_CONSTANT_LINES:
            continue
        if any(needle in line for needle in needles):
            return True
    return False


def _withheld_rendering(exc: BaseException) -> tuple[str, StoreDriverError] | None:
    """*exc*'s traceback with every message below a ``StoreDriverError`` withheld.

    Returns ``None`` when nothing the traceback prints for *exc* is a
    ``StoreDriverError``. Otherwise returns the rendering and the first
    (outermost) ``StoreDriverError`` found. The rendering is exactly
    ``traceback.format_exception(exc)``, joined and without its trailing
    newline as ``structlog.processors.format_exc_info`` leaves it, except
    that each exception printed below a ``StoreDriverError`` (its cause
    and context chain, and the members of any group in it) prints
    :data:`WITHHELD_MESSAGE` in place of its message and notes.

    The tree is built the way the renderers build it, with
    ``compact=True``: ``traceback.print_exception``, which both
    ``format_exc_info`` and ``logging.Formatter.formatException`` call,
    passes it. That is what makes the walk agree with what prints. With
    ``compact=False`` the tree also builds a ``__context__`` subtree that
    never prints when ``__cause__`` is set; built first, it marks a shared
    ``StoreDriverError`` as already seen, the printed cause path then reads
    ``None`` there, and the driver text prints unwithheld. A renderer that
    builds its tree differently is not covered by this rule.

    Fails closed to the one line ``<class>: <placeholder>`` when a field
    :func:`_withhold` must replace is missing, and, with
    :data:`GUARD_FIRED_MARKER` on a second line, when the post-render guard
    (:func:`_survives_rendering`) finds a withheld exception's text in the
    finished rendering. Every path that uses this walk (the structlog
    processor, the stdlib filter and the crash hooks) gets both.

    Scoping: what prints *above* the ``StoreDriverError`` is kept, by design.
    That includes a raw driver error raised while handling one (it is the
    outer exception, not below it) and notes added to the
    ``StoreDriverError`` itself.
    """
    # ``compact=True`` as ``traceback.print_exception`` builds it; see above.
    top = traceback.TracebackException.from_exception(exc, compact=True)
    first: StoreDriverError | None = None
    to_withhold: list[tuple[traceback.TracebackException, BaseException]] = []
    frame_lines: set[str] = set()
    # Iterative, top first: a chain can be longer than the recursion limit.
    stack: list[tuple[traceback.TracebackException, BaseException, bool]] = [
        (top, exc, False)
    ]
    while stack:
        te, current, below = stack.pop()
        frame_lines |= _frame_source_lines(te)
        if below:
            to_withhold.append((te, current))
        is_driver_error = isinstance(current, StoreDriverError)
        if is_driver_error and first is None:
            first = cast("StoreDriverError", current)
        stack.extend(
            (child_te, child, below or is_driver_error)
            for child_te, child in reversed(_printed_children(te, current))
        )
    if first is None:
        return None
    fallback = f"{type(exc).__qualname__}: {WITHHELD_MESSAGE}"
    if not all(_withhold(te, current) for te, current in to_withhold):
        # Fail closed: no message at all rather than one left unreplaced.
        return fallback, first
    rendering = "".join(top.format()).removesuffix("\n")
    if _survives_rendering(
        rendering, [current for _, current in to_withhold], frame_lines
    ):
        # Fail closed after the fact, and say so (#1387).
        return f"{fallback}\n{GUARD_FIRED_MARKER}", first
    return rendering, first


def withhold_store_driver_text(
    _logger: WrappedLogger, _method_name: str, event_dict: EventDict
) -> EventDict:
    """Keep a wrapped driver error's text out of a rendered traceback (#1384).

    A :class:`~trellis.errors.StoreDriverError` carries a type-only message and
    keeps the driver's own exception, whose text can carry a connection
    string, as its ``__cause__``. A log call with ``exc_info`` renders that
    whole chain. When the event's exception, or any exception the traceback
    prints for it (its chain and the members of any exception group in it),
    is a ``StoreDriverError``, this replaces ``exc_info`` with an
    ``exception`` string that keeps every frame and class name and withholds
    the message and notes of each exception printed below a
    ``StoreDriverError`` (see :func:`_withheld_rendering` for the exact
    rendering and its scoping: what prints above it is kept). It also adds
    the outermost such error's ``error_class`` and ``retryable`` to the event
    unless the call set them.

    A caller's own ``exception=`` key is treated as ``format_exc_info``
    treats it: kept when the event has no ``exc_info`` (this processor then
    does nothing), and replaced by the rendered traceback when it does,
    which is what ``format_exc_info`` writes there for any other exception.

    Must run before the processor that renders ``exc_info``
    (``format_exc_info``, or ``ConsoleRenderer`` itself). Any other event is
    returned untouched.
    """
    exc = _logged_exception(event_dict.get("exc_info"))
    if exc is None:
        return event_dict
    withheld = _withheld_rendering(exc)
    if withheld is None:
        return event_dict
    rendering, driver_error = withheld
    del event_dict["exc_info"]
    event_dict["exception"] = rendering
    event_dict.setdefault("error_class", driver_error.error_class)
    event_dict.setdefault("retryable", driver_error.retryable)
    return event_dict


class StoreDriverTextFilter(logging.Filter):
    """The stdlib-handler form of :func:`withhold_store_driver_text`.

    For handlers trellis does not render through structlog: uvicorn's own
    (:func:`uvicorn_log_config`), fastmcp's ``RichHandler``\\ s and
    ``logging.lastResort`` (:func:`install_store_driver_filter`). When a
    record's ``exc_info`` prints a ``StoreDriverError``, the filter stores
    the withheld rendering in ``record.exc_text``, which
    ``logging.Formatter.format`` prints as the traceback, and sets
    ``exc_info`` to ``(None, None, None)``. That empty triple, rather than
    ``None``, keeps ``RichHandler`` from building a rich traceback out of the
    live exception and keeps fastmcp's other handler, which accepts only
    records whose ``exc_info is None``, from printing the line a second time.
    Every other record passes through unchanged. It never drops a record.

    Attach it to a *handler*: a logger's filters do not run for records that
    propagate to it from a child logger. The one logger it is attached to,
    ``asyncio`` (:func:`install_asyncio_withholding`), is the logger asyncio
    logs its records on.

    A rewritten record suits ``logging.Formatter``, which prints
    ``exc_text``. Handed later to a structlog ``ProcessorFormatter``, it
    loses its traceback: that formatter reads ``exc_info``, not ``exc_text``,
    and finds the empty triple. No shipped path reaches one: the API's
    ``ProcessorFormatter`` sits on the root handler, which this filter is
    not attached to, and ``trellis_api.logging.configure_logging`` removes
    the ``asyncio`` logger's filter before installing it.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        # Wrapped whole, like the crash hooks (#1398): a filter that raises
        # makes ``logging`` drop the record, and the asyncio logger's
        # "Task exception was never retrieved" would vanish. On failure the
        # record is kept and rewritten to the fixed marker, so it still
        # prints nothing of the exception.
        try:
            exc = _logged_exception(record.exc_info)
            if exc is None:
                return True
            withheld = _withheld_rendering(exc)
            if withheld is not None:
                record.exc_text = withheld[0]
                record.exc_info = (None, None, None)
        except Exception:  # fail closed, never drop the record
            record.msg = _crash_marker(_record_exception_type(record))
            record.args = ()
            record.exc_info = None
            record.exc_text = None
        return True


def _record_exception_type(record: logging.LogRecord) -> type[BaseException]:
    """The class of the exception *record* carries, or ``Exception``; never raises."""
    exc_info = record.exc_info
    first = exc_info[0] if isinstance(exc_info, tuple) and exc_info else None
    if isinstance(first, type) and issubclass(first, BaseException):
        return first
    if isinstance(exc_info, BaseException):
        return type(exc_info)
    return Exception


def write_withheld_crash(exc: BaseException, *, header: str = "") -> bool:
    """Print *exc*'s withheld traceback to stderr if it prints a ``StoreDriverError``.

    For a crash traceback printed outside logging (#1387). When nothing the
    traceback prints for *exc* is a ``StoreDriverError`` this writes nothing
    and returns ``False``, so the caller prints the traceback as it always
    did. Otherwise it writes *header*, then the rendering
    :func:`withhold_store_driver_text` logs (``traceback.print_exception``'s
    text with each message below the ``StoreDriverError`` withheld), and
    returns ``True``.
    """
    withheld = _withheld_rendering(exc)
    if withheld is None:
        return False
    stream = _current_stderr()
    if stream is not None:
        stream.write(f"{header}{withheld[0]}\n")
        stream.flush()
    return True


def _crash_marker(exc_type: type[BaseException]) -> str:
    """The fixed text printed in place of a traceback whose rendering raised."""
    return f"{exc_type.__qualname__}: <traceback withheld: rendering failed>"


def _write_crash_fallback(exc_type: type[BaseException]) -> None:
    """The line a crash hook prints when rendering itself raised: no text."""
    stream = _current_stderr()
    if stream is not None:
        stream.write(f"{_crash_marker(exc_type)}\n")
        stream.flush()


def write_withheld_crash_or_marker(exc: BaseException, *, header: str = "") -> bool:
    """:func:`write_withheld_crash`, failing closed if it raises (#1398).

    Writing the withheld traceback is an advisory step on a crash path, so it
    is wrapped whole: whatever it raises, the one fixed line
    ``<class>: <traceback withheld: rendering failed>`` is written in its
    place and ``True`` is returned, because a raise escaping here would print
    the crash's chain raw. Returns ``False``, having written nothing, only
    when :func:`write_withheld_crash` found no ``StoreDriverError`` to
    withhold. Every crash hook here and the CLI and ``extract_refresh``
    boundaries use it.
    """
    try:
        return write_withheld_crash(exc, header=header)
    except Exception:  # wrapped whole: a raise here prints the chain raw
        _write_crash_fallback(type(exc))
        return True


def _withholding_excepthook(
    previous: Callable[[type[BaseException], BaseException, TracebackType | None], Any],
) -> Callable[[type[BaseException], BaseException, TracebackType | None], None]:
    def hook(
        exc_type: type[BaseException],
        exc_value: BaseException,
        tb: TracebackType | None,
    ) -> None:
        if not write_withheld_crash_or_marker(exc_value):
            previous(exc_type, exc_value, tb)

    setattr(hook, _CRASH_HOOK_MARK, True)
    return hook


def _withholding_threading_excepthook(
    previous: Callable[[threading.ExceptHookArgs], Any],
) -> Callable[[threading.ExceptHookArgs], None]:
    def hook(args: threading.ExceptHookArgs) -> None:
        exc_value = args.exc_value
        if args.exc_type is SystemExit or exc_value is None:
            previous(args)
            return
        name = args.thread.name if args.thread is not None else threading.get_ident()
        header = f"Exception in thread {name}:\n"
        if not write_withheld_crash_or_marker(exc_value, header=header):
            previous(args)

    setattr(hook, _CRASH_HOOK_MARK, True)
    return hook


def _unraisable_header(unraisable: Any) -> str:
    """The line ``sys.__unraisablehook__`` prints above the traceback."""
    err_msg = unraisable.err_msg or "Exception ignored in"
    if unraisable.object is None:
        return f"{err_msg}:\n"
    try:
        shown = repr(unraisable.object)
    except Exception:  # what the default hook prints for a failing repr()
        shown = "<object repr() failed>"
    return f"{err_msg}: {shown}\n"


def _withholding_unraisablehook(
    previous: Callable[[Any], Any],
) -> Callable[[Any], None]:
    # ``Any`` because ``sys.UnraisableHookArgs`` is a typeshed-only name.
    def hook(unraisable: Any) -> None:
        exc_value = unraisable.exc_value
        if exc_value is None:
            previous(unraisable)
            return
        header = _unraisable_header(unraisable)
        if not write_withheld_crash_or_marker(exc_value, header=header):
            previous(unraisable)

    setattr(hook, _CRASH_HOOK_MARK, True)
    return hook


def install_crash_withholding() -> None:
    """Withhold driver text from uncaught crash tracebacks (#1387, #1394).

    Wraps ``sys.excepthook``, ``threading.excepthook`` and
    ``sys.unraisablehook``: a crash whose traceback prints a
    ``StoreDriverError`` is written by :func:`write_withheld_crash_or_marker`,
    and any other goes to the hook that was installed before, so its output
    is unchanged. Idempotent. Call it where a process starts (the
    ``trellis-mcp``, ``trellis-api`` and ``trellis-session-capture`` entry
    functions and ``python -m trellis_cli.extract_refresh``), not at import
    of a library module. The CLI calls it from its root group's ``invoke``:
    ``Typer.__call__`` replaces ``sys.excepthook`` with typer's own hook on
    every call, before ``invoke`` runs, so installing there wraps typer's
    hook, and a crash the group does not catch (a ``BaseExceptionGroup``)
    still prints withheld.
    """
    if not getattr(sys.excepthook, _CRASH_HOOK_MARK, False):
        sys.excepthook = _withholding_excepthook(sys.excepthook)
    if not getattr(threading.excepthook, _CRASH_HOOK_MARK, False):
        threading.excepthook = _withholding_threading_excepthook(threading.excepthook)
    if not getattr(sys.unraisablehook, _CRASH_HOOK_MARK, False):
        sys.unraisablehook = _withholding_unraisablehook(sys.unraisablehook)


#: The stdlib logger asyncio's default exception handler logs on.
_ASYNCIO_LOGGER = "asyncio"


def install_asyncio_withholding() -> None:
    """Withhold driver text from asyncio's unretrieved-task record (#1394).

    asyncio's default exception handler logs "Task exception was never
    retrieved" on the ``asyncio`` logger with ``exc_info``. This adds
    :class:`StoreDriverTextFilter` to that *logger*, so the record is
    withheld before any handler sees it, whichever handler that is.
    Idempotent.

    Call it only where the entry point owns its event loop: the CLI (whose
    commands run ``asyncio.run``), ``python -m trellis_cli.extract_refresh``
    and ``trellis-session-capture``. Not under uvicorn or the MCP framework,
    which own their loops: the API's root handler renders through structlog's
    ``ProcessorFormatter``, which reads ``exc_info`` and would print the
    filter's empty triple instead of the traceback, so
    ``trellis_api.logging.configure_logging`` removes the filter with
    :func:`remove_asyncio_withholding` (``trellis serve`` starts uvicorn
    inside the CLI process).
    """
    logger = logging.getLogger(_ASYNCIO_LOGGER)
    if not any(isinstance(f, StoreDriverTextFilter) for f in logger.filters):
        logger.addFilter(StoreDriverTextFilter())


def remove_asyncio_withholding() -> None:
    """Undo :func:`install_asyncio_withholding`; a no-op when it is absent."""
    logger = logging.getLogger(_ASYNCIO_LOGGER)
    for f in [f for f in logger.filters if isinstance(f, StoreDriverTextFilter)]:
        logger.removeFilter(f)


def _attach_filter(handler: logging.Handler) -> None:
    if not any(isinstance(f, StoreDriverTextFilter) for f in handler.filters):
        handler.addFilter(StoreDriverTextFilter())


def install_store_driver_filter() -> None:
    """Attach :class:`StoreDriverTextFilter` where structlog does not render.

    Covers ``logging.lastResort``, which prints a stdlib record carrying
    ``exc_info`` (mcp, starlette, anyio, psycopg) in a process whose root
    logger has no handler (the CLI, the MCP server and the workers), and the
    handlers of each logger in :data:`_OWN_HANDLER_LOGGERS` that has been
    created. Idempotent. Call it after the library has installed its
    handlers: ``trellis.mcp.app`` calls it once ``fastmcp`` is imported, and
    :func:`configure_stderr_logging` calls it too.
    """
    if logging.lastResort is not None:
        _attach_filter(logging.lastResort)
    for name in _OWN_HANDLER_LOGGERS:
        logger = logging.Logger.manager.loggerDict.get(name)
        if isinstance(logger, logging.Logger):
            for handler in logger.handlers:
                _attach_filter(handler)


def uvicorn_log_config() -> dict[str, Any]:
    """uvicorn's default ``log_config`` with :class:`StoreDriverTextFilter` added.

    ``uvicorn.run`` (and ``uvicorn.Config``) apply ``log_config`` with
    ``dictConfig`` after trellis configures logging, giving the ``uvicorn``
    loggers their own handlers that do not propagate. Passing this deep copy
    of ``uvicorn.config.LOGGING_CONFIG`` keeps uvicorn's format and access
    log exactly as they are and adds the filter to every handler, so the
    "Exception in ASGI application" traceback withholds driver text.
    """
    from uvicorn.config import LOGGING_CONFIG  # noqa: PLC0415

    config = copy.deepcopy(LOGGING_CONFIG)
    config.setdefault("filters", {})[_FILTER_KEY] = {"()": StoreDriverTextFilter}
    for handler in config["handlers"].values():
        handler.setdefault("filters", []).append(_FILTER_KEY)
    return config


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
    # Stdlib records structlog never sees: ``lastResort`` and fastmcp's own
    # handlers (#1384).
    install_store_driver_filter()


__all__ = [
    "GUARD_FIRED_MARKER",
    "GUARD_MIN_CHARS",
    "WITHHELD_MESSAGE",
    "StoreDriverTextFilter",
    "configure_stderr_logging",
    "install_asyncio_withholding",
    "install_crash_withholding",
    "install_store_driver_filter",
    "lazy_stderr_stream",
    "remove_asyncio_withholding",
    "uvicorn_log_config",
    "withhold_store_driver_text",
    "write_withheld_crash",
    "write_withheld_crash_or_marker",
]
