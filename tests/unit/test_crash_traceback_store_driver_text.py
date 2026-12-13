"""Crash tracebacks and ``SyntaxError``\\ s below a ``StoreDriverError`` (#1387).

#1384 withheld a ``StoreDriverError``'s driver text in log output. This
covers what that left open, all through the same walk
(``trellis.logging._withheld_rendering``):

- the crash hooks the ``trellis-mcp``, ``trellis-api`` and
  ``trellis-session-capture`` entry functions install (``sys.excepthook``
  and ``threading.excepthook``);
- a ``SyntaxError`` below a ``StoreDriverError``, whose printed text comes
  from its own fields rather than its message;
- the post-render guard, which replaces a rendering that still holds a
  withheld exception's text;
- ``python -m trellis_cli.extract_refresh`` configuring logging first and
  withholding its own crashes.

#1398 and #1394 added: the guard skipping only frame lines that print and
an exact list of constant lines, the hooks failing closed, the
``sys.unraisablehook`` and asyncio's unretrieved-task record.

The CLI's crash path is in ``tests/unit/cli/test_crash_traceback_withholding.py``.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import runpy
import sys
import threading
import traceback
import types
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

import trellis.logging as trellis_logging_mod
from trellis.errors import StoreDriverError
from trellis.logging import (
    GUARD_FIRED_MARKER,
    GUARD_MIN_CHARS,
    WITHHELD_MESSAGE,
    StoreDriverTextFilter,
    install_asyncio_withholding,
    install_crash_withholding,
    withhold_store_driver_text,
    write_withheld_crash,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from types import TracebackType

# Obviously fake, and joined at runtime so no scanner reads a literal.
_PASSWORD = "SECRET" + "PW"
_DSN = "postgresql://u:" + _PASSWORD + "@h/db"
_ORDINARY = "ordinary crash text 7c2e"


class _Stop(Exception):  # noqa: N818 - a sentinel, not an error
    """Ends an entry function right after it installs its hooks."""


def _driver_error(cause: BaseException) -> StoreDriverError:
    exc = StoreDriverError(
        "document store get failed (ConnectionError)",
        store="document",
        error_class=type(cause).__name__,
        retryable=True,
    )
    exc.__cause__ = cause
    return exc


def _crash_over(raise_driver_text: Any) -> RuntimeError:
    """An untyped crash chained from a ``StoreDriverError`` over *raise_driver_text*."""
    try:
        try:
            raise_driver_text()
        except Exception as driver:
            raise _driver_error(driver) from driver
    except StoreDriverError as wrapped:
        try:
            msg = "handler gave up"
            raise RuntimeError(msg) from wrapped  # noqa: TRY301
        except RuntimeError as exc:
            return exc
    msg = "unreachable"
    raise AssertionError(msg)


def _raise_connection_error() -> NoReturn:
    text = f"connection to {_DSN} failed"
    raise ConnectionError(text)


def _raise_syntax_error() -> NoReturn:
    message = f"bad option near {_PASSWORD}"
    details = ("/etc/app/" + _PASSWORD + ".conf", 3, 7, f"dsn = {_DSN}\n", 3, 12)
    raise SyntaxError(message, details)


def _raise_indentation_error() -> NoReturn:
    message = f"unexpected indent near {_PASSWORD}"
    details = ("/etc/app/" + _PASSWORD + ".py", 2, 1, f"  dsn = {_DSN}\n")
    raise IndentationError(message, details)


def _assert_withheld(out: str) -> None:
    assert _PASSWORD not in out
    assert GUARD_FIRED_MARKER not in out
    assert "RuntimeError: handler gave up" in out


# ---------------------------------------------------------------------------
# SyntaxError: the log path and the crash path share one walk
# ---------------------------------------------------------------------------


_SYNTAX_RAISERS = [
    pytest.param(_raise_syntax_error, "SyntaxError", id="syntax-error"),
    pytest.param(_raise_indentation_error, "IndentationError", id="subclass"),
]


@pytest.mark.parametrize(("raiser", "name"), _SYNTAX_RAISERS)
def test_a_syntax_error_below_one_is_withheld_in_the_log_path(
    raiser: Any, name: str
) -> None:
    exc = _crash_over(raiser)
    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    out = str(event["exception"])
    _assert_withheld(out)
    # The placeholder line, with no location or source line above it.
    assert f"{name}: {WITHHELD_MESSAGE}" in out
    assert "/etc/app/" not in out
    assert "dsn = " not in out

    record = logging.LogRecord("t", logging.ERROR, __file__, 1, "x", None, None)
    record.exc_info = (type(exc), exc, exc.__traceback__)
    StoreDriverTextFilter().filter(record)
    assert record.exc_text == out


@pytest.mark.parametrize(("raiser", "name"), _SYNTAX_RAISERS)
def test_a_syntax_error_below_one_is_withheld_in_the_crash_path(
    raiser: Any, name: str, capsys: pytest.CaptureFixture[str]
) -> None:
    exc = _crash_over(raiser)
    assert write_withheld_crash(exc) is True
    err = capsys.readouterr().err
    _assert_withheld(err)
    assert f"{name}: {WITHHELD_MESSAGE}" in err


def test_a_syntax_error_with_no_store_driver_error_still_prints_in_full() -> None:
    try:
        _raise_syntax_error()
    except SyntaxError as caught:
        exc = caught
    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert event["exc_info"] is exc


# ---------------------------------------------------------------------------
# The post-render guard
# ---------------------------------------------------------------------------


def _withhold_nothing(_te: traceback.TracebackException, _exc: BaseException) -> bool:
    """A defective withholding: reports success and replaces nothing."""
    return True


def test_the_guard_replaces_a_rendering_that_kept_the_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)
    exc = _crash_over(_raise_connection_error)

    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    expected = f"RuntimeError: {WITHHELD_MESSAGE}\n{GUARD_FIRED_MARKER}"
    assert event["exception"] == expected

    assert write_withheld_crash(exc) is True
    assert capsys.readouterr().err == expected + "\n"


def test_the_guard_catches_a_syntax_errors_own_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``str()`` of a ``SyntaxError`` never prints verbatim; ``msg`` and ``text`` do."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)
    exc = _crash_over(_raise_syntax_error)
    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert GUARD_FIRED_MARKER in str(event["exception"])
    assert _PASSWORD not in str(event["exception"])


def test_the_guard_ignores_texts_under_its_threshold() -> None:
    """An empty or short withheld message occurs in any traceback by chance."""
    assert GUARD_MIN_CHARS == 8

    def _raise_short() -> NoReturn:
        try:
            raise ConnectionError  # noqa: TRY301 - str() == ""
        except ConnectionError as inner:
            msg = "line"
            raise OSError(msg) from inner  # "line" prints in every frame

    exc = _crash_over(_raise_short)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert "Traceback (most recent call last)" in out
    assert f"OSError: {WITHHELD_MESSAGE}" in out


def _withhold_all_but_text(
    te: traceback.TracebackException, _exc: BaseException
) -> bool:
    """A defective withholding that leaves a ``SyntaxError``'s source line."""
    te._str = WITHHELD_MESSAGE
    if hasattr(te, "msg"):
        te.msg = WITHHELD_MESSAGE
        for field in ("filename", "lineno", "end_lineno", "offset", "end_offset"):
            setattr(te, field, None)
    return True


def test_the_guard_searches_for_a_syntax_errors_source_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only ``text`` is left to leak here, so only the ``text`` check catches it."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_all_but_text)
    exc = _crash_over(_raise_syntax_error)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER in out
    assert _PASSWORD not in out


@pytest.mark.parametrize(
    ("message", "fires"),
    [
        pytest.param("Qz7#Kp2!", True, id="exactly-the-threshold"),
        pytest.param("Qz7#Kp2", False, id="one-under"),
    ],
)
def test_the_guard_threshold_is_inclusive_at_eight_characters(
    monkeypatch: pytest.MonkeyPatch, message: str, *, fires: bool
) -> None:
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)

    def _raise() -> NoReturn:
        raise ConnectionError(message)

    exc = _crash_over(_raise)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert (GUARD_FIRED_MARKER in out) is fires


def _raise_a_fixed_message() -> NoReturn:
    # A literal on purpose: it prints on the raise line, as psycopg's do.
    raise ConnectionError("the connection is closed")  # noqa: EM101, TRY003


def test_a_fixed_message_on_its_own_raise_line_does_not_fire_the_guard() -> None:
    """A driver's literal ``raise`` line is source text, not a leak (#1387 round 1)."""
    exc = _crash_over(_raise_a_fixed_message)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert 'raise ConnectionError("the connection is closed")' in out
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in out


def test_the_guard_still_fires_when_that_fixed_message_prints_as_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Skipping the ``raise`` line skips only that line, not the text."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)
    exc = _crash_over(_raise_a_fixed_message)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert out == f"RuntimeError: {WITHHELD_MESSAGE}\n{GUARD_FIRED_MARKER}"


def test_a_closed_psycopg_cursor_keeps_its_frames() -> None:
    """psycopg raises fixed messages from lines that print as frames."""
    psycopg = pytest.importorskip("psycopg")
    from trellis.stores.driver_errors import store_error_from_driver

    # No server: a connection that failed to connect is enough for a cursor.
    pg = psycopg.pq.PGconn.connect(b"host=/nonexistent-trellis-test dbname=x")
    cursor = psycopg.Cursor(psycopg.Connection(pg))
    cursor.close()
    try:
        try:
            cursor.fetchone()
        except psycopg.Error as driver:
            raise store_error_from_driver(
                driver, driver=psycopg, store="trace", operation="get"
            ) from driver
    except StoreDriverError as wrapped:
        exc = wrapped
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert "Traceback (most recent call last)" in out
    assert "the cursor is closed" in out  # on the printed raise line only
    assert f"InterfaceError: {WITHHELD_MESSAGE}" in out


def _grouped_crash(message: str) -> BaseException:
    """A group holding a ``StoreDriverError`` over an ``OSError(message)``."""

    def _raise() -> NoReturn:
        raise OSError(message)

    return _grouped_crash_over(_raise)


def _grouped_crash_over(raise_driver_text: Any) -> BaseException:
    """A group holding a ``StoreDriverError`` over *raise_driver_text*."""
    try:
        try:
            raise_driver_text()
        except Exception as driver:
            raise _driver_error(driver) from driver
    except StoreDriverError as wrapped:
        try:
            msg = "tg"
            raise ExceptionGroup(msg, [wrapped, KeyError("k")])  # noqa: TRY301
        except ExceptionGroup as group:
            return group
    msg = "unreachable"
    raise AssertionError(msg)


@pytest.mark.parametrize(
    "message",
    [
        pytest.param(f"connection to {_DSN} failed", id="single-line"),
        pytest.param(
            f"connection failed: {_DSN}\n\tIs the server running?", id="multi-line"
        ),
    ],
)
def test_the_guard_reads_through_an_exception_group_prefix(
    monkeypatch: pytest.MonkeyPatch, message: str
) -> None:
    """A group member prints each line of its message behind ``    | ``."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)
    out = str(
        withhold_store_driver_text(
            None, "error", {"exc_info": _grouped_crash(message)}
        )["exception"]
    )
    assert GUARD_FIRED_MARKER in out
    assert _PASSWORD not in out


def test_a_fixed_message_on_a_grouped_raise_line_does_not_fire_the_guard() -> None:
    """A group member's frame lines print behind ``    | `` too."""
    out = str(
        withhold_store_driver_text(
            None, "error", {"exc_info": _grouped_crash_over(_raise_a_fixed_message)}
        )["exception"]
    )
    assert GUARD_FIRED_MARKER not in out
    assert '|     raise ConnectionError("the connection is closed")' in out


def test_a_grouped_multi_line_message_is_withheld_without_the_guard() -> None:
    out = str(
        withhold_store_driver_text(
            None,
            "error",
            {"exc_info": _grouped_crash(f"connection failed: {_DSN}\n\tmore")},
        )["exception"]
    )
    assert _PASSWORD not in out
    assert GUARD_FIRED_MARKER not in out
    assert f"OSError: {WITHHELD_MESSAGE}" in out


# ---------------------------------------------------------------------------
# The crash hooks
# ---------------------------------------------------------------------------


@pytest.fixture
def _restore_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever a test installs, the process gets its own hooks back."""
    monkeypatch.setattr(sys, "excepthook", sys.__excepthook__)
    monkeypatch.setattr(threading, "excepthook", threading.__excepthook__)
    monkeypatch.setattr(sys, "unraisablehook", sys.__unraisablehook__)
    # Start with no withholding filter on the asyncio logger: any in-process
    # CLI invocation earlier in the worker installs one and leaves it, which
    # made the ``installed=False`` case order-dependent. Teardown puts the
    # original list back.
    asyncio_logger = logging.getLogger("asyncio")
    monkeypatch.setattr(
        asyncio_logger,
        "filters",
        [f for f in asyncio_logger.filters if not isinstance(f, StoreDriverTextFilter)],
    )


def _is_withholding(hook: object) -> bool:
    return bool(getattr(hook, trellis_logging_mod._CRASH_HOOK_MARK, False))


def _asyncio_filtered() -> bool:
    return any(
        isinstance(f, StoreDriverTextFilter)
        for f in logging.getLogger("asyncio").filters
    )


def _assert_all_installed() -> None:
    """Every hook and the asyncio filter an owned-loop entry point installs."""
    assert _is_withholding(sys.excepthook)
    assert _is_withholding(threading.excepthook)
    assert _is_withholding(sys.unraisablehook)
    assert _asyncio_filtered()


def _assert_hook_withholds(capsys: pytest.CaptureFixture[str]) -> None:
    exc = _crash_over(_raise_connection_error)
    sys.excepthook(type(exc), exc, exc.__traceback__)
    err = capsys.readouterr().err
    _assert_withheld(err)
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err
    assert err.startswith("Traceback (most recent call last)")


@pytest.mark.usefixtures("_restore_hooks")
def test_the_mcp_entry_installs_the_hook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trellis.mcp import server

    def _stop() -> NoReturn:
        raise _Stop

    # The first call after the hooks; the server never starts.
    monkeypatch.setattr(server, "configure_stderr_logging", _stop)
    with pytest.raises(_Stop):
        server.main()
    _assert_hook_withholds(capsys)


@pytest.mark.usefixtures("_restore_hooks")
def test_the_api_console_entry_installs_the_hook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import trellis_api.app as api_app

    def _stop(*_args: object, **_kwargs: object) -> NoReturn:
        raise _Stop

    monkeypatch.setattr(api_app, "main", _stop)
    with pytest.raises(_Stop):
        api_app.console_main()
    _assert_hook_withholds(capsys)


@pytest.mark.usefixtures("_restore_hooks")
def test_the_session_capture_entry_installs_the_hook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trellis_workers.session_capture import __main__ as capture_main

    def _stop(_argv: list[str]) -> NoReturn:
        raise _Stop

    # The sweep is the first call after the hooks; it never runs.
    monkeypatch.setattr(capture_main, "_sweep_main", _stop)
    with pytest.raises(_Stop):
        capture_main.main([])
    _assert_hook_withholds(capsys)
    _assert_all_installed()


_EVAL_STAGES = [
    ("eval-judge", "eval_main"),
    ("eval-embeddings", "eval_embeddings_main"),
    ("eval-tags", "eval_tags_main"),
    ("eval-extraction", "eval_extraction_main"),
    ("eval-reconcile", "eval_reconcile_main"),
    ("eval-pack-judge", "eval_pack_judge_main"),
    ("eval-precedent", "eval_precedent_main"),
]


@pytest.mark.usefixtures("_restore_hooks")
@pytest.mark.parametrize(("stage", "attribute"), _EVAL_STAGES)
def test_each_eval_stage_runs_with_the_hooks_installed(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stage: str,
    attribute: str,
) -> None:
    """The eval-stage dispatch, with ``_sweep_main`` left in place (#1398).

    Each stage is replaced by one that records which hooks are installed
    when it starts and then stops, so no stage runs its real work; the sweep
    is not patched, and it would fail the test by running.
    """
    from trellis_workers.session_capture import __main__ as capture_main

    seen: list[bool] = []

    def _stage(argv: list[str]) -> NoReturn:
        assert argv == ["--flag"]
        _assert_all_installed()
        seen.append(True)
        raise _Stop

    def _no_sweep(_argv: list[str]) -> NoReturn:
        msg = f"{stage} fell through to the sweep"
        raise AssertionError(msg)

    monkeypatch.setattr(capture_main, attribute, _stage)
    monkeypatch.setattr(capture_main, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(capture_main, "_sweep_main", _no_sweep)
    with pytest.raises(_Stop):
        capture_main.main([stage, "--flag"])
    assert seen == [True]
    _assert_hook_withholds(capsys)


@pytest.mark.usefixtures("_restore_hooks")
def test_an_ordinary_crash_goes_to_the_previous_hook_unchanged(
    capsys: pytest.CaptureFixture[str],
) -> None:
    seen: list[tuple[type[BaseException], BaseException, TracebackType | None]] = []

    def _previous(
        exc_type: type[BaseException],
        exc: BaseException,
        tb: TracebackType | None,
    ) -> None:
        seen.append((exc_type, exc, tb))

    sys.excepthook = _previous
    install_crash_withholding()
    try:
        raise RuntimeError(_ORDINARY)  # noqa: TRY301
    except RuntimeError as exc:
        args = (type(exc), exc, exc.__traceback__)
    sys.excepthook(*args)
    assert seen == [args]
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("_restore_hooks")
def test_install_is_idempotent() -> None:
    install_crash_withholding()
    install_asyncio_withholding()
    hooks = (sys.excepthook, threading.excepthook, sys.unraisablehook)
    filters = list(logging.getLogger("asyncio").filters)
    install_crash_withholding()
    install_asyncio_withholding()
    assert (sys.excepthook, threading.excepthook, sys.unraisablehook) == hooks
    assert logging.getLogger("asyncio").filters == filters


@pytest.mark.usefixtures("_restore_hooks")
def test_a_thread_crash_below_one_is_withheld(
    capsys: pytest.CaptureFixture[str],
) -> None:
    install_crash_withholding()

    def _crash() -> NoReturn:
        raise _crash_over(_raise_connection_error)

    thread = threading.Thread(target=_crash, name="crash-worker")
    thread.start()
    thread.join()
    err = capsys.readouterr().err
    assert err.startswith("Exception in thread crash-worker:\nTraceback")
    _assert_withheld(err)


#: What a broken rendering raises in the fail-closed tests: ``ValueError``
#: and a class that is not one, so a fallback that names exception types
#: instead of wrapping the write whole is caught.
@pytest.fixture(params=[ValueError, RuntimeError], ids=["ValueError", "RuntimeError"])
def render_failure(request: pytest.FixtureRequest) -> type[Exception]:
    return request.param  # type: ignore[no-any-return]


@pytest.mark.usefixtures("_restore_hooks")
def test_a_hook_whose_rendering_fails_prints_no_text(
    render_failure: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    install_crash_withholding()

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    exc = _crash_over(_raise_connection_error)
    sys.excepthook(type(exc), exc, exc.__traceback__)
    err = capsys.readouterr().err
    assert err == "RuntimeError: <traceback withheld: rendering failed>\n"


# ---------------------------------------------------------------------------
# python -m trellis_cli.extract_refresh
# ---------------------------------------------------------------------------


@pytest.mark.usefixtures("_restore_hooks")
def test_extract_refresh_main_configures_logging_before_running(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis_cli import extract_refresh

    calls: list[str] = []
    monkeypatch.setattr(
        extract_refresh, "configure_stderr_logging", lambda: calls.append("logging")
    )
    monkeypatch.setattr(extract_refresh, "extract_app", lambda: calls.append("app"))
    extract_refresh._main()
    assert calls == ["logging", "app"]


@pytest.mark.usefixtures("_restore_hooks")
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_the_module_entry_runs_main(monkeypatch: pytest.MonkeyPatch) -> None:
    """``__main__`` goes through ``_main``: logging is configured, no store needed."""
    calls: list[str] = []
    # The re-executed module imports this name afresh from trellis.logging.
    monkeypatch.setattr(
        trellis_logging_mod, "configure_stderr_logging", lambda: calls.append("logging")
    )
    monkeypatch.setattr(sys, "argv", ["extract_refresh", "--help"])
    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("trellis_cli.extract_refresh", run_name="__main__")
    assert exit_info.value.code == 0
    assert calls == ["logging"]


@pytest.mark.usefixtures("_restore_hooks")
def test_extract_refresh_main_withholds_its_own_crash(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``extract_app`` is the root group here, so no ``_BoundaryGroup`` runs."""
    from trellis_cli import extract_refresh

    def _crash() -> NoReturn:
        raise _crash_over(_raise_connection_error)

    monkeypatch.setattr(extract_refresh, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(extract_refresh, "extract_app", _crash)
    with pytest.raises(SystemExit) as exit_info:
        extract_refresh._main()
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    _assert_withheld(err)
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err
    # Threads get the hook too.
    _assert_hook_withholds(capsys)


@pytest.mark.usefixtures("_restore_hooks")
def test_extract_refresh_main_leaves_an_ordinary_crash_to_typer(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from trellis_cli import extract_refresh

    def _crash() -> NoReturn:
        raise RuntimeError(_ORDINARY)

    monkeypatch.setattr(extract_refresh, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(extract_refresh, "extract_app", _crash)
    with pytest.raises(RuntimeError, match=_ORDINARY):
        extract_refresh._main()
    assert capsys.readouterr().err == ""


@pytest.mark.usefixtures("_restore_hooks")
def test_extract_refresh_main_keeps_a_deliberate_exit_code(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A ``typer.Exit(4)`` inside an ``except StoreDriverError`` stays exit 4 (#1398).

    Click turns it into ``SystemExit(4)`` whose context chain holds the
    driver error, so catching ``BaseException`` in ``_main`` would print it
    as a withheld crash and exit ``1``.
    """
    import typer

    from trellis_cli import extract_refresh

    one_command = typer.Typer()

    @one_command.command()
    def refresh() -> None:
        try:
            raise _crash_over(_raise_connection_error)
        except RuntimeError:
            raise typer.Exit(code=4)  # noqa: B904 - the context is the point

    monkeypatch.setattr(extract_refresh, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(extract_refresh, "extract_app", one_command)
    monkeypatch.setattr(sys, "argv", ["extract_refresh"])
    with pytest.raises(SystemExit) as exit_info:
        extract_refresh._main()
    assert exit_info.value.code == 4
    err = capsys.readouterr().err
    assert err == ""


@pytest.mark.usefixtures("_restore_hooks")
def test_extract_refresh_main_writes_the_marker_when_rendering_fails(
    render_failure: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The withheld write is wrapped whole: a raise in it exits 1 with no text."""
    from trellis_cli import extract_refresh

    def _crash() -> NoReturn:
        raise _crash_over(_raise_connection_error)

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(extract_refresh, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(extract_refresh, "extract_app", _crash)
    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    with pytest.raises(SystemExit) as exit_info:
        extract_refresh._main()
    assert exit_info.value.code == 1
    err = capsys.readouterr().err
    assert err == "RuntimeError: <traceback withheld: rendering failed>\n"


# ---------------------------------------------------------------------------
# #1398: the guard skips only frame lines that print
# ---------------------------------------------------------------------------


def _raise_a_fixed_multi_line_message() -> NoReturn:
    # The literal sits on the statement's second line. Python 3.13 prints it
    # as frame source; 3.11 and 3.12 print only the first line.
    raise ConnectionError(  # noqa: TRY003
        "the connection is closed",  # noqa: EM101
    )


def test_a_fixed_message_inside_a_multi_line_raise_does_not_fire_the_guard() -> None:
    exc = _crash_over(_raise_a_fixed_multi_line_message)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in out
    printed_as_source = '"the connection is closed",' in out
    assert printed_as_source is (sys.version_info >= (3, 13))


def test_the_frame_lines_are_the_lines_each_frame_prints() -> None:
    """Exactly the source lines ``format_exception`` prints, on every version."""
    exc = _crash_over(_raise_a_fixed_multi_line_message)
    driver = exc.__cause__.__cause__  # type: ignore[union-attr]
    te = traceback.TracebackException.from_exception(driver)
    lines = trellis_logging_mod._frame_source_lines(te)
    assert "raise ConnectionError(  # noqa: TRY003" in lines
    assert ('"the connection is closed",  # noqa: EM101' in lines) is (
        sys.version_info >= (3, 13)
    )
    printed = {
        trellis_logging_mod._guard_line(raw)
        for chunk in te.stack.format()
        for raw in chunk.splitlines()[1:]
    }
    assert lines <= printed
    assert not any(line.startswith("File ") for line in lines)


def _raise_through_a_call_that_prints_carets() -> None:
    # Assigned, so the call is not the whole line and 3.11+ marks it with carets.
    result_of_the_call = _raise_a_fixed_multi_line_message()
    del result_of_the_call


def test_a_caret_line_is_not_a_frame_line() -> None:
    """Carets mark a span; they are not source, so they exempt nothing (#1408)."""
    exc = _crash_over(_raise_through_a_call_that_prints_carets)
    driver = exc.__cause__.__cause__  # type: ignore[union-attr]
    te = traceback.TracebackException.from_exception(driver)
    printed = [
        trellis_logging_mod._guard_line(raw)
        for chunk in te.stack.format()
        for raw in chunk.splitlines()[1:]
    ]
    carets = {line for line in printed if line and set(line) <= {"^", "~"}}
    assert carets, printed  # the case is real: a caret line prints
    lines = trellis_logging_mod._frame_source_lines(te)
    assert "result_of_the_call = _raise_a_fixed_multi_line_message()" in lines
    assert not lines & carets


class _ElidingStack(traceback.StackSummary):
    """Prints every frame as 3.13 prints a long statement, middle elided."""

    def format_frame_summary(self, *_args: object, **_kwargs: object) -> str:
        return '  File "x.py", line 1, in f\n    call(\n    ...<3 lines>...\n    )\n'


def test_the_elision_marker_is_not_a_frame_line() -> None:
    """``...<N lines>...`` replaces source; it is not source itself (#1408).

    Built by hand so it holds on 3.11 and 3.12, which never print the marker.
    """
    exc = _crash_over(_raise_a_fixed_multi_line_message)
    driver = exc.__cause__.__cause__  # type: ignore[union-attr]
    te = traceback.TracebackException.from_exception(driver)
    te.stack = _ElidingStack(te.stack)
    assert trellis_logging_mod._frame_source_lines(te) == {"call(", ")"}


def _fail_with_a_message_like_a_middle_argument(*_args: object) -> NoReturn:
    raise ConnectionError("x\nthird_middle_arg_x,")  # noqa: EM101, TRY003


def _raise_from_a_long_call() -> NoReturn:
    first = second = third_middle_arg_x = fourth = fifth = 1
    _fail_with_a_message_like_a_middle_argument(
        first,
        second,
        third_middle_arg_x,
        fourth,
        fifth,
    )


@pytest.mark.skipif(
    sys.version_info < (3, 13), reason="3.13 elides a long statement's middle"
)
def test_an_elided_middle_line_does_not_count_as_printed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A line 3.13 elides as ``...<N lines>...`` never prints, so skips nothing."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", _withhold_nothing)
    exc = _crash_over(_raise_from_a_long_call)
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert out == f"RuntimeError: {WITHHELD_MESSAGE}\n{GUARD_FIRED_MARKER}"


# ---------------------------------------------------------------------------
# #1398: constant lines are skipped by exact equality only
# ---------------------------------------------------------------------------

# Literals, not the module's constant, so removing an entry there fails here.
_CONSTANT_LINES = [
    "The above exception was the direct cause of the following exception:",
    "During handling of the above exception, another exception occurred:",
    "Traceback (most recent call last):",
    "Is the server running on that host and accepting TCP/IP connections?",
]


@pytest.mark.parametrize("constant", _CONSTANT_LINES)
def test_an_allowlisted_constant_line_does_not_fire_the_guard(constant: str) -> None:
    withheld = [ConnectionError(f"{constant}\nshort")]
    rendering = f"Traceback (most recent call last):\n  {constant}\nX: y"
    assert not trellis_logging_mod._survives_rendering(rendering, withheld, set())


@pytest.mark.parametrize("constant", _CONSTANT_LINES)
@pytest.mark.parametrize(
    "line",
    [
        pytest.param("{c} (db-a.invalid:5432)", id="host-after"),
        pytest.param('server "db-a.invalid", port 5432: {c}', id="host-before"),
    ],
)
def test_a_line_that_embeds_a_host_beside_a_constant_still_fires(
    constant: str, line: str
) -> None:
    """Equality, not a substring or prefix test: the near miss is searched."""
    withheld = [ConnectionError(constant)]
    rendering = "Traceback (most recent call last):\n" + line.format(c=constant)
    assert trellis_logging_mod._survives_rendering(rendering, withheld, set())


def _libpq_refusal(host: str) -> str:
    # The shape libpq prints for a refused TCP connection; invented hosts.
    return (
        f'connection to server at "{host}" (192.0.2.7), port 5432 failed: '
        "Connection refused\n"
        "\tIs the server running on that host and accepting TCP/IP connections?"
    )


def test_a_libpq_hint_printed_by_an_unwrapped_error_does_not_fire_the_guard() -> None:
    """The withheld error and a later, unwrapped one share libpq's hint line.

    The later error is above the ``StoreDriverError``, so its message prints;
    before #1398 its hint line matched the withheld text and the whole
    traceback was replaced by the guard's marker.
    """
    try:
        try:
            raise ConnectionError(_libpq_refusal("db-a.invalid"))  # noqa: TRY301
        except ConnectionError as driver:
            raise _driver_error(driver) from driver
    except StoreDriverError as wrapped:
        try:
            raise ConnectionError(_libpq_refusal("db-b.invalid")) from wrapped  # noqa: TRY301
        except ConnectionError as fallback:
            exc = fallback
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert 'connection to server at "db-a.invalid"' not in out
    assert 'connection to server at "db-b.invalid"' in out
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in out


# ---------------------------------------------------------------------------
# #1398: the closed-cursor path with no driver installed
# ---------------------------------------------------------------------------


def _fake_driver() -> types.ModuleType:
    """A DB-API-shaped module, in place of psycopg, for the closed-cursor path."""
    driver = types.ModuleType("fake_dbapi_driver")

    class Error(Exception):
        pass

    class InterfaceError(Error):
        pass

    driver.Error = Error  # type: ignore[attr-defined]
    driver.InterfaceError = InterfaceError  # type: ignore[attr-defined]
    return driver


def test_a_closed_cursor_keeps_its_frames_without_a_driver_installed() -> None:
    """The driver-free twin of ``test_a_closed_psycopg_cursor_keeps_its_frames``."""
    from trellis.stores.driver_errors import driver_errors_as_store_errors

    driver = _fake_driver()

    class _ClosedCursor:
        def fetchone(self) -> NoReturn:
            # A literal on purpose, as psycopg's ``raise e.InterfaceError`` is.
            raise driver.InterfaceError("the cursor is closed")  # noqa: EM101, TRY003

    try:
        with driver_errors_as_store_errors(driver, store="trace", operation="get"):
            _ClosedCursor().fetchone()
    except StoreDriverError as wrapped:
        exc = wrapped
    out = str(withhold_store_driver_text(None, "error", {"exc_info": exc})["exception"])
    assert GUARD_FIRED_MARKER not in out
    assert "Traceback (most recent call last)" in out
    assert "the cursor is closed" in out  # on the printed raise line only
    assert f"InterfaceError: {WITHHELD_MESSAGE}" in out
    assert exc.error_class == "InterfaceError"


# ---------------------------------------------------------------------------
# #1394: unraisable exceptions, hook fallbacks and asyncio
# ---------------------------------------------------------------------------


class _DropsAChainedCrash:
    def __del__(self) -> None:
        raise _crash_over(_raise_connection_error)


@pytest.mark.usefixtures("_restore_hooks")
def test_an_unraisable_exception_below_one_is_withheld(
    capsys: pytest.CaptureFixture[str],
) -> None:
    install_crash_withholding()
    dropped = _DropsAChainedCrash()
    del dropped
    gc.collect()
    err = capsys.readouterr().err
    assert err.startswith("Exception ignored in: <function _DropsAChainedCrash.__del__")
    assert "\nTraceback (most recent call last)" in err
    _assert_withheld(err)
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err


@pytest.mark.usefixtures("_restore_hooks")
def test_an_ordinary_unraisable_exception_goes_to_the_previous_hook() -> None:
    seen: list[Any] = []
    sys.unraisablehook = seen.append
    install_crash_withholding()
    unraisable = types.SimpleNamespace(
        exc_type=RuntimeError,
        exc_value=RuntimeError(_ORDINARY),
        exc_traceback=None,
        err_msg=None,
        object=None,
    )
    sys.unraisablehook(unraisable)  # type: ignore[arg-type]
    assert seen == [unraisable]


@pytest.mark.usefixtures("_restore_hooks")
@pytest.mark.parametrize("hook", ["thread", "unraisable"])
def test_the_other_hooks_print_the_marker_when_rendering_fails(
    render_failure: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hook: str,
) -> None:
    install_crash_withholding()

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    exc = _crash_over(_raise_connection_error)
    if hook == "thread":
        args = threading.ExceptHookArgs((type(exc), exc, exc.__traceback__, None))
        threading.excepthook(args)
    else:
        sys.unraisablehook(
            types.SimpleNamespace(  # type: ignore[arg-type]
                exc_type=type(exc),
                exc_value=exc,
                exc_traceback=exc.__traceback__,
                err_msg=None,
                object=None,
            )
        )
    err = capsys.readouterr().err
    assert err == "RuntimeError: <traceback withheld: rendering failed>\n"


class _ListHandler(logging.Handler):
    """A plain stdlib handler, as a command or library might add to the root."""

    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(logging.Formatter().format(record))


@pytest.fixture
def _asyncio_logger_open(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Let an ERROR record from the ``asyncio`` logger reach its handlers.

    The handler-level asserts below read nothing if the record is dropped
    before the handler, and any test elsewhere in the worker can do that
    by raising the root level (``configure_logging`` under
    ``TRELLIS_LOG_LEVEL=CRITICAL`` did), disabling the logger or calling
    ``logging.disable``. Pinning all three here keeps these tests about
    the filter.
    """
    asyncio_logger = logging.getLogger("asyncio")
    saved_level = asyncio_logger.level
    monkeypatch.setattr(asyncio_logger, "disabled", False)
    monkeypatch.setattr(logging.root.manager, "disable", logging.NOTSET)
    asyncio_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        asyncio_logger.setLevel(saved_level)


async def _crash_in_a_task() -> NoReturn:
    raise _crash_over(_raise_connection_error)


def _drop_an_unretrieved_task() -> None:
    """Let ``Task.__del__`` report the exception, as it does in production."""

    async def _main() -> None:
        task = asyncio.get_running_loop().create_task(_crash_in_a_task())
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        del task

    asyncio.run(_main())
    gc.collect()


def _report_an_unretrieved_task() -> None:
    """Hand the loop the context ``Task.__del__`` hands it, without waiting on GC."""
    loop = asyncio.new_event_loop()
    try:
        task = loop.create_task(_crash_in_a_task())
        loop.run_until_complete(asyncio.wait([task]))
        loop.call_exception_handler(
            {
                "message": "Task exception was never retrieved",
                "exception": task.exception(),
                "future": task,
            }
        )
    finally:
        loop.close()


@pytest.mark.usefixtures("_restore_hooks", "_asyncio_logger_open")
@pytest.mark.parametrize("installed", [True, False])
@pytest.mark.parametrize(
    "leave_unretrieved",
    [_drop_an_unretrieved_task, _report_an_unretrieved_task],
    ids=["collected", "reported"],
)
def test_an_unretrieved_task_exception_is_withheld_where_the_loop_is_owned(
    *, installed: bool, leave_unretrieved: Callable[[], None]
) -> None:
    handler = _ListHandler()
    asyncio_logger = logging.getLogger("asyncio")
    asyncio_logger.addHandler(handler)
    try:
        if installed:
            install_asyncio_withholding()
        leave_unretrieved()
    finally:
        asyncio_logger.removeHandler(handler)
    out = "\n".join(handler.lines)
    assert "Task exception was never retrieved" in out
    # Without the filter the handler prints the driver text: the test bites.
    assert (_PASSWORD in out) is not installed
    if installed:
        _assert_withheld(out)


@pytest.mark.usefixtures("_restore_hooks", "_asyncio_logger_open")
def test_the_asyncio_record_survives_a_failing_filter_as_the_marker(
    render_failure: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raise inside the filter keeps the record and prints no exception text."""

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    handler = _ListHandler()
    asyncio_logger = logging.getLogger("asyncio")
    asyncio_logger.addHandler(handler)
    try:
        install_asyncio_withholding()
        _report_an_unretrieved_task()
    finally:
        asyncio_logger.removeHandler(handler)
    assert handler.lines == ["RuntimeError: <traceback withheld: rendering failed>"]


def test_the_filter_marker_names_the_logged_exception_class(
    render_failure: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    exc = _crash_over(_raise_connection_error)
    record = logging.LogRecord(
        "asyncio", logging.ERROR, __file__, 1, "boom %s", (_DSN,), None
    )
    record.exc_info = (type(exc), exc, exc.__traceback__)
    assert StoreDriverTextFilter().filter(record) is True
    out = logging.Formatter().format(record)
    assert out == f"{type(exc).__qualname__}: <traceback withheld: rendering failed>"
    assert _PASSWORD not in out
