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

The CLI's crash path is in ``tests/unit/cli/test_crash_traceback_withholding.py``.
"""

from __future__ import annotations

import logging
import runpy
import sys
import threading
import traceback
from typing import TYPE_CHECKING, Any, NoReturn

import pytest

import trellis.logging as trellis_logging_mod
from trellis.errors import StoreDriverError
from trellis.logging import (
    GUARD_FIRED_MARKER,
    GUARD_MIN_CHARS,
    WITHHELD_MESSAGE,
    StoreDriverTextFilter,
    install_crash_withholding,
    withhold_store_driver_text,
    write_withheld_crash,
)

if TYPE_CHECKING:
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
    hook, thread_hook = sys.excepthook, threading.excepthook
    install_crash_withholding()
    assert sys.excepthook is hook
    assert threading.excepthook is thread_hook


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


@pytest.mark.usefixtures("_restore_hooks")
def test_a_hook_whose_rendering_fails_prints_no_text(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    install_crash_withholding()

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise ValueError(msg)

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
