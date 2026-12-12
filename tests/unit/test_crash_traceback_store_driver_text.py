"""Crash tracebacks and ``SyntaxError``\\ s below a ``StoreDriverError`` (#1387).

#1384 withheld a ``StoreDriverError``'s driver text in log output. This
covers what that left open, all through the same walk
(``trellis.logging._withheld_rendering``):

- the crash hooks the ``trellis-mcp`` and ``trellis-api`` entry functions
  install (``sys.excepthook`` and ``threading.excepthook``);
- a ``SyntaxError`` below a ``StoreDriverError``, whose printed text comes
  from its own fields rather than its message;
- the post-render guard, which replaces a rendering that still holds a
  withheld exception's text;
- ``python -m trellis_cli.extract_refresh`` configuring logging first.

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
