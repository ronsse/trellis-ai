"""A CLI crash below a ``StoreDriverError`` never prints the driver text (#1387).

Typer's pretty exceptions print every exception's message even with
``show_locals`` off, and ``Typer.__call__`` re-installs typer's excepthook on
every call, so the root group writes the withheld plain traceback itself and
exits ``1``. A crash with no ``StoreDriverError`` in it still reaches typer.

#1394: the group also installs the thread, unraisable and ``sys.excepthook``
hooks and the asyncio filter, so a ``BaseExceptionGroup`` the group does not
catch, a crash in a thread, an unraisable exception and an unretrieved task
exception print withheld. #1398: a raise while writing the withheld
traceback writes a fixed marker and still exits ``1``.

``trellis admin version`` is the crashing command: ``trellis.core.base.get_version``,
which it imports when it runs, is patched to raise.
"""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import textwrap
import threading
from typing import NoReturn

import pytest
from typer.testing import CliRunner

import trellis.core.base as core_base
import trellis.logging as trellis_logging_mod
from tests.cli_output import plain
from tests.integration._live_server import repo_src_pythonpath
from trellis.errors import StoreDriverError
from trellis.logging import GUARD_FIRED_MARKER, WITHHELD_MESSAGE
from trellis_cli.main import app

# Obviously fake, and joined at runtime so no scanner reads a literal.
_PASSWORD = "SECRET" + "PW"
_DSN = "postgresql://u:" + _PASSWORD + "@h/db"
_ORDINARY = "ordinary crash text 7c2e"

runner = CliRunner()


@pytest.fixture(autouse=True)
def _restore_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each invoke installs the crash hooks; the process gets its own back."""
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "unraisablehook", sys.unraisablehook)
    asyncio_logger = logging.getLogger("asyncio")
    monkeypatch.setattr(asyncio_logger, "filters", list(asyncio_logger.filters))


def _raise_chained_from_driver_error() -> NoReturn:
    """An untyped crash whose cause is a ``StoreDriverError`` over driver text."""
    try:
        try:
            text = f"connection to {_DSN} failed"
            raise ConnectionError(text)  # noqa: TRY301
        except ConnectionError as driver:
            msg = "document store get failed (ConnectionError)"
            raise StoreDriverError(
                msg,
                store="document",
                error_class="ConnectionError",
                retryable=True,
            ) from driver
    except StoreDriverError as wrapped:
        msg = "version lookup gave up"
        raise RuntimeError(msg) from wrapped


def _raise_ordinary() -> NoReturn:
    raise RuntimeError(_ORDINARY)


def test_a_crash_below_a_store_driver_error_withholds_through_cli_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(core_base, "get_version", _raise_chained_from_driver_error)
    result = runner.invoke(app, ["admin", "version"])
    out = plain(result.output)
    assert _PASSWORD not in out
    assert result.exit_code == 1
    # The withheld traceback was written, not swallowed: frames, class
    # names and the placeholder where the driver's message was.
    assert "Traceback (most recent call last)" in out
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in out
    assert "RuntimeError: version lookup gave up" in out
    assert GUARD_FIRED_MARKER not in out


def test_a_crash_without_one_still_propagates_to_typer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No ``StoreDriverError``: the exception leaves the group as it did."""
    monkeypatch.setattr(core_base, "get_version", _raise_ordinary)
    result = runner.invoke(app, ["admin", "version"])
    assert result.exit_code == 1
    assert isinstance(result.exception, RuntimeError)
    assert str(result.exception) == _ORDINARY
    assert "Traceback" not in result.output
    assert WITHHELD_MESSAGE not in result.output


def test_typer_exit_with_a_store_driver_error_context_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``raise typer.Exit`` inside an ``except StoreDriverError`` is not a crash."""
    import typer

    def _exit_inside_handler() -> NoReturn:
        try:
            _raise_chained_from_driver_error()
        except RuntimeError:
            raise typer.Exit(code=7)  # noqa: B904

    monkeypatch.setattr(core_base, "get_version", _exit_inside_handler)
    result = runner.invoke(app, ["admin", "version"])
    assert result.exit_code == 7
    assert "Traceback" not in result.output


def test_a_click_usage_error_with_a_store_driver_error_context_is_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A ``BadParameter`` raised while handling one keeps click's usage error."""
    import typer

    def _bad_parameter_inside_handler() -> NoReturn:
        try:
            _raise_chained_from_driver_error()
        except RuntimeError:
            msg = "bad value 3f1a"
            # Implicit context, so the printed chain holds the driver error.
            raise typer.BadParameter(msg)  # noqa: B904

    monkeypatch.setattr(core_base, "get_version", _bad_parameter_inside_handler)
    result = runner.invoke(app, ["admin", "version"])
    out = plain(result.output)
    assert result.exit_code == 2
    assert "Invalid value: bad value 3f1a" in out
    assert "Traceback" not in out
    assert WITHHELD_MESSAGE not in out


_ENTRY = textwrap.dedent(
    """
    import sys

    import trellis.core.base as core_base
    from trellis.errors import StoreDriverError
    from trellis_cli.main import app

    DSN = "postgresql://u:" + "SECRET" + "PW" + "@h/db"
    MODE = sys.argv.pop()

    def chained():
        try:
            try:
                text = f"connection to {DSN} failed"
                raise ConnectionError(text)
            except ConnectionError as driver:
                raise StoreDriverError(
                    "document store get failed (ConnectionError)",
                    store="document",
                    error_class="ConnectionError",
                    retryable=True,
                ) from driver
        except StoreDriverError as wrapped:
            raise RuntimeError("version lookup gave up") from wrapped

    def crash():
        if MODE == "ordinary":
            raise RuntimeError("ordinary crash text 7c2e")
        if MODE == "group":
            try:
                chained()
            except RuntimeError as exc:
                raise BaseExceptionGroup("interrupted", [KeyboardInterrupt(), exc])
        if MODE == "interrupt":
            raise KeyboardInterrupt
        if MODE == "asyncio":
            import asyncio
            import gc
            import logging

            # A root handler, as a command or library may add one.
            logging.basicConfig()

            async def main():
                task = asyncio.get_running_loop().create_task(_async_crash())
                await asyncio.sleep(0)
                await asyncio.sleep(0)
                del task

            async def _async_crash():
                chained()

            asyncio.run(main())
            gc.collect()
            return "0.0.0"
        chained()

    core_base.get_version = crash
    sys.argv = ["trellis", "admin", "version"]
    # What the ``trellis`` console script runs.
    sys.exit(app())
    """
)


def _run_entry(mode: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": repo_src_pythonpath()}
    for name in ("TYPER_STANDARD_TRACEBACK", "_TYPER_STANDARD_TRACEBACK"):
        env.pop(name, None)
    return subprocess.run(  # noqa: S603
        [sys.executable, "-c", _ENTRY, mode],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )


def test_the_console_entry_withholds_the_driver_text() -> None:
    done = _run_entry("driver")
    err = plain(done.stderr)
    assert done.returncode == 1, err
    assert _PASSWORD not in err
    assert _PASSWORD not in plain(done.stdout)
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err


def test_the_console_entry_still_uses_typer_for_an_ordinary_crash() -> None:
    """Without a ``StoreDriverError`` typer's own rendering prints, message and all."""
    done = _run_entry("ordinary")
    # FORCE_COLOR=1 reaches the child and colours typer's panel.
    err = plain(done.stderr)
    assert done.returncode == 1, err
    assert _ORDINARY in err
    assert WITHHELD_MESSAGE not in err
    # Typer's rich rendering, not the plain one this fix writes.
    assert "Traceback (most recent call last)" in err
    assert "╭" in err


#: What a broken rendering raises in the fail-closed tests: ``ValueError``
#: and a class that is not one, so a fallback that names exception types
#: instead of wrapping the write whole is caught.
@pytest.fixture(params=[ValueError, RuntimeError], ids=["ValueError", "RuntimeError"])
def render_failure(request: pytest.FixtureRequest) -> type[Exception]:
    return request.param  # type: ignore[no-any-return]


def test_a_failing_withheld_write_prints_the_marker_and_exits_1(
    render_failure: type[Exception],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The group's write is wrapped whole, as the hooks' are (#1398)."""

    def _broken(_exc: BaseException) -> NoReturn:
        msg = "walk failed"
        raise render_failure(msg)

    monkeypatch.setattr(core_base, "get_version", _raise_chained_from_driver_error)
    monkeypatch.setattr(trellis_logging_mod, "_withheld_rendering", _broken)
    result = runner.invoke(app, ["admin", "version"])
    assert result.exit_code == 1
    assert plain(result.output) == (
        "RuntimeError: <traceback withheld: rendering failed>\n"
    )


def _raise_group_over_driver_error() -> NoReturn:
    try:
        _raise_chained_from_driver_error()
    except RuntimeError as crash:
        msg = "command interrupted"
        raise BaseExceptionGroup(msg, [KeyboardInterrupt(), crash]) from None


def test_a_base_exception_group_reaches_the_withholding_hook(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Not an ``Exception``: the group lets it pass, and the hook prints it (#1394).

    ``CliRunner`` re-raises a ``BaseException`` it does not handle, so the
    test hands it to ``sys.excepthook`` as the interpreter would.
    """
    monkeypatch.setattr(core_base, "get_version", _raise_group_over_driver_error)
    with pytest.raises(BaseExceptionGroup) as raised:
        runner.invoke(app, ["admin", "version"])
    exc = raised.value
    sys.excepthook(type(exc), exc, exc.__traceback__)
    err = plain(capsys.readouterr().err)
    assert _PASSWORD not in err
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err
    assert "BaseExceptionGroup: command interrupted" in err
    assert GUARD_FIRED_MARKER not in err


def test_a_keyboard_interrupt_below_one_keeps_its_exit_code(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Click's exit ``130``, as before; no traceback is printed."""

    def _interrupt() -> NoReturn:
        try:
            _raise_chained_from_driver_error()
        except RuntimeError as crash:
            raise KeyboardInterrupt from crash

    monkeypatch.setattr(core_base, "get_version", _interrupt)
    result = runner.invoke(app, ["admin", "version"])
    out = plain(result.output)
    assert result.exit_code == 130
    assert "Traceback" not in out
    assert _PASSWORD not in out


def test_a_thread_crash_in_a_command_is_withheld(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The group installs ``threading.excepthook`` too (#1394)."""

    def _crash_in_a_thread() -> str:
        thread = threading.Thread(
            target=_raise_chained_from_driver_error, name="cli-worker"
        )
        thread.start()
        thread.join()
        return "0.0.0"

    monkeypatch.setattr(core_base, "get_version", _crash_in_a_thread)
    result = runner.invoke(app, ["admin", "version"])
    assert result.exit_code == 0
    # The hook writes to ``sys.stderr``, which ``CliRunner`` captures.
    err = plain(result.output + capsys.readouterr().err)
    assert "Exception in thread cli-worker:\nTraceback" in err
    assert _PASSWORD not in err
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err


class _DropsAChainedCrash:
    def __del__(self) -> None:
        _raise_chained_from_driver_error()


def test_an_unraisable_exception_in_a_command_is_withheld(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """And ``sys.unraisablehook`` (#1394)."""

    def _drop_one() -> str:
        dropped = _DropsAChainedCrash()
        del dropped
        return "0.0.0"

    monkeypatch.setattr(core_base, "get_version", _drop_one)
    result = runner.invoke(app, ["admin", "version"])
    assert result.exit_code == 0
    err = plain(result.output + capsys.readouterr().err)
    assert "Exception ignored in: <function _DropsAChainedCrash.__del__" in err
    assert _PASSWORD not in err
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err


def test_a_base_exception_group_at_the_console_entry_is_withheld() -> None:
    """Printed by the interpreter through the hook the group installed (#1394)."""
    done = _run_entry("group")
    err = plain(done.stderr)
    assert done.returncode == 1, err
    assert _PASSWORD not in err
    assert _PASSWORD not in plain(done.stdout)
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err
    assert "BaseExceptionGroup: interrupted" in err


def test_a_keyboard_interrupt_at_the_console_entry_keeps_its_exit_code() -> None:
    """Click's exit ``130``, unchanged by the hooks."""
    done = _run_entry("interrupt")
    err = plain(done.stderr)
    assert done.returncode == 130, err
    assert "Traceback" not in err


def test_an_unretrieved_task_exception_in_a_command_is_withheld() -> None:
    """The CLI's commands own their loops, so asyncio's logger is filtered (#1394)."""
    done = _run_entry("asyncio")
    err = plain(done.stderr)
    assert done.returncode == 0, err
    assert "Task exception was never retrieved" in err
    assert _PASSWORD not in err
    assert f"ConnectionError: {WITHHELD_MESSAGE}" in err
