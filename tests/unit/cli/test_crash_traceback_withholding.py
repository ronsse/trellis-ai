"""A CLI crash below a ``StoreDriverError`` never prints the driver text (#1387).

Typer's pretty exceptions print every exception's message even with
``show_locals`` off, and ``Typer.__call__`` re-installs typer's excepthook on
every call, so the root group writes the withheld plain traceback itself and
exits ``1``. A crash with no ``StoreDriverError`` in it still reaches typer.

``trellis admin version`` is the crashing command: ``trellis.core.base.get_version``,
which it imports when it runs, is patched to raise.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from typing import TYPE_CHECKING, NoReturn

from typer.testing import CliRunner

import trellis.core.base as core_base
from tests.cli_output import plain
from tests.integration._live_server import repo_src_pythonpath
from trellis.errors import StoreDriverError
from trellis.logging import GUARD_FIRED_MARKER, WITHHELD_MESSAGE
from trellis_cli.main import app

if TYPE_CHECKING:
    import pytest

# Obviously fake, and joined at runtime so no scanner reads a literal.
_PASSWORD = "SECRET" + "PW"
_DSN = "postgresql://u:" + _PASSWORD + "@h/db"
_ORDINARY = "ordinary crash text 7c2e"

runner = CliRunner()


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
    WITH_DRIVER = sys.argv.pop() == "driver"

    def crash():
        if not WITH_DRIVER:
            raise RuntimeError("ordinary crash text 7c2e")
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
