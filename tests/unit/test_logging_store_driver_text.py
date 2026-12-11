"""A logged ``StoreDriverError`` never prints the driver text it dropped (#1384).

A ``StoreDriverError`` keeps a type-only message and chains the driver's own
exception, whose text can carry a connection string, as ``__cause__``. A log
call with ``exc_info`` renders that whole chain, so every configured structlog
chain runs :func:`trellis.logging.withhold_store_driver_text` before its
exception renderer.

The log is read as a deployment renders it, through the real configured
chains: ``configure_stderr_logging`` (CLI, MCP server, session capture) and
the API's ``configure_logging`` in JSON and console form, plus the API's
stdlib bridge. ``structlog.testing.capture_logs`` alone cannot see a leak: it
replaces the processors, so nothing renders the traceback.
"""

from __future__ import annotations

import copy
import json
import logging
import traceback
import types
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import MagicMock

import pytest
import structlog

from tests.structlog_isolation import reset_structlog_global_state
from trellis.errors import StoreDriverError
from trellis.logging import (
    WITHHELD_MESSAGE,
    configure_stderr_logging,
    withhold_store_driver_text,
)
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.mutate.executor import MutationExecutor
from trellis.retrieve.pack_builder import PackBuilder
from trellis.retrieve.strategies import SearchStrategy
from trellis.schemas.pack import PackItem
from trellis.stores.driver_errors import store_error_from_driver
from trellis_api.logging import _UVICORN_LOGGERS, configure_logging

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# An obviously fake DSN; the .invalid TLD (RFC 2606) cannot resolve. The
# password is joined at runtime so no secret scanner reads it as a literal.
_PASSWORD = "-".join(("FAKE", "PASSWORD", "7d1e"))  # noqa: FLY002
_HOST = "fake-db-host-3b9.invalid"
_DSN = "postgresql://" + "fakeuser:" + _PASSWORD + "@" + _HOST + ":5432/fakedb"

#: A second secret-looking text, carried by an exception two levels below the
#: ``StoreDriverError`` so stripping only the first level is caught.
_POOL_TEXT = "pool to " + _HOST + " exhausted, password " + _PASSWORD + "-2"

_WRAPPER_MESSAGE = "handler gave up on the write"
_ORDINARY_MESSAGE = "ordinary failure text 51c0"

#: A stand-in DB-API module, so the error is built by the real helper.
_fakepg = types.ModuleType("fakepg")


class OperationalError(Exception):
    """A driver's connection error, whose text quotes the DSN."""


class PoolError(Exception):
    """A driver's pool error, raised while handling another."""


for _cls in (OperationalError, PoolError):
    _cls.__module__ = "fakepg"
_fakepg.OperationalError = OperationalError  # type: ignore[attr-defined]
_fakepg.ProgrammingError = type("ProgrammingError", (Exception,), {})  # type: ignore[attr-defined]


def _driver_error_with_context() -> OperationalError:
    """A driver error carrying the DSN, with a pool error as its context."""
    try:
        raise PoolError(_POOL_TEXT)  # noqa: TRY301
    except PoolError:
        try:
            msg = f"connection to {_DSN} failed: server closed the connection"
            raise OperationalError(msg)  # noqa: TRY301
        except OperationalError as exc:
            return exc


def _raise_store_driver_error() -> NoReturn:
    """Raise a ``StoreDriverError`` from the driver error, as a store does."""
    try:
        raise _driver_error_with_context()
    except OperationalError as exc:
        raise store_error_from_driver(
            exc, driver=_fakepg, store="document", operation="get"
        ) from exc


def _caught_store_driver_error() -> StoreDriverError:
    try:
        _raise_store_driver_error()
    except StoreDriverError as exc:
        return exc


def _assert_no_driver_text(out: str) -> None:
    assert _PASSWORD not in out
    assert _HOST not in out
    assert "fakeuser" not in out


_CHAINS = [
    pytest.param(configure_stderr_logging, id="cli-mcp-capture"),
    pytest.param(configure_logging, id="api-json"),
]


@pytest.fixture(autouse=True)
def _isolate_logging(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A freshly configured chain per test, and none left behind."""
    monkeypatch.setenv("TRELLIS_LOG_LEVEL", "INFO")
    monkeypatch.delenv("TRELLIS_LOG_FORMAT", raising=False)
    root = logging.getLogger()
    root_state = (list(root.handlers), root.level)
    uvicorn = {name: logging.getLogger(name) for name in _UVICORN_LOGGERS}
    uvicorn_state = {
        name: (list(lg.handlers), lg.propagate, lg.level)
        for name, lg in uvicorn.items()
    }
    reset_structlog_global_state()
    try:
        yield
    finally:
        reset_structlog_global_state()
        root.handlers, level = root_state
        root.setLevel(level)
        for name, (handlers, propagate, lg_level) in uvicorn_state.items():
            uvicorn[name].handlers = handlers
            uvicorn[name].propagate = propagate
            uvicorn[name].setLevel(lg_level)


def _console_api() -> None:
    """The API chain in console form (``TRELLIS_LOG_FORMAT=console``)."""
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("TRELLIS_LOG_FORMAT", "console")
        configure_logging()


_ALL_CHAINS = [*_CHAINS, pytest.param(_console_api, id="api-console")]


# ---------------------------------------------------------------------------
# The two sites named in #1384, through the configured chains
# ---------------------------------------------------------------------------


def _failing_strategy() -> SearchStrategy:
    strategy = MagicMock(spec=SearchStrategy)
    strategy.name = "keyword"
    strategy.search.side_effect = lambda *_a, **_k: _raise_store_driver_error()
    return strategy


def _healthy_strategy() -> SearchStrategy:
    strategy = MagicMock(spec=SearchStrategy)
    strategy.name = "semantic"
    strategy.search.return_value = [
        PackItem(item_id="a", item_type="document", excerpt="x", relevance_score=0.5)
    ]
    return strategy


@pytest.mark.parametrize("configure", _ALL_CHAINS)
def test_strategy_failed_withholds_the_driver_text(
    capsys: pytest.CaptureFixture[str],
    configure: Callable[[], None],
) -> None:
    configure()
    pack = PackBuilder(strategies=[_failing_strategy(), _healthy_strategy()]).build(
        "q", clearance="restricted"
    )
    out = capsys.readouterr().err

    assert [i.item_id for i in pack.items] == ["a"]
    assert "strategy_failed" in out
    assert "Traceback (most recent call last)" in out
    assert "trellis.errors.StoreDriverError" in out
    assert "fakepg.OperationalError" in out
    assert "fakepg.PoolError" in out
    assert "Document store get failed: OperationalError" in out
    assert "retryable" in out
    assert out.count(WITHHELD_MESSAGE) == 2
    _assert_no_driver_text(out)


class _WrapsDriverError:
    """A handler that turns a store's driver error into an untyped panic."""

    def __init__(self, *, chained: bool) -> None:
        self._chained = chained

    def handle(self, command: Command) -> tuple[str | None, str]:
        try:
            _raise_store_driver_error()
        except StoreDriverError as exc:
            if self._chained:
                raise RuntimeError(_WRAPPER_MESSAGE) from exc
            # Raised while handling, so the StoreDriverError is __context__.
            raise RuntimeError(_WRAPPER_MESSAGE)  # noqa: B904
        return None, "unreachable"


@pytest.mark.parametrize("configure", _ALL_CHAINS)
@pytest.mark.parametrize("chained", [True, False], ids=["cause", "context"])
def test_executor_panic_withholds_the_driver_text(
    capsys: pytest.CaptureFixture[str],
    configure: Callable[[], None],
    chained: bool,
) -> None:
    configure()
    result = MutationExecutor(
        event_log=MagicMock(),
        handlers={Operation.ENTITY_CREATE: _WrapsDriverError(chained=chained)},
    ).execute(
        Command(
            operation=Operation.ENTITY_CREATE,
            args={"entity_type": "service", "name": "synthetic"},
            command_id="cmd-synthetic-1384",
        )
    )
    out = capsys.readouterr().err

    assert result.status == CommandStatus.FAILED
    assert "handler_failed_unexpected" in out
    assert "Traceback (most recent call last)" in out
    # Above the StoreDriverError: kept in full.
    assert _WRAPPER_MESSAGE in out
    assert "trellis.errors.StoreDriverError" in out
    assert "fakepg.OperationalError" in out
    assert "error_class" in out
    _assert_no_driver_text(out)


def test_a_stdlib_record_through_the_api_bridge_withholds_the_driver_text(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Uvicorn logs an unhandled exception through stdlib ``logging``."""
    configure_logging()
    logging.getLogger("uvicorn.error").error(
        "Exception in ASGI application", exc_info=_caught_store_driver_error()
    )
    out = capsys.readouterr().err

    assert "Exception in ASGI application" in out
    assert "trellis.errors.StoreDriverError" in out
    _assert_no_driver_text(out)


# ---------------------------------------------------------------------------
# Untouched when there is no StoreDriverError
# ---------------------------------------------------------------------------


def _ordinary_chain() -> ValueError:
    try:
        try:
            raise OperationalError(_ORDINARY_MESSAGE + " inner")  # noqa: TRY301
        except OperationalError as inner:
            raise ValueError(_ORDINARY_MESSAGE) from inner
    except ValueError as exc:
        return exc


@pytest.mark.parametrize(
    "exc_info",
    [
        pytest.param("instance", id="instance"),
        pytest.param("tuple", id="tuple"),
        pytest.param("true", id="true-in-except"),
        pytest.param("none", id="no-exc-info"),
    ],
)
def test_an_event_without_a_store_driver_error_is_untouched(exc_info: str) -> None:
    exc = _ordinary_chain()
    value: object = {
        "instance": exc,
        "tuple": (type(exc), exc, exc.__traceback__),
        "true": True,
        "none": None,
    }[exc_info]
    event = {"event": "something_failed", "exc_info": value, "k": "v"}
    if exc_info == "none":
        del event["exc_info"]
    before = copy.copy(event)
    try:
        raise exc
    except ValueError:
        out = withhold_store_driver_text(None, "error", event)
    assert out is event
    assert out == before
    assert list(out) == list(before)


@pytest.mark.parametrize("configure", _CHAINS)
def test_an_ordinary_exception_renders_byte_for_byte_as_before(
    capsys: pytest.CaptureFixture[str], configure: Callable[[], None]
) -> None:
    """The configured chain renders a plain exception as ``format_exc_info`` does."""
    configure()
    exc = _ordinary_chain()
    structlog.get_logger("t").error("ordinary_failed", exc_info=exc)
    out = capsys.readouterr().err

    expected = "".join(traceback.format_exception(exc)).removesuffix("\n")
    if configure is configure_logging:
        [line] = [ln for ln in out.splitlines() if ln.strip()]
        payload = json.loads(line)
        assert payload["exception"] == expected
        assert "error_class" not in payload
        assert "retryable" not in payload
    else:
        assert expected in out
        assert "retryable" not in out


# ---------------------------------------------------------------------------
# The rendering itself
# ---------------------------------------------------------------------------


def test_the_rendering_matches_the_traceback_module_except_the_withheld_text() -> None:
    """Frames, class names and separators are the stdlib's own, in order."""
    exc = _caught_store_driver_error()
    driver = exc.__cause__
    assert driver is not None
    pool = driver.__context__
    assert pool is not None

    expected = "".join(traceback.format_exception(exc)).removesuffix("\n")
    for withheld in (driver, pool):
        original = traceback.format_exception_only(type(withheld), withheld)[0]
        cls = type(withheld)
        expected = expected.replace(
            original, f"{cls.__module__}.{cls.__qualname__}: {WITHHELD_MESSAGE}\n"
        )

    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert "exc_info" not in event
    assert event["exception"] == expected
    assert event["error_class"] == "OperationalError"
    assert event["retryable"] is True


def test_explicit_error_class_on_the_call_is_kept() -> None:
    exc = _caught_store_driver_error()
    event = withhold_store_driver_text(
        None, "error", {"exc_info": exc, "error_class": "Caller", "retryable": "x"}
    )
    assert event["error_class"] == "Caller"
    assert event["retryable"] == "x"
