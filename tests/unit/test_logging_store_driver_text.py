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
import os
import subprocess
import sys
import traceback
import types
from typing import TYPE_CHECKING, NoReturn
from unittest.mock import MagicMock

import pytest
import structlog
import uvicorn

import trellis.logging as trellis_logging_mod
from tests.integration._live_server import repo_src_pythonpath
from tests.structlog_isolation import reset_structlog_global_state
from trellis.errors import StoreDriverError
from trellis.logging import (
    WITHHELD_MESSAGE,
    StoreDriverTextFilter,
    configure_stderr_logging,
    install_store_driver_filter,
    uvicorn_log_config,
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
    """A stdlib record that propagates to root renders through the bridge.

    This holds before uvicorn starts; once ``uvicorn.run`` applies its own
    ``log_config`` its loggers stop propagating, which
    ``test_uvicorn_config_after_configure_logging_withholds`` covers.
    """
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


def test_a_note_on_the_store_driver_error_itself_is_kept() -> None:
    """Scoping: only what prints *below* the ``StoreDriverError`` is withheld."""
    exc = _caught_store_driver_error()
    exc.add_note("note on the wrapper 9f2")
    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert "note on the wrapper 9f2" in event["exception"]
    _assert_no_driver_text(event["exception"])


# ---------------------------------------------------------------------------
# Shapes of the chain below and around the StoreDriverError
# ---------------------------------------------------------------------------


def _rendered(exc: BaseException) -> str:
    event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert "exc_info" not in event
    return str(event["exception"])


def test_a_note_on_a_withheld_exception_is_withheld_too() -> None:
    exc = _caught_store_driver_error()
    driver = exc.__cause__
    assert driver is not None
    driver.add_note("retrying " + _DSN)
    out = _rendered(exc)
    assert "retrying" not in out
    _assert_no_driver_text(out)


def test_a_suppressed_context_is_not_searched() -> None:
    """``raise X from None`` hides the ``StoreDriverError``; the event is untouched.

    The traceback prints only ``X``, so there is nothing to withhold, and an
    event the processor rewrites anyway would lose the plain rendering.
    """
    try:
        try:
            _raise_store_driver_error()
        except StoreDriverError:
            raise ValueError(_ORDINARY_MESSAGE) from None
    except ValueError as exc:
        hidden = exc
    assert isinstance(hidden.__context__, StoreDriverError)
    event = {"event": "e", "exc_info": hidden}
    out = withhold_store_driver_text(None, "error", dict(event))
    assert out == event


def _group_member_error() -> ExceptionGroup:
    try:
        msg = "batch failed"
        raise ExceptionGroup(msg, [_caught_store_driver_error()])  # noqa: TRY301
    except ExceptionGroup as group:
        return group


def test_a_store_driver_error_inside_an_exception_group() -> None:
    out = _rendered(_group_member_error())
    assert "ExceptionGroup: batch failed" in out
    assert "trellis.errors.StoreDriverError" in out
    assert out.count(WITHHELD_MESSAGE) == 2
    _assert_no_driver_text(out)


def test_an_exception_group_in_the_chain() -> None:
    try:
        try:
            raise _group_member_error()
        except ExceptionGroup as group:
            raise RuntimeError(_WRAPPER_MESSAGE) from group
    except RuntimeError as exc:
        out = _rendered(exc)
    assert _WRAPPER_MESSAGE in out
    _assert_no_driver_text(out)


def test_the_members_of_a_group_below_a_store_driver_error() -> None:
    try:
        try:
            msg = "pool"
            raise ExceptionGroup(msg, [OperationalError(_DSN)])  # noqa: TRY301
        except ExceptionGroup as group:
            raise store_error_from_driver(
                OperationalError("x"), driver=_fakepg, store="document", operation="get"
            ) from group
    except StoreDriverError as exc:
        out = _rendered(exc)
    assert "fakepg.OperationalError" in out
    _assert_no_driver_text(out)


def test_a_cycle_in_the_chain_ends_and_withholds() -> None:
    exc = _caught_store_driver_error()
    driver = exc.__cause__
    assert driver is not None
    driver.__cause__ = exc  # exc -> driver -> exc
    out = _rendered(exc)
    assert "trellis.errors.StoreDriverError" in out
    _assert_no_driver_text(out)


def test_a_raw_driver_error_raised_above_one_keeps_its_text() -> None:
    """Scoping: the outer exception is not below the ``StoreDriverError``."""
    outer_text = "outer failure, not below the wrapper 4c1"
    try:
        try:
            _raise_store_driver_error()
        except StoreDriverError:
            raise OperationalError(outer_text)  # noqa: B904
    except OperationalError as exc:
        out = _rendered(exc)
    assert outer_text in out
    _assert_no_driver_text(out)


def _translated_after_a_retry() -> ConnectionError:
    """One ``StoreDriverError`` reached by a printed and an unprinted path.

    A retry wrapper gives up with ``TimeoutError from s``; while handling it,
    a translation layer raises ``ConnectionError from domain``, where
    ``domain.__cause__`` is the same ``s``. The traceback prints
    ``ConnectionError <- domain <- s <- driver error`` and never the
    ``TimeoutError`` context, because ``__cause__`` is set. Built with
    ``compact=False``, ``TracebackException`` also builds that unprinted
    context first and marks ``s`` seen there, so the printed path reads no
    ``StoreDriverError`` and the driver text prints.
    """
    saved = _caught_store_driver_error()
    try:
        try:
            raise TimeoutError(_WRAPPER_MESSAGE) from saved  # noqa: TRY301
        except TimeoutError:
            domain = LookupError(_ORDINARY_MESSAGE)
            domain.__cause__ = saved
            msg = "request failed"
            raise ConnectionError(msg) from domain
    except ConnectionError as exc:
        return exc


@pytest.mark.parametrize("configure", _ALL_CHAINS)
def test_a_store_driver_error_also_reached_through_an_unprinted_context(
    capsys: pytest.CaptureFixture[str],
    configure: Callable[[], None],
) -> None:
    """The walk builds the tree with ``compact=True``, as the renderers do."""
    exc = _translated_after_a_retry()
    # The case only means something while the stdlib really prints the text.
    assert _PASSWORD in "".join(traceback.format_exception(exc))
    configure()
    structlog.get_logger("t").error("request_failed", exc_info=exc)
    out = capsys.readouterr().err

    assert "request failed" in out
    assert _ORDINARY_MESSAGE in out
    assert "trellis.errors.StoreDriverError" in out
    assert WITHHELD_MESSAGE in out
    _assert_no_driver_text(out)


def test_the_filter_withholds_through_an_unprinted_context_too() -> None:
    exc = _translated_after_a_retry()
    record = _record(exc)
    assert StoreDriverTextFilter().filter(record) is True
    assert record.exc_info == (None, None, None)
    out = logging.Formatter().format(record)
    assert "trellis.errors.StoreDriverError" in out
    assert WITHHELD_MESSAGE in out
    _assert_no_driver_text(out)


def test_error_class_and_retryable_come_from_the_outermost_one() -> None:
    """Two chained ``StoreDriverError``\\ s: the event names the outer one."""
    inner = _caught_store_driver_error()
    assert (inner.error_class, inner.retryable) == ("OperationalError", True)
    try:
        msg = "Graph store upsert failed: Outer"
        raise StoreDriverError(  # noqa: TRY301
            msg, store="graph", error_class="OuterClass", retryable=False
        ) from inner
    except StoreDriverError as exc:
        event = withhold_store_driver_text(None, "error", {"exc_info": exc})
    assert event["error_class"] == "OuterClass"
    assert event["retryable"] is False
    _assert_no_driver_text(event["exception"])


def test_a_missing_message_attribute_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If a Python version drops ``_str``, print no message rather than one."""
    monkeypatch.setattr(trellis_logging_mod, "_withhold", lambda _te, _exc: False)
    out = _rendered(_caught_store_driver_error())
    assert out == f"StoreDriverError: {WITHHELD_MESSAGE}"


# ---------------------------------------------------------------------------
# A caller's own ``exception=`` key
# ---------------------------------------------------------------------------


def test_a_callers_exception_key_without_exc_info_is_kept() -> None:
    event = {"event": "e", "exception": "caller text"}
    assert withhold_store_driver_text(None, "error", dict(event)) == event


def test_a_callers_exception_key_is_replaced_as_format_exc_info_replaces_it() -> None:
    """Parity: ``format_exc_info`` overwrites it for any other exception."""
    ordinary = structlog.processors.format_exc_info(
        None, "error", {"exception": "caller text", "exc_info": _ordinary_chain()}
    )
    assert ordinary["exception"] != "caller text"
    event = withhold_store_driver_text(
        None,
        "error",
        {"exception": "caller text", "exc_info": _caught_store_driver_error()},
    )
    assert event["exception"].startswith("Traceback (most recent call last)")


# ---------------------------------------------------------------------------
# Stdlib handlers structlog does not render through
# ---------------------------------------------------------------------------


def _record(exc: BaseException, name: str = "anyio") -> logging.LogRecord:
    return logging.getLogger(name).makeRecord(
        name,
        logging.ERROR,
        __file__,
        1,
        "Exception in ASGI application",
        (),
        (type(exc), exc, exc.__traceback__),
    )


def test_the_filter_renders_what_the_processor_renders() -> None:
    exc = _caught_store_driver_error()
    record = _record(exc)
    assert StoreDriverTextFilter().filter(record) is True
    assert record.exc_info == (None, None, None)
    assert record.exc_text == _rendered(exc)
    out = logging.Formatter().format(record)
    assert "Exception in ASGI application" in out
    _assert_no_driver_text(out)


def test_the_filter_leaves_an_ordinary_record_alone() -> None:
    exc = _ordinary_chain()
    record = _record(exc)
    before = dict(record.__dict__)
    assert StoreDriverTextFilter().filter(record) is True
    assert record.__dict__ == before


def test_last_resort_carries_the_filter_and_withholds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The CLI, the MCP server and the workers leave root with no handler."""
    install_store_driver_filter()
    install_store_driver_filter()
    assert logging.lastResort is not None
    filters = [
        f for f in logging.lastResort.filters if isinstance(f, StoreDriverTextFilter)
    ]
    assert len(filters) == 1
    logging.lastResort.handle(_record(_caught_store_driver_error()))
    out = capsys.readouterr().err
    assert "trellis.errors.StoreDriverError" in out
    assert WITHHELD_MESSAGE in out
    _assert_no_driver_text(out)


def test_fastmcp_handlers_carry_the_filter_once_trellis_mcp_app_is_imported() -> None:
    """In a fresh interpreter, so no earlier test's install hides a missing one."""
    code = (
        "import logging, trellis.mcp.app\n"
        "from trellis.logging import StoreDriverTextFilter as F\n"
        "hs = logging.getLogger('fastmcp').handlers\n"
        "print(len(hs), sum(any(isinstance(f, F) for f in h.filters) for h in hs))\n"
    )
    # This checkout's src/, not the venv's editable install (#431).
    env = {**os.environ, "PYTHONPATH": repo_src_pythonpath()}
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        check=True,
        timeout=120,
    )
    handlers, filtered = done.stdout.split()
    assert int(handlers) >= 2
    assert filtered == handlers


# ---------------------------------------------------------------------------
# uvicorn's own handlers: the API and the MCP http transport
# ---------------------------------------------------------------------------


async def _asgi_app(scope: object, receive: object, send: object) -> None:
    return None


def test_uvicorn_config_after_configure_logging_withholds(
    capsys: pytest.CaptureFixture[str],
) -> None:
    """What ``uvicorn.run`` does: build its ``Config`` after trellis's logging."""
    configure_logging()
    uvicorn.Config(_asgi_app, host="127.0.0.1", port=1, log_config=uvicorn_log_config())
    logging.getLogger("uvicorn.error").error(
        "Exception in ASGI application", exc_info=_caught_store_driver_error()
    )
    out = capsys.readouterr().err
    assert "Exception in ASGI application" in out
    assert WITHHELD_MESSAGE in out
    _assert_no_driver_text(out)


def _uvicorn_lines(
    capsys: pytest.CaptureFixture[str], log_config: dict[str, object]
) -> tuple[str, str]:
    uvicorn.Config(_asgi_app, host="127.0.0.1", port=1, log_config=log_config)
    capsys.readouterr()
    logging.getLogger("uvicorn.error").info("Started server process [%d]", 7)
    logging.getLogger("uvicorn.error").error(
        "Exception in ASGI application", exc_info=_ordinary_chain()
    )
    logging.getLogger("uvicorn.access").info(
        '%s - "%s %s HTTP/%s" %d', "127.0.0.1:5", "GET", "/api/version", "1.1", 200
    )
    captured = capsys.readouterr()
    return captured.out, captured.err


def test_uvicorn_lines_without_a_store_driver_error_are_byte_identical(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from uvicorn.config import LOGGING_CONFIG

    configure_logging()
    default = _uvicorn_lines(capsys, copy.deepcopy(LOGGING_CONFIG))
    filtered = _uvicorn_lines(capsys, uvicorn_log_config())
    assert "GET /api/version" in default[0]
    assert _ORDINARY_MESSAGE in default[1]
    assert filtered == default


def test_uvicorn_log_config_leaves_uvicorns_own_config_alone() -> None:
    from uvicorn.config import LOGGING_CONFIG

    before = copy.deepcopy(LOGGING_CONFIG)
    config = uvicorn_log_config()
    assert before == LOGGING_CONFIG
    assert config["formatters"] == before["formatters"]
    assert config["loggers"] == before["loggers"]
    for handler in config["handlers"].values():
        assert handler["filters"] == ["withhold_store_driver_text"]


def test_the_api_main_passes_the_filtered_log_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import trellis_api.app as api_app

    calls: list[dict[str, object]] = []
    monkeypatch.setattr(uvicorn, "run", lambda *_a, **kw: calls.append(kw))
    monkeypatch.setattr(api_app, "create_app", lambda **_kw: object())
    monkeypatch.setattr(api_app.StoreRegistry, "from_config_dir", lambda: None)
    api_app.main(host="127.0.0.1", port=8765)
    [kwargs] = calls
    assert kwargs["log_config"] == uvicorn_log_config()
