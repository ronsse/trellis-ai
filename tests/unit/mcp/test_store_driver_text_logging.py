"""fastmcp's own log lines withhold a ``StoreDriverError``'s driver text (#1384).

fastmcp gives its ``fastmcp`` logger two ``RichHandler``\\ s and stops it
propagating, so a tool failure it logs with ``exc_info`` never reaches a
structlog chain. ``trellis.mcp.app`` attaches
:class:`trellis.logging.StoreDriverTextFilter` to those handlers. These tests
drive the real ``trellis.mcp.app.mcp`` through an in-memory client, with a
store read that raises the error, and read the process's stderr.

The http transport's uvicorn lines are covered by passing
:func:`trellis.logging.uvicorn_log_config` to ``mcp.run``; the last test pins
that ``main`` passes it.
"""

from __future__ import annotations

import types
from typing import Any, NoReturn

import fastmcp
import pytest
from fastmcp import Client

import trellis.mcp.server as server_mod
import trellis.mcp.tools.lookup as lookup_mod
from trellis.logging import WITHHELD_MESSAGE, uvicorn_log_config
from trellis.mcp.auth import set_auth_enforced
from trellis.stores.driver_errors import store_error_from_driver
from trellis.stores.registry import StoreRegistry

_PASSWORD = "-".join(("FAKE", "PASSWORD", "52aa"))  # noqa: FLY002
_HOST = "fake-db-host-c40.invalid"
_DSN = "postgresql://" + "fakeuser:" + _PASSWORD + "@" + _HOST + ":5432/fakedb"

_fakepg = types.ModuleType("fakepg")


class OperationalError(Exception):
    """A driver's connection error, whose text quotes the DSN."""


OperationalError.__module__ = "fakepg"
_fakepg.OperationalError = OperationalError  # type: ignore[attr-defined]
_fakepg.ProgrammingError = type("ProgrammingError", (Exception,), {})  # type: ignore[attr-defined]


def _raise_store_driver_error(*_args: Any, **_kwargs: Any) -> NoReturn:
    try:
        msg = f"connection to {_DSN} failed"
        raise OperationalError(msg)  # noqa: TRY301
    except OperationalError as exc:
        raise store_error_from_driver(
            exc, driver=_fakepg, store="document", operation="get"
        ) from exc


@pytest.fixture(autouse=True)
def _allow_in_memory_client() -> None:
    set_auth_enforced(enforced=False)


async def test_a_failed_tool_call_logged_by_fastmcp_withholds_the_driver_text(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    temp_registry: StoreRegistry,
) -> None:
    monkeypatch.setattr(lookup_mod, "PrecedentClearance", _raise_store_driver_error)
    async with Client(server_mod.mcp) as client:
        await client.call_tool("get_items", {"item_ids": ["x"]}, raise_on_error=False)
    err = capsys.readouterr().err
    # Rich wraps long lines; a secret split across a wrap is still a leak.
    flat = "".join(err.split())

    assert "StoreDriverError" in err
    assert "".join(WITHHELD_MESSAGE.split()) in flat
    assert _PASSWORD not in flat
    assert _HOST not in flat


def test_the_http_transport_passes_the_filtered_log_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []
    # A non-default level, set where fastmcp reads it (``FASTMCP_LOG_LEVEL``
    # populates this setting at import), so a hard-coded level cannot pass.
    monkeypatch.setattr(fastmcp.settings, "log_level", "WARNING")
    monkeypatch.setattr(server_mod, "configure_stderr_logging", lambda: None)
    monkeypatch.setattr(server_mod, "resolve_transport", lambda: "http")
    monkeypatch.setattr(
        server_mod,
        "resolve_http_settings",
        lambda: types.SimpleNamespace(
            host="127.0.0.1", port=1, path="/mcp", auth_mode="off"
        ),
    )
    for name in (
        "_configure_http_auth",
        "_prewarm_registry",
        "_install_http_shutdown_signal_handlers",
    ):
        monkeypatch.setattr(server_mod, name, lambda *_a: None)
    monkeypatch.setattr(server_mod.mcp, "run", lambda **kw: calls.append(kw))

    server_mod.main()

    [kwargs] = calls
    assert kwargs["transport"] == "http"
    assert kwargs["uvicorn_config"]["log_config"] == uvicorn_log_config()
    # fastmcp sets this from its setting only when neither key is given;
    # passed through, so uvicorn's level stays the one fastmcp would set.
    assert kwargs["uvicorn_config"]["log_level"] == "warning"
