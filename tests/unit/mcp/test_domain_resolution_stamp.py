"""Every trace-ingest surface records how its domain resolves, and only records.

``metadata["domain_resolution"]`` is written beside the trace; the stored
``context.domain`` is byte-identical to what the caller sent. Covered here
for both MCP surfaces (``save_experience`` and ``execute_mutation``), REST
``POST /traces`` and CLI ``trellis ingest trace``.
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import trellis.ops.domain_resolution as stamp_mod
import trellis_api.app as app_module
from tests.unit.mcp.conftest import unwrap_tool
from trellis.mcp.server import execute_mutation as _execute_mutation
from trellis.mcp.server import save_experience as _save_experience
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
)
from trellis.schemas.trace import Trace
from trellis.stores.registry import StoreRegistry
from trellis_api.routes import ingest as ingest_routes
from trellis_cli.main import app as cli_app
from trellis_cli.stores import _reset_registry, get_trace_store

if TYPE_CHECKING:
    from tests.structlog_isolation import IsolatedCliRunner

execute_mutation = unwrap_tool(_execute_mutation)
save_experience = unwrap_tool(_save_experience)

# Deliberately not in normal form, so a resolver that rewrote it would show.
# (Surrounding whitespace is stripped by schema validation, before any of
# this runs, so the sent value carries none.)
_SENT_DOMAIN = "Ledger_AI"


@pytest.fixture(autouse=True)
def _fresh_vocabulary() -> Any:
    clear_domain_vocabulary_cache()
    yield
    clear_domain_vocabulary_cache()


def _payload(domain: str | None = _SENT_DOMAIN, **extra: Any) -> dict[str, Any]:
    context: dict[str, Any] = {"agent_id": "a"}
    if domain is not None:
        context["domain"] = domain
    return {"source": "agent", "intent": "probe", "context": context, **extra}


def _save(surface: str, payload: dict[str, Any]) -> tuple[str, str]:
    """Ingest through an MCP surface; return ``(trace_id, response text)``."""
    if surface == "save_experience":
        text = save_experience(json.dumps(payload))
        return text.split("Trace saved: ", 1)[1].split(" ")[0], text
    text = execute_mutation(operation="trace.ingest", args={"trace": payload})
    data = json.loads(text)
    assert data["status"] == "success", data
    return data["created_id"], text


def _stored(registry: StoreRegistry, trace_id: str) -> Trace:
    stored = registry.operational.trace_store.get(trace_id)
    assert stored is not None
    return stored


def _seed(registry: StoreRegistry, domain: str) -> None:
    registry.operational.trace_store.append(
        Trace.model_validate(_payload(domain=domain))
    )


@pytest.fixture(params=["save_experience", "execute_mutation"])
def surface(request: pytest.FixtureRequest) -> str:
    return request.param


class TestMcpSurfaces:
    def test_records_resolution_and_stores_domain_as_sent(
        self, surface: str, temp_registry: StoreRegistry
    ) -> None:
        _seed(temp_registry, "ledger-ai")
        trace_id, _ = _save(surface, _payload())
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain == _SENT_DOMAIN
        assert stored.metadata[DOMAIN_RESOLUTION_KEY] == {
            "raw": _SENT_DOMAIN,
            "resolved": "ledger-ai",
            "how": "normalised",
        }

    def test_no_domain_no_record(
        self, surface: str, temp_registry: StoreRegistry
    ) -> None:
        trace_id, _ = _save(surface, _payload(domain=None))
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain is None
        assert DOMAIN_RESOLUTION_KEY not in stored.metadata

    def test_caller_supplied_key_is_kept(
        self, surface: str, temp_registry: StoreRegistry
    ) -> None:
        trace_id, _ = _save(
            surface, _payload(metadata={DOMAIN_RESOLUTION_KEY: {"mine": True}})
        )
        stored = _stored(temp_registry, trace_id)
        assert stored.metadata[DOMAIN_RESOLUTION_KEY] == {"mine": True}
        assert stored.context.domain == _SENT_DOMAIN

    def test_a_raising_resolver_leaves_the_write_succeeding(
        self,
        surface: str,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "resolver exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(stamp_mod, "resolve_domain", boom)
        trace_id, _ = _save(surface, _payload())
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain == _SENT_DOMAIN
        assert DOMAIN_RESOLUTION_KEY not in stored.metadata


class TestSaveExperienceEcho:
    def test_new_domain_with_neighbours_gains_one_note_on_the_same_line(
        self, temp_registry: StoreRegistry
    ) -> None:
        _seed(temp_registry, "ledger-ai")
        _seed(temp_registry, "ledger")
        payload = _payload(domain="ledger-a")
        payload["trace_id"] = "echo-trace-1"
        text = save_experience(json.dumps(payload))
        # One line, ``repaired_note`` style: the id stays the first token
        # after ``Trace saved:``, so a parser that takes the first token finds
        # it. One that takes the whole tail (``.strip()``) gets the note too.
        assert "\n" not in text
        assert text.split("Trace saved: ", 1)[1].split(" ")[0] == "echo-trace-1"
        assert text == (
            "Trace saved: echo-trace-1 | "
            'domain "ledger-a" is new here; existing names close to it: '
            "ledger-ai, ledger. If one is the same project, use it next time."
        )

    @pytest.mark.parametrize("domain", ["ledger-ai", "Ledger_AI", "weather", None])
    def test_response_unchanged_otherwise(
        self, temp_registry: StoreRegistry, domain: str | None
    ) -> None:
        _seed(temp_registry, "ledger-ai")
        payload = _payload(domain=domain)
        payload["trace_id"] = "plain-trace-1"
        text = save_experience(json.dumps(payload))
        assert text == "Trace saved: plain-trace-1"


class TestRest:
    @pytest.fixture
    def client(self, tmp_path: Path) -> Any:
        registry = StoreRegistry(stores_dir=tmp_path / "rest-stores")
        app_module._registry = registry

        @asynccontextmanager
        async def noop_lifespan(app: FastAPI) -> Any:
            yield

        api = FastAPI(lifespan=noop_lifespan)
        api.include_router(ingest_routes.router, prefix="/api/v1")
        with TestClient(api) as c:
            yield c, registry
        registry.close()
        app_module._registry = None

    def test_records_resolution_and_stores_domain_as_sent(self, client: Any) -> None:
        c, registry = client
        _seed(registry, "ledger-ai")
        resp = c.post("/api/v1/traces", json=_payload())
        assert resp.status_code == 200, resp.text
        stored = _stored(registry, resp.json()["trace_id"])
        assert stored.context.domain == _SENT_DOMAIN
        assert stored.metadata[DOMAIN_RESOLUTION_KEY]["resolved"] == "ledger-ai"


class TestCli:
    def test_records_resolution_and_stores_domain_as_sent(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        cli_runner: IsolatedCliRunner,
    ) -> None:
        data_dir = tmp_path / "cli-data"
        (data_dir / "stores").mkdir(parents=True)
        monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "cli-config"))
        monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
        _reset_registry()
        try:
            path = tmp_path / "trace.json"
            path.write_text(json.dumps(_payload()))
            # ``cli_runner``, not a bare ``CliRunner``: the CLI configures
            # structlog with ``cache_logger_on_first_use``, and a bare runner
            # left that bind memoised on module-level proxies, blinding a
            # later ``capture_logs`` (test_audit_emit_guard in suite order).
            result = cli_runner.invoke(
                cli_app, ["ingest", "trace", str(path), "--format", "json"]
            )
            assert result.exit_code == 0, result.stdout
            trace_id = json.loads(result.stdout.strip())["trace_id"]
            stored = get_trace_store().get(trace_id)
            assert stored is not None
            assert stored.context.domain == _SENT_DOMAIN
            assert stored.metadata[DOMAIN_RESOLUTION_KEY]["how"] == "new"
        finally:
            _reset_registry()
