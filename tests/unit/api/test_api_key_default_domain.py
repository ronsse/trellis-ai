"""REST: a key's default domain (decision-ledger D-6), write side only.

``PUT /api-keys/{id}/defaults`` is an admin route like the rest of the
family. ``POST /traces`` fills an omitted ``context.domain`` from the calling
key's default and never replaces one the body set. ``POST /packs`` ignores
the default: a key carrying one is served exactly the pack, and withholds
exactly the items, a key without one is (D-5: a fed domain would narrow it).
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

import trellis.auth.trace_defaults as trace_defaults_module
import trellis_api.app as app_module
from trellis.auth import (
    SCOPE_ADMIN,
    SCOPE_INGEST,
    SCOPE_MUTATE,
    SCOPE_READ,
    build_key_defaults,
)
from trellis.auth.trace_defaults import (
    DOMAIN_SOURCE_API_KEY_DEFAULT,
    DOMAIN_SOURCE_KEY,
    DOMAIN_SOURCE_UNVERIFIED_KEY,
)
from trellis.core.ids import generate_ulid
from trellis.mutate.api_key_commands import build_mint_command
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_api.app import create_app

BASE = "/api/v1/api-keys"


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[StoreRegistry]:
    reg = StoreRegistry(stores_dir=tmp_path / "stores")
    app_module._registry = reg
    yield reg
    reg.close()
    app_module._registry = None


@pytest.fixture(autouse=True)
def _auth_required(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRELLIS_API_KEY", raising=False)
    monkeypatch.setenv("TRELLIS_AUTH_MODE", "required")


@pytest.fixture
def client(registry: StoreRegistry) -> TestClient:
    return TestClient(create_app())


def _seed(
    registry: StoreRegistry,
    scopes: list[str],
    name: str = "caller",
    domain: str | None = None,
) -> tuple[str, str]:
    token, record, _command = build_mint_command(
        name,
        scopes,
        requested_by="test:seed",
        defaults=build_key_defaults(domain=domain),
    )
    registry.operational.api_key_store.create(record)
    return token, record.key_id


def _h(token: str) -> dict[str, str]:
    return {"X-API-Key": token}


@pytest.fixture
def admin(registry: StoreRegistry) -> tuple[str, str]:
    return _seed(registry, [SCOPE_ADMIN], "root")


def _stored_defaults(registry: StoreRegistry, key_id: str) -> Any:
    record = registry.operational.api_key_store.get(key_id)
    assert record is not None
    return record.defaults


class TestSetDefaultsRoute:
    def test_non_admin_and_anonymous_are_refused(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, key_id = _seed(registry, [SCOPE_READ, SCOPE_INGEST])
        body = {"defaults": {"domain": "x"}}
        resp = client.put(f"{BASE}/{key_id}/defaults", json=body, headers=_h(token))
        assert resp.status_code == 403
        assert client.put(f"{BASE}/{key_id}/defaults", json=body).status_code == 401
        assert _stored_defaults(registry, key_id) is None

    def test_it_sets_audits_and_lists_the_default(
        self, client: TestClient, registry: StoreRegistry, admin: tuple[str, str]
    ) -> None:
        _, key_id = _seed(registry, [SCOPE_INGEST])
        resp = client.put(
            f"{BASE}/{key_id}/defaults",
            json={"defaults": {"domain": " platform "}},
            headers=_h(admin[0]),
        )
        assert resp.status_code == 200, resp.text
        assert resp.json()["defaults"] == {"domain": "platform"}
        assert _stored_defaults(registry, key_id).domain == "platform"
        (event,) = registry.operational.event_log.get_events(
            event_type=EventType.API_KEY_UPDATED, limit=10
        )
        assert event.payload["actor_key_id"] == admin[1]
        assert event.payload["defaults"] == {"domain": "platform"}
        listed = client.get(BASE, headers=_h(admin[0])).json()["keys"]
        assert {r["key_id"]: r for r in listed}[key_id]["defaults"] == {
            "domain": "platform"
        }

    @pytest.mark.parametrize("body", [{}, {"defaults": None}, {"defaults": {}}])
    def test_null_or_empty_clears_it(
        self,
        client: TestClient,
        registry: StoreRegistry,
        admin: tuple[str, str],
        body: dict[str, Any],
    ) -> None:
        _, key_id = _seed(registry, [SCOPE_INGEST], domain="platform")
        resp = client.put(f"{BASE}/{key_id}/defaults", json=body, headers=_h(admin[0]))
        assert resp.status_code == 200, resp.text
        assert resp.json()["defaults"] is None
        assert _stored_defaults(registry, key_id) is None

    @pytest.mark.parametrize(
        "defaults",
        [{"domain": "a\nb"}, {"domain": "   "}, {"domain": "x" * 121}],
    )
    def test_a_refused_value_is_400_and_changes_nothing(
        self,
        client: TestClient,
        registry: StoreRegistry,
        admin: tuple[str, str],
        defaults: dict[str, Any],
    ) -> None:
        _, key_id = _seed(registry, [SCOPE_INGEST], domain="kept")
        resp = client.put(
            f"{BASE}/{key_id}/defaults",
            json={"defaults": defaults},
            headers=_h(admin[0]),
        )
        assert resp.status_code == 400, resp.text
        assert "a\nb" not in resp.text
        assert _stored_defaults(registry, key_id).domain == "kept"

    def test_an_unknown_field_is_422(
        self, client: TestClient, registry: StoreRegistry, admin: tuple[str, str]
    ) -> None:
        _, key_id = _seed(registry, [SCOPE_INGEST])
        resp = client.put(
            f"{BASE}/{key_id}/defaults",
            json={"defaults": {"domain": "x", "agent_id": "y"}},
            headers=_h(admin[0]),
        )
        assert resp.status_code == 422
        assert _stored_defaults(registry, key_id) is None

    def test_unknown_is_404_and_revoked_is_409(
        self, client: TestClient, registry: StoreRegistry, admin: tuple[str, str]
    ) -> None:
        body = {"defaults": {"domain": "x"}}
        resp = client.put(
            f"{BASE}/000000000000/defaults", json=body, headers=_h(admin[0])
        )
        assert resp.status_code == 404
        _, key_id = _seed(registry, [SCOPE_INGEST])
        registry.operational.api_key_store.revoke(key_id)
        resp = client.put(f"{BASE}/{key_id}/defaults", json=body, headers=_h(admin[0]))
        assert resp.status_code == 409


class TestMintWithDefaults:
    def test_mint_stores_the_default(
        self, client: TestClient, registry: StoreRegistry, admin: tuple[str, str]
    ) -> None:
        resp = client.post(
            BASE,
            json={
                "name": "writer",
                "scopes": ["ingest"],
                "defaults": {"domain": "platform"},
            },
            headers=_h(admin[0]),
        )
        assert resp.status_code == 201, resp.text
        body = resp.json()
        assert body["defaults"] == {"domain": "platform"}
        assert _stored_defaults(registry, body["key_id"]).domain == "platform"

    def test_mint_with_a_refused_default_is_400_and_mints_nothing(
        self, client: TestClient, registry: StoreRegistry, admin: tuple[str, str]
    ) -> None:
        resp = client.post(
            BASE,
            json={"name": "w", "scopes": ["ingest"], "defaults": {"domain": "\x1b"}},
            headers=_h(admin[0]),
        )
        assert resp.status_code == 400
        assert [r.name for r in registry.operational.api_key_store.list()] == ["root"]


# ---------------------------------------------------------------------------
# POST /traces fills the default
# ---------------------------------------------------------------------------


def _trace_body(**context: Any) -> dict[str, Any]:
    return {
        "source": "agent",
        "intent": "exercise the key default domain",
        "context": {"agent_id": "a", **context},
    }


def _post_trace(client: TestClient, token: str | None, body: dict[str, Any]) -> Any:
    headers = _h(token) if token else {}
    resp = client.post("/api/v1/traces", json=body, headers=headers)
    assert resp.status_code == 200, resp.text
    return resp.json()["trace_id"]


def _stored(registry: StoreRegistry, trace_id: str) -> Any:
    trace = registry.operational.trace_store.get(trace_id)
    assert trace is not None
    return trace


class TestTraceIngestFill:
    @pytest.mark.parametrize("context", [{}, {"domain": ""}, {"domain": "  "}])
    def test_an_omitted_domain_is_filled_and_recorded(
        self, client: TestClient, registry: StoreRegistry, context: dict[str, Any]
    ) -> None:
        token, _ = _seed(registry, [SCOPE_INGEST], domain="platform")
        trace = _stored(registry, _post_trace(client, token, _trace_body(**context)))
        assert trace.context.domain == "platform"
        assert trace.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT

    def test_the_callers_domain_wins(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, _ = _seed(registry, [SCOPE_INGEST], domain="platform")
        trace = _stored(
            registry, _post_trace(client, token, _trace_body(domain="data"))
        )
        assert trace.context.domain == "data"
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_a_key_without_a_default_leaves_the_trace_alone(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, _ = _seed(registry, [SCOPE_INGEST])
        trace = _stored(registry, _post_trace(client, token, _trace_body()))
        assert trace.context.domain is None
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_auth_off_is_unaffected(
        self,
        client: TestClient,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # A key with a default exists, but auth off resolves no key at all.
        token, _ = _seed(registry, [SCOPE_INGEST], domain="platform")
        monkeypatch.setenv("TRELLIS_AUTH_MODE", "off")
        trace = _stored(registry, _post_trace(client, token, _trace_body()))
        assert trace.context.domain is None
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_the_fill_runs_before_the_domain_resolution_stamp(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        """The stamp sees the filled domain, so both records land on the trace."""
        token, _ = _seed(registry, [SCOPE_INGEST], domain="payments-service")
        trace = _stored(registry, _post_trace(client, token, _trace_body()))
        assert trace.context.domain == "payments-service"
        assert trace.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT
        resolution = trace.metadata[DOMAIN_RESOLUTION_KEY]
        assert resolution["raw"] == "payments-service"
        assert resolution["resolved"] == "payments-service"

    def test_a_failing_fill_does_not_fail_the_write(
        self,
        client: TestClient,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError

        monkeypatch.setattr(trace_defaults_module, "_fill", _boom)
        token, _ = _seed(registry, [SCOPE_INGEST], domain="platform")
        trace = _stored(registry, _post_trace(client, token, _trace_body()))
        assert trace.context.domain is None
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_an_unreadable_stored_default_still_authenticates_and_writes(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, key_id = _seed(registry, [SCOPE_INGEST], domain="platform")
        db_path = registry.operational.api_key_store._db_path  # type: ignore[attr-defined]
        conn = sqlite3.connect(db_path)
        try:
            conn.execute(
                "UPDATE trellis_api_keys SET defaults = ? WHERE key_id = ?",
                ('{"domain": "x", "agent_id": "a later field"}', key_id),
            )
            conn.commit()
        finally:
            conn.close()
        trace = _stored(registry, _post_trace(client, token, _trace_body()))
        assert trace.context.domain is None
        assert DOMAIN_SOURCE_KEY not in trace.metadata


# ---------------------------------------------------------------------------
# POST /packs ignores the default
# ---------------------------------------------------------------------------

_INTENT = "deployment runbook for the alpha service"

#: Each document carries its domain in both places the domain gates read
#: (scalar ``domain`` for the semantic axis, ``content_tags`` for keyword).
_DOCS = {
    "doc-alpha-runbook": (
        (
            "Alpha service deployment runbook: drain the queue, roll the pods, "
            "verify health checks before reopening traffic."
        ),
        "platform",
    ),
    "doc-alpha-rollback": (
        (
            "Alpha service rollback procedure: redeploy the previous image and "
            "replay the queue from the checkpoint."
        ),
        "platform",
    ),
    "doc-beta-notes": (
        "Beta service notes on deployment cadence and runbook review ownership.",
        "data",
    ),
    "doc-gamma-deploy": (
        "Gamma billing export deployment runbook and finance review contacts.",
        "finance",
    ),
}

_VOLATILE_KEY = re.compile(
    r"(^pack_id$|_at$|^timestamp$|duration|latency|elapsed|_ms$|^trace_id$)"
)


def _batch_trace(client: TestClient, token: str | None, body: dict[str, Any]) -> str:
    """Ingest *body* as one ``trace.ingest`` command on the batch route."""
    trace_id = generate_ulid()
    headers = _h(token) if token else {}
    resp = client.post(
        "/api/v1/commands/batch",
        json={
            "commands": [
                {
                    "operation": "trace.ingest",
                    "args": {"trace": {**body, "trace_id": trace_id}},
                }
            ]
        },
        headers=headers,
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["succeeded"] == 1, resp.text
    return trace_id


class TestBatchTraceIngestFill:
    """``POST /commands/batch`` with ``trace.ingest`` fills, then stamps, as
    MCP ``execute_mutation`` does."""

    def test_the_fill_runs_before_the_domain_resolution_stamp(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, _ = _seed(registry, [SCOPE_MUTATE], domain="payments-service")
        trace = _stored(registry, _batch_trace(client, token, _trace_body()))
        assert trace.context.domain == "payments-service"
        assert trace.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT
        resolution = trace.metadata[DOMAIN_RESOLUTION_KEY]
        assert resolution["raw"] == "payments-service"
        assert resolution["resolved"] == "payments-service"

    def test_the_callers_domain_wins(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, _ = _seed(registry, [SCOPE_MUTATE], domain="platform")
        trace = _stored(
            registry, _batch_trace(client, token, _trace_body(domain="data"))
        )
        assert trace.context.domain == "data"
        assert DOMAIN_SOURCE_KEY not in trace.metadata
        assert trace.metadata[DOMAIN_RESOLUTION_KEY]["raw"] == "data"

    def test_a_failing_fill_does_not_fail_the_write(
        self,
        client: TestClient,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError

        monkeypatch.setattr(trace_defaults_module, "_fill", _boom)
        token, _ = _seed(registry, [SCOPE_MUTATE], domain="platform")
        trace = _stored(registry, _batch_trace(client, token, _trace_body()))
        assert trace.context.domain is None
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_a_callers_own_unverified_value_is_kept(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        token, _ = _seed(registry, [SCOPE_MUTATE], domain="platform")
        body = {
            **_trace_body(),
            "metadata": {
                DOMAIN_SOURCE_KEY: "declared",
                DOMAIN_SOURCE_UNVERIFIED_KEY: "earlier",
            },
        }
        trace = _stored(registry, _batch_trace(client, token, body))
        assert trace.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT
        assert trace.metadata[DOMAIN_SOURCE_UNVERIFIED_KEY] == "earlier"
        assert trace.metadata[f"{DOMAIN_SOURCE_UNVERIFIED_KEY}_2"] == "declared"


def _scrub(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            k: _scrub(v)
            for k, v in sorted(value.items())
            if not _VOLATILE_KEY.search(k)
        }
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    if isinstance(value, float):
        # Scores carry clock-derived float noise far below a real change.
        return float(f"{value:.4g}")
    return value


def _seed_corpus(registry: StoreRegistry) -> None:
    for doc_id, (content, domain) in _DOCS.items():
        registry.knowledge.document_store.put(
            doc_id,
            content,
            {"domain": domain, "content_tags": {"domain": [domain]}},
        )


def _pack(
    client: TestClient, registry: StoreRegistry, token: str, **body: Any
) -> tuple[Any, Any]:
    """The scrubbed response and the pack's ``PACK_ASSEMBLED`` rows."""
    resp = client.post(
        "/api/v1/packs",
        json={"intent": _INTENT, "max_items": 10, **body},
        headers=_h(token),
    )
    assert resp.status_code == 200, resp.text
    payload = resp.json()
    (event,) = registry.operational.event_log.get_events(
        event_type=EventType.PACK_ASSEMBLED,
        entity_id=payload["pack_id"],
        limit=5,
    )
    rows = {
        "injected_items": event.payload.get("injected_items"),
        "rejected_items": event.payload.get("rejected_items"),
        "domain": event.payload.get("domain"),
    }
    return _scrub(payload), _scrub(rows)


class TestPacksIgnoreTheDefault:
    def test_a_key_with_a_default_is_served_the_same_pack(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        _seed_corpus(registry)
        plain_token, _ = _seed(registry, [SCOPE_READ], name="plain")
        default_token, _ = _seed(
            registry, [SCOPE_READ], name="defaulted", domain="platform"
        )
        plain_resp, plain_rows = _pack(client, registry, plain_token)
        default_resp, default_rows = _pack(client, registry, default_token)
        assert plain_resp["items"], "the scenario must serve something"
        assert default_resp == plain_resp
        assert default_rows == plain_rows
        assert default_resp["domain"] is None

    def test_the_comparison_can_see_a_domain(
        self, client: TestClient, registry: StoreRegistry
    ) -> None:
        """Guard: had the default reached the pack, the test above would fail.

        The same corpus with the domain sent explicitly serves a different
        pack, so the equality above is not vacuous.
        """
        _seed_corpus(registry)
        token, _ = _seed(registry, [SCOPE_READ])
        unscoped, _ = _pack(client, registry, token)
        scoped, _ = _pack(client, registry, token, domain="platform")
        assert scoped != unscoped
        served = {item["item_id"] for item in scoped["items"]}
        assert "doc-gamma-deploy" not in served
