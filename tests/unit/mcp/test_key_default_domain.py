"""MCP: a key's default domain fills trace writes and nothing else (D-6).

The verifier carries the key's defaults on the access token's claims;
``current_key_defaults`` reads them back for an authenticated HTTP call and
answers ``None`` on stdio and with enforcement off. ``save_experience`` and
``execute_mutation(trace.ingest)`` fill an omitted ``context.domain``;
``get_context`` ignores the default (D-5).
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import Any

import pytest
from fastmcp.server.auth import AccessToken
from fastmcp.server.context import reset_transport, set_transport
from mcp.server.auth.middleware.auth_context import AuthenticatedUser, auth_context_var

import trellis.auth.trace_defaults as trace_defaults_module
import trellis.mcp.auth as auth_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.auth import SCOPE_INGEST, SCOPE_MUTATE, SCOPE_READ, generate_api_key
from trellis.auth.trace_defaults import (
    DOMAIN_SOURCE_API_KEY_DEFAULT,
    DOMAIN_SOURCE_KEY,
)
from trellis.mcp.auth import DEFAULTS_CLAIM, TrellisApiKeyVerifier, current_key_defaults
from trellis.mcp.server import execute_mutation as _execute_mutation
from trellis.mcp.server import get_context as _get_context
from trellis.mcp.server import save_experience as _save_experience
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.stores.base.api_key import ApiKeyDefaults
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

execute_mutation = unwrap_tool(_execute_mutation)
get_context = unwrap_tool(_get_context)
save_experience = unwrap_tool(_save_experience)

_SCOPES = [SCOPE_READ, SCOPE_INGEST, SCOPE_MUTATE]


@contextlib.contextmanager
def _as_http(
    claims: dict[str, Any] | None, *, transport: str = "streamable-http"
) -> Iterator[None]:
    """An authenticated call on ``transport`` whose token carries ``claims``."""
    transport_token = set_transport(transport)  # type: ignore[arg-type]
    access_token = AccessToken(
        token="opaque",  # noqa: S106 — placeholder, never read
        client_id="key-id",
        scopes=_SCOPES,
        expires_at=None,
        claims=claims or {},
    )
    auth_token = auth_context_var.set(AuthenticatedUser(access_token))
    try:
        yield
    finally:
        reset_transport(transport_token)
        auth_context_var.reset(auth_token)


_PLATFORM = {DEFAULTS_CLAIM: {"domain": "platform"}}


class TestCurrentKeyDefaults:
    def test_an_authenticated_http_call_reads_the_claim(self) -> None:
        with _as_http(_PLATFORM):
            assert current_key_defaults() == ApiKeyDefaults(domain="platform")

    def test_no_claim_is_no_defaults(self) -> None:
        with _as_http(None):
            assert current_key_defaults() is None

    def test_stdio_is_no_defaults(self) -> None:
        with _as_http(_PLATFORM, transport="stdio"):
            assert current_key_defaults() is None

    def test_enforcement_off_is_no_defaults(self) -> None:
        auth_mod.set_auth_enforced(enforced=False)
        with _as_http(_PLATFORM):
            assert current_key_defaults() is None

    def test_a_failing_token_read_is_no_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import fastmcp.server.dependencies as deps

        def _boom() -> Any:
            raise RuntimeError

        monkeypatch.setattr(deps, "get_access_token", _boom)
        with _as_http(_PLATFORM):
            assert current_key_defaults() is None

    @pytest.mark.parametrize(
        "claim", ["platform", {"domain": "x", "agent_id": "unknown-field"}]
    )
    def test_an_unreadable_claim_is_no_defaults(self, claim: Any) -> None:
        with _as_http({DEFAULTS_CLAIM: claim}):
            assert current_key_defaults() is None


class TestVerifierClaims:
    async def test_a_key_with_a_default_carries_it(
        self, temp_registry: StoreRegistry
    ) -> None:
        token, record = generate_api_key("w", [SCOPE_INGEST])
        record = record.model_copy(
            update={"defaults": ApiKeyDefaults(domain="platform")}
        )
        temp_registry.operational.api_key_store.create(record)
        verifier = TrellisApiKeyVerifier(
            lambda: temp_registry.operational.api_key_store
        )
        access = await verifier.verify_token(token)
        assert access is not None
        assert access.claims == {DEFAULTS_CLAIM: {"domain": "platform"}}

    async def test_a_key_without_one_carries_no_claim(
        self, temp_registry: StoreRegistry
    ) -> None:
        token, record = generate_api_key("w", [SCOPE_INGEST])
        temp_registry.operational.api_key_store.create(record)
        verifier = TrellisApiKeyVerifier(
            lambda: temp_registry.operational.api_key_store
        )
        access = await verifier.verify_token(token)
        assert access is not None
        assert access.claims == {}


_TRACE: dict[str, Any] = {
    "source": "agent",
    "intent": "exercise the key default domain",
    "context": {"agent_id": "test-agent"},
}


def _ingest(surface: str, trace: dict[str, Any]) -> str:
    if surface == "save_experience":
        # The id is the first token; a ``| domain ... is new here`` note may follow.
        return save_experience(json.dumps(trace)).split("Trace saved:")[1].split()[0]
    payload = json.loads(
        execute_mutation(operation="trace.ingest", args={"trace": trace})
    )
    assert payload["status"] == "success", payload
    return payload["created_id"]


@pytest.fixture(params=["save_experience", "execute_mutation"])
def surface(request: pytest.FixtureRequest) -> str:
    return request.param


def _stored(registry: StoreRegistry, trace_id: str) -> Any:
    trace = registry.operational.trace_store.get(trace_id)
    assert trace is not None
    return trace


class TestTraceWritesFill:
    @pytest.mark.parametrize("domain", [None, "", "   "])
    def test_an_omitted_domain_is_filled_and_recorded(
        self, surface: str, temp_registry: StoreRegistry, domain: str | None
    ) -> None:
        trace = dict(_TRACE)
        if domain is not None:
            trace["context"] = {**_TRACE["context"], "domain": domain}
        with _as_http(_PLATFORM):
            trace_id = _ingest(surface, trace)
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain == "platform"
        assert stored.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT

    def test_the_callers_domain_wins(
        self, surface: str, temp_registry: StoreRegistry
    ) -> None:
        trace = {**_TRACE, "context": {**_TRACE["context"], "domain": "data"}}
        with _as_http(_PLATFORM):
            trace_id = _ingest(surface, trace)
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain == "data"
        assert DOMAIN_SOURCE_KEY not in stored.metadata

    @pytest.mark.parametrize("transport", ["stdio", "streamable-http"])
    def test_stdio_and_auth_off_are_unaffected(
        self, surface: str, temp_registry: StoreRegistry, transport: str
    ) -> None:
        if transport == "streamable-http":
            auth_mod.set_auth_enforced(enforced=False)
        with _as_http(_PLATFORM, transport=transport):
            trace_id = _ingest(surface, _TRACE)
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain is None
        assert DOMAIN_SOURCE_KEY not in stored.metadata


class TestFillThenStamp:
    """The fill runs before ``stamp_domain_resolution`` on both MCP surfaces."""

    def test_the_stamp_records_the_filled_domain(
        self, surface: str, temp_registry: StoreRegistry
    ) -> None:
        with _as_http({DEFAULTS_CLAIM: {"domain": "payments-service"}}):
            trace_id = _ingest(surface, _TRACE)
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain == "payments-service"
        assert stored.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT
        resolution = stored.metadata[DOMAIN_RESOLUTION_KEY]
        assert resolution["raw"] == "payments-service"
        assert resolution["resolved"] == "payments-service"

    def test_a_failing_fill_does_not_fail_the_write(
        self,
        surface: str,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def _boom(*_a: Any, **_k: Any) -> Any:
            raise RuntimeError

        monkeypatch.setattr(trace_defaults_module, "_fill", _boom)
        with _as_http(_PLATFORM):
            trace_id = _ingest(surface, _TRACE)
        stored = _stored(temp_registry, trace_id)
        assert stored.context.domain is None
        assert DOMAIN_SOURCE_KEY not in stored.metadata


class TestSaveExperienceReply:
    def test_the_trace_id_stays_the_first_token_after_a_fill(
        self, temp_registry: StoreRegistry
    ) -> None:
        """A filled domain gets the 'new here' note too; the id still leads."""
        temp_registry.operational.trace_store.append(_trace_with_domain("payments-svc"))
        with _as_http({DEFAULTS_CLAIM: {"domain": "payments-service"}}):
            reply = save_experience(json.dumps(_TRACE))
        assert reply.startswith("Trace saved: ")
        trace_id = reply.split("Trace saved: ")[1].split()[0]
        # The agent is told which domain its trace got, and what it is close to.
        assert '| domain "payments-service" is new here' in reply
        assert "payments-svc" in reply
        assert _stored(temp_registry, trace_id).context.domain == "payments-service"


def _trace_with_domain(domain: str) -> Any:
    from trellis.schemas.trace import Trace

    return Trace.model_validate(
        {**_TRACE, "context": {**_TRACE["context"], "domain": domain}}
    )


# ---------------------------------------------------------------------------
# get_context ignores the default
# ---------------------------------------------------------------------------

_DOCS = {
    "doc-alpha-runbook": ("Alpha service deployment runbook steps.", "platform"),
    "doc-beta-notes": ("Beta service deployment runbook review notes.", "data"),
    "doc-gamma-deploy": ("Gamma billing deployment runbook contacts.", "finance"),
}
_INTENT = "deployment runbook"


def _seed_corpus(registry: StoreRegistry) -> None:
    for doc_id, (content, domain) in _DOCS.items():
        registry.knowledge.document_store.put(
            doc_id,
            content,
            {"domain": domain, "content_tags": {"domain": [domain]}},
        )


def _served(registry: StoreRegistry, claims: dict[str, Any] | None, **kw: Any) -> Any:
    before = {
        e.event_id
        for e in registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=100
        )
    }
    with _as_http(claims):
        get_context(intent=_INTENT, **kw)
    (event,) = [
        e
        for e in registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=100
        )
        if e.event_id not in before
    ]
    return (
        event.payload.get("domain"),
        [row["item_id"] for row in event.payload.get("injected_items", [])],
        [row.get("item_id") for row in event.payload.get("rejected_items", [])],
    )


class TestGetContextIgnoresTheDefault:
    def test_same_items_and_rejected_items_with_and_without_a_default(
        self, temp_registry: StoreRegistry
    ) -> None:
        _seed_corpus(temp_registry)
        without = _served(temp_registry, None)
        with_default = _served(temp_registry, _PLATFORM)
        assert without[1], "the scenario must serve something"
        assert with_default == without
        assert with_default[0] is None

    def test_the_comparison_can_see_a_domain(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Guard: an explicit domain changes the pack, so equality is not vacuous."""
        _seed_corpus(temp_registry)
        unscoped = _served(temp_registry, None)
        scoped = _served(temp_registry, None, domain="platform")
        assert scoped != unscoped
        assert "doc-gamma-deploy" not in scoped[1]
