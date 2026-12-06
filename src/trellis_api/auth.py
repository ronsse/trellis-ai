"""Scoped API-key authentication for the Trellis REST API.

Three modes via ``TRELLIS_AUTH_MODE``:

* ``off`` — every request passes with all scopes (dev / CI).
* ``optional`` — requests without a credential pass with all scopes
  (migration mode); requests *with* a credential must present a valid
  one or get 401.
* ``required`` — every request must present a valid credential.

When ``TRELLIS_AUTH_MODE`` is unset the mode is inferred for backwards
compatibility: ``required`` if the legacy ``TRELLIS_API_KEY`` shared
secret is set, else ``off``. An invalid value raises
:class:`~trellis.errors.ConfigError` — loud at startup via
:func:`warn_if_unauthenticated`, never silently downgraded.

Credentials are accepted on either header (``X-API-Key`` wins when
both are present)::

    X-API-Key: trellis_ak_<key_id>.<secret>
    Authorization: Bearer trellis_ak_<key_id>.<secret>

Two credential kinds are honoured:

* **Scoped keys** minted by ``trellis admin api-keys create`` and
  verified against the operational-plane :class:`ApiKeyStore`
  (sha256 of the secret half, constant-time compare).
* **Legacy shared secret** — a token exactly equal to
  ``TRELLIS_API_KEY`` is granted all scopes (``name="shared-secret"``)
  so existing deployments keep working while they migrate.

Per-router scope enforcement lives in :func:`require_scope`; the
router→scope map is wired in :mod:`trellis_api.app`. Health and
version probes (``/healthz``, ``/readyz``, ``/api/version``) stay
unauthenticated so orchestrator probes work without a key — but the
ops detail inside two of them (``/readyz``'s per-backend breakdown,
``/api/version``'s ``write_provenance``) is gated on
:func:`authenticate_optional` plus ``TRELLIS_OPS_DETAIL``.

401 responses are deliberately undifferentiated ("missing or invalid
API credentials") — the failure category (malformed / unknown /
revoked / mismatch) is logged server-side only, so callers cannot
probe which key ids exist.

:func:`check_bind_is_safe` is the fail-closed bind check (#189), run
from :func:`trellis_api.app.create_app` so every entry point is
covered — the CLI commands and the bare
``uvicorn trellis_api.app:create_app --factory`` invocation alike: a
non-loopback listener may only start in ``required`` mode, mirroring
the posture ``trellis.mcp.auth.resolve_http_settings`` already takes
for the MCP http transport. ``optional`` is refused here too — unlike
MCP, which has no such mode — because without a presented credential
it grants every scope exactly as ``off`` does.
"""

from __future__ import annotations

import ipaddress
import os
import secrets
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

import structlog
from fastapi import Depends, HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from trellis.auth import ALL_SCOPES, scopes_satisfy, verify_token
from trellis.errors import ConfigError

if TYPE_CHECKING:
    from trellis.stores.base.api_key import ApiKeyDefaults

logger = structlog.get_logger(__name__)

#: Legacy shared-secret env var. Reading the value at request time (not
#: import time) lets tests monkeypatch the secret without restarting.
API_KEY_ENV = "TRELLIS_API_KEY"

#: Auth-mode env var — ``off`` | ``optional`` | ``required``.
AUTH_MODE_ENV = "TRELLIS_AUTH_MODE"

AUTH_MODE_OFF = "off"
AUTH_MODE_OPTIONAL = "optional"
AUTH_MODE_REQUIRED = "required"
_VALID_MODES = frozenset({AUTH_MODE_OFF, AUTH_MODE_OPTIONAL, AUTH_MODE_REQUIRED})

#: Permit a non-loopback bind while auth is not ``required``. Unrecognised
#: values read as "not allowed" — the escape hatch fails closed, matching
#: ``trellis.mcp.auth.ALLOW_INSECURE_BIND_ENV``'s parsing.
ALLOW_INSECURE_BIND_ENV = "TRELLIS_API_ALLOW_INSECURE_BIND"

_TRUTHY = frozenset({"1", "true", "yes", "on"})

#: ``auto_error=False`` on both headers so the dependency can return
#: its own 401 with a structured body instead of FastAPI's default.
_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)
_AUTHORIZATION_HEADER = APIKeyHeader(name="Authorization", auto_error=False)

_BEARER_PREFIX = "bearer "


@dataclass(frozen=True)
class AuthContext:
    """Resolved per-request identity + grants.

    ``key_id`` / ``name`` are ``None`` for anonymous passthrough
    (modes ``off`` / ``optional`` without a credential); the legacy
    shared secret resolves to ``key_id=None, name="shared-secret"``.
    """

    key_id: str | None
    name: str | None
    scopes: frozenset[str]
    mode: str
    #: The stored key's defaults block; ``None`` for a key that set none and
    #: for every anonymous or shared-secret caller. Only trace writes read it.
    defaults: ApiKeyDefaults | None = None


def resolve_auth_mode() -> str:
    """Return the effective auth mode, raising loudly on a bad value.

    Unset / empty env var → backwards-compat inference: ``required``
    when the legacy ``TRELLIS_API_KEY`` is set, else ``off``.
    """
    raw = os.environ.get(AUTH_MODE_ENV)
    if raw is None or not raw.strip():
        return AUTH_MODE_REQUIRED if os.environ.get(API_KEY_ENV) else AUTH_MODE_OFF
    mode = raw.strip().lower()
    if mode not in _VALID_MODES:
        msg = (
            f"Invalid {AUTH_MODE_ENV}={raw!r}; expected one of"
            f" {sorted(_VALID_MODES)}. Refusing to guess an auth posture."
        )
        raise ConfigError(msg, setting=AUTH_MODE_ENV)
    return mode


def _is_loopback(host: str) -> bool:
    """Whether ``host`` names only the local machine.

    Duplicated from ``trellis.mcp.auth._is_loopback`` rather than
    imported: that module's own docstring states MCP is a peer surface,
    not a REST client, and nothing in it may import ``trellis_api`` — the
    reverse import would be the first crack in that boundary for ten
    lines of logic. ``""`` is deliberately NOT loopback: an empty bind
    host means ``INADDR_ANY`` (all interfaces), the most exposed bind, so
    the fail-closed check must treat it as routable.
    """
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        # A hostname we can't classify without resolving it. Treat as
        # routable — the fail-closed check should err toward refusing.
        return False


def check_bind_is_safe(host: str, port: int) -> None:
    """Refuse a non-loopback bind unless auth is ``required`` (#189).

    Called from :func:`trellis_api.app.create_app` — the one construction
    point every entry point funnels through, including ``trellis serve``
    / ``trellis admin serve`` (via ``trellis_api.app.main``) and the bare
    ``uvicorn trellis_api.app:create_app --factory`` invocation, which
    bypasses ``main`` entirely (there it checks ``TRELLIS_API_HOST``,
    since uvicorn's own ``--host`` flag never reaches ``create_app``). It
    reads the same :func:`resolve_auth_mode` request handling uses, so the
    check and the runtime can never disagree about the effective mode.

    ``off`` and ``optional`` are both refused on a non-loopback host:
    without a presented credential, ``optional`` grants every scope just
    as ``off`` does, so a migration-mode deployment is not a safe one to
    expose. The escape hatch is :data:`ALLOW_INSECURE_BIND_ENV` — set it
    when the listener is genuinely on a trusted interface (a sidecar
    proxy terminating auth, a private network with no other tenants).
    """
    mode = resolve_auth_mode()
    if mode == AUTH_MODE_REQUIRED or _is_loopback(host):
        return

    allowed = os.environ.get(ALLOW_INSECURE_BIND_ENV, "").strip().lower() in _TRUTHY
    if not allowed:
        msg = (
            f"Refusing to bind {host}:{port} with {AUTH_MODE_ENV}={mode} — that"
            " serves the whole memory system unauthenticated to the network."
            f" Set {AUTH_MODE_ENV}=required and mint a key with 'trellis admin"
            f" api-keys create', or set {ALLOW_INSECURE_BIND_ENV}=1 if the"
            " listener is genuinely on a trusted interface."
        )
        raise ConfigError(msg, setting=AUTH_MODE_ENV)

    logger.warning(
        "api_insecure_bind_allowed",
        host=host,
        port=port,
        mode=mode,
        override=ALLOW_INSECURE_BIND_ENV,
        message="REST API is listening off-loopback with permissive authentication.",
    )


def warn_if_unauthenticated() -> None:
    """Log a startup warning when the effective mode is permissive.

    Called from the FastAPI lifespan so the operator sees the warning
    in their normal boot logs. Also the startup chokepoint for an
    invalid ``TRELLIS_AUTH_MODE`` — :func:`resolve_auth_mode` raises
    here, crashing uvicorn before it accepts a request.
    """
    mode = resolve_auth_mode()
    if mode in (AUTH_MODE_OFF, AUTH_MODE_OPTIONAL):
        logger.warning(
            "api_auth_permissive",
            mode=mode,
            env_var=AUTH_MODE_ENV,
            message=(
                f"Effective auth mode is '{mode}': requests without "
                "credentials are accepted with full scopes. Set "
                f"{AUTH_MODE_ENV}=required (and mint keys with "
                "'trellis admin api-keys create') before exposing the "
                "API beyond loopback."
            ),
        )


def _extract_token(api_key: str | None, authorization: str | None) -> str | None:
    """Pick the presented token: ``X-API-Key`` wins over Bearer."""
    if api_key:
        return api_key
    if authorization and authorization.lower().startswith(_BEARER_PREFIX):
        return authorization[len(_BEARER_PREFIX) :].strip() or None
    return None


def _raise_401(reason: str) -> NoReturn:
    """Reject with an undifferentiated 401; log the real reason."""
    logger.warning("api_auth_rejected", reason=reason)
    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="missing or invalid API credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )


def authenticate(
    api_key: str | None = Security(_API_KEY_HEADER),
    authorization: str | None = Security(_AUTHORIZATION_HEADER),
) -> AuthContext:
    """FastAPI dependency: resolve the request's :class:`AuthContext`.

    Mode semantics:

    * ``off`` — skip all checks, grant all scopes.
    * ``optional`` — no credential → all scopes (migration mode);
      credential present but invalid → 401.
    * ``required`` — missing or invalid credential → 401.
    """
    mode = resolve_auth_mode()
    if mode == AUTH_MODE_OFF:
        return AuthContext(key_id=None, name=None, scopes=ALL_SCOPES, mode=mode)

    token = _extract_token(api_key, authorization)
    if token is None:
        if mode == AUTH_MODE_OPTIONAL:
            return AuthContext(key_id=None, name=None, scopes=ALL_SCOPES, mode=mode)
        _raise_401("missing_credential")

    # Legacy shared secret — exact match grants all scopes so existing
    # single-secret deployments keep working while they migrate.
    expected = os.environ.get(API_KEY_ENV)
    if expected and secrets.compare_digest(token, expected):
        return AuthContext(
            key_id=None, name="shared-secret", scopes=ALL_SCOPES, mode=mode
        )

    # Imported here (like the route modules do at call depth) to avoid
    # the module-level cycle: app.py imports this module at import time.
    from trellis_api.app import get_registry  # noqa: PLC0415

    record = verify_token(token, get_registry().operational.api_key_store)
    if record is None:
        # verify_token already logged the category (malformed / unknown
        # / revoked / mismatch); the response stays undifferentiated.
        _raise_401("invalid_credential")
    return AuthContext(
        key_id=record.key_id,
        name=record.name,
        scopes=frozenset(record.scopes),
        mode=mode,
        defaults=record.defaults,
    )


def authenticate_optional(
    api_key: str | None = Security(_API_KEY_HEADER),
    authorization: str | None = Security(_AUTHORIZATION_HEADER),
) -> AuthContext | None:
    """Like :func:`authenticate`, but a *missing* credential resolves to
    ``None`` instead of 401.

    For endpoints that are public-but-minimal and reveal extra detail to
    authenticated callers (``/readyz`` backend breakdown, gated
    ``/metrics``). Orchestrator probes send no credential and must keep
    working; callers that *present* a credential must present a valid
    one — an invalid token still raises 401, never silently downgraded
    to anonymous.

    Mode semantics follow :func:`authenticate`: in ``off`` every request
    resolves to a full-scope context, and in ``optional`` a request
    without a credential resolves to the anonymous full-scope context —
    only ``required`` mode produces ``None`` here.
    """
    mode = resolve_auth_mode()
    if mode == AUTH_MODE_REQUIRED and _extract_token(api_key, authorization) is None:
        return None
    return authenticate(api_key, authorization)


def require_scope(scope: str) -> Callable[..., AuthContext]:
    """Dependency factory: require ``scope`` (or ``admin``) on the caller.

    Raises :class:`ValueError` at wiring time for an unknown scope so a
    typo in the router map fails at import, not per-request.
    """
    if scope not in ALL_SCOPES:
        msg = f"Unknown scope {scope!r}; known scopes: {sorted(ALL_SCOPES)}"
        raise ValueError(msg)

    def _require(
        request: Request,
        ctx: AuthContext = Depends(authenticate),  # noqa: B008 — FastAPI DI idiom
    ) -> AuthContext:
        if not scopes_satisfy(ctx.scopes, scope):
            logger.warning(
                "api_auth_forbidden",
                required_scope=scope,
                key_id=ctx.key_id,
                key_name=ctx.name,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"credential lacks required scope '{scope}'",
            )
        # Who the access log (``trellis_api.access_log``) attributes this
        # request to. Only a real key has a ``key_id``; the shared secret, auth
        # ``off`` and an anonymous call leave it ``None`` and are not logged.
        request.state.access_key_id = ctx.key_id
        return ctx

    return _require
