"""FastAPI application for Trellis."""

from __future__ import annotations

import os
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from pathlib import Path

import structlog
from fastapi import Depends, FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import BaseHTTPMiddleware

from trellis.auth import SCOPE_ADMIN, SCOPE_INGEST, SCOPE_MUTATE, SCOPE_READ
from trellis.core.write_provenance import get_write_provenance
from trellis.errors import ConfigError, TrellisError
from trellis.stores.registry import StoreRegistry
from trellis_api.access_log import AccessLogMiddleware
from trellis_api.auth import check_bind_is_safe, require_scope, warn_if_unauthenticated
from trellis_api.middleware import (
    request_id_middleware,
    request_validation_error_handler,
    trellis_error_handler,
    unhandled_exception_handler,
)
from trellis_api.observability import install_observability

logger = structlog.get_logger(__name__)

#: Default bind address. Loopback-only by default so a fresh install
#: doesn't expose the unauthenticated API on the network. Container
#: deployments that need to listen on the pod IP set
#: ``TRELLIS_API_HOST=0.0.0.0`` (or pass ``--host``) explicitly.
#:
#: Defined here, above :func:`create_app`, because it is also that
#: function's default parameter value — a default is evaluated once at
#: function-definition time, so the name must already exist.
DEFAULT_HOST = os.environ.get("TRELLIS_API_HOST", "127.0.0.1")

API_PORT_ENV = "TRELLIS_API_PORT"
_FALLBACK_PORT = 8420


def resolve_api_port(port: int | None = None) -> int:
    """The port to bind: *port* if given, else ``TRELLIS_API_PORT``, else 8420.

    An empty variable counts as unset. A value that is not a port number
    raises :class:`~trellis.errors.ConfigError`, which the CLI boundary
    renders and exits ``EXIT_STORE`` on and :func:`console_main` does the
    same for. It was an ``int()`` at import, so one bad value took every
    ``trellis`` command down with a traceback, not only the ones that bind.
    """
    if port is not None:
        return port
    raw = os.environ.get(API_PORT_ENV, "").strip()
    if not raw:
        return _FALLBACK_PORT
    try:
        value = int(raw)
    except ValueError:
        value = -1
    if not 0 <= value <= 65535:  # noqa: PLR2004 -- the TCP port range
        msg = (
            f"{API_PORT_ENV}={raw!r} is not a port number (an integer from 0 to "
            f"65535). Set it to one, unset it for the default {_FALLBACK_PORT}, "
            "or pass --port."
        )
        raise ConfigError(msg, setting=API_PORT_ENV)
    return value


try:
    DEFAULT_PORT = resolve_api_port()
except ConfigError:
    # Importing this module must not fail on a bad value: ``DEFAULT_PORT`` is
    # only the default for ``create_app`` and the bind-info fallback. The
    # entry points that bind call ``resolve_api_port`` again and raise there.
    DEFAULT_PORT = _FALLBACK_PORT

_registry: StoreRegistry | None = None

#: The host/port this process actually bound, recorded by
#: :func:`create_app`. Both ``trellis serve --host``/``--port`` and
#: ``trellis admin serve --host``/``--port`` accept a bind address as a
#: CLI flag that never touches ``TRELLIS_API_HOST``/``TRELLIS_API_PORT``,
#: so re-deriving from the environment inside a route would read the
#: *default*, not the address uvicorn actually bound, whenever a flag was
#: used instead of the env var. Recording the value the caller passed in
#: is the only way the Runtime panel (``GET /api/v1/runtime``) can report
#: a bind address that is never wrong.
_bind_host: str = DEFAULT_HOST
_bind_port: int = DEFAULT_PORT


def get_registry() -> StoreRegistry:
    """Get the global StoreRegistry."""
    if _registry is None:
        msg = "StoreRegistry not initialized. Start the app with create_app()."
        raise RuntimeError(msg)
    return _registry


def get_bind_info() -> tuple[str, int]:
    """Return the ``(host, port)`` the running process actually bound.

    Set once per :func:`create_app` call; falls back to the env-derived
    defaults for any caller that builds the app directly (tests, the
    in-process testing shim) without going through ``main()`` or the
    ``trellis serve`` / ``trellis admin serve`` CLI commands.
    """
    return (_bind_host, _bind_port)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:  # noqa: ARG001
    """Initialize, validate, and tear down the StoreRegistry.

    Validation runs eagerly so misconfigurations (missing DSN, unset
    S3 bucket, plugin import failure) crash uvicorn before it accepts
    its first request, rather than 500ing the first call to a broken
    store. See ``StoreRegistry.validate`` for the contract.
    """
    global _registry  # noqa: PLW0603
    _registry = StoreRegistry.from_config_dir()
    _registry.validate()
    warn_if_unauthenticated()
    logger.info("api_stores_initialized")
    # Which build, applying which write semantics — the same stamp this
    # process puts on every event it emits. Logged once so an image that
    # has drifted from the host working tree is visible in the container
    # log without a request; also served by GET /api/version.
    logger.info("api_write_provenance", **get_write_provenance())
    yield
    _registry.close()
    _registry = None
    logger.info("api_stores_closed")


def register_exception_handlers(app: FastAPI) -> None:
    """Register the three handlers that shape an error response.

    Shared by :func:`create_app` and the in-process testing shim
    (:func:`trellis.testing.inmemory._build_app`), so a ``TrellisError`` or
    a request validation error answers the same status and body from both,
    except the shim's null ``request_id``. An untyped exception still raises
    into a shim test: Starlette re-raises it after sending the 500, and the
    shim's clients propagate it.
    """
    # Translate uncaught exceptions into a structured 500 envelope so
    # responses don't leak internal types or stack frames.
    app.add_exception_handler(Exception, unhandled_exception_handler)

    # In front of it for the typed hierarchy: those exceptions were
    # written for an operator and the catch-all discarded every word of
    # them, answering ``500 internal_error`` for a damaged config file
    # that names its own recovery command (#459). Registered on the base
    # class — Starlette resolves a handler by walking the exception's
    # MRO, so one registration covers every subclass and a new one is
    # covered the day it is added, rather than the day someone remembers
    # a roster (#443).
    app.add_exception_handler(TrellisError, trellis_error_handler)

    # Over FastAPI's default 422 handler, which raises on an error echoing
    # ``NaN`` or ``Infinity`` from the body, so the catch-all answers 500.
    # Every finite 422 is unchanged.
    app.add_exception_handler(RequestValidationError, request_validation_error_handler)


_STATIC_DIR = Path(__file__).parent / "static"

#: ``true`` (default) — mount the static UI at /ui and redirect / to it.
#: ``false`` — don't mount /ui; / redirects to /api/version instead.
#: Anything else refuses to start.
UI_ENABLED_ENV = "TRELLIS_UI_ENABLED"


def resolve_ui_enabled() -> bool:
    """Return whether the static UI should be mounted, loud on a bad value.

    Unset / empty env var → ``True`` (back-compat). Only ``true`` /
    ``false`` (case-insensitive) are accepted — anything else raises
    :class:`~trellis.errors.ConfigError` so a typo crashes
    ``create_app`` at startup instead of silently picking a posture.
    """
    raw = os.environ.get(UI_ENABLED_ENV)
    if raw is None or not raw.strip():
        return True
    value = raw.strip().lower()
    if value == "true":
        return True
    if value == "false":
        return False
    msg = (
        f"Invalid {UI_ENABLED_ENV}={raw!r}; expected 'true' or 'false'."
        " Refusing to guess whether to expose the UI."
    )
    raise ConfigError(msg, setting=UI_ENABLED_ENV)


def create_app(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> FastAPI:
    """Create and configure the FastAPI application.

    ``host``/``port`` default to the env-derived values but are meant to
    be passed explicitly by a caller that resolved them some other way
    (a CLI ``--host``/``--port`` flag) — see :func:`get_bind_info`, which
    the Runtime panel route reads instead of re-deriving from the
    environment.

    Runs :func:`~trellis_api.auth.check_bind_is_safe` first, before
    anything else — including before the previous ``global`` bookkeeping
    below, so a refused bind leaves no trace of having started. This is
    the construction point every entry point funnels through: ``trellis
    serve`` / ``trellis admin serve`` (via :func:`main`), and also the
    bare ``uvicorn trellis_api.app:create_app --factory`` invocation,
    which bypasses :func:`main` — and therefore the check that used to
    live only there — entirely (#189 follow-up). Under ``--factory`` the
    check sees the defaults (``TRELLIS_API_HOST``), not uvicorn's own
    ``--host`` flag, which never reaches this function: set
    ``TRELLIS_API_HOST`` to the address uvicorn binds.
    """
    check_bind_is_safe(host, port)

    global _bind_host, _bind_port
    _bind_host, _bind_port = host, port

    from trellis_api.routes import (  # noqa: PLC0415
        access_log,
        admin,
        analyze,
        api_keys,
        classify_rules,
        curate,
        explore,
        extract,
        health,
        ingest,
        mutations,
        observations,
        policies,
        retrieve,
        settings,
        version,
    )

    # Exposure toggles — resolved/validated here so a bad value crashes
    # startup loudly. TRELLIS_OPS_DETAIL is re-read per request inside
    # /readyz; this call is purely the startup validation chokepoint.
    ui_enabled = resolve_ui_enabled()
    health.resolve_ops_detail()

    app = FastAPI(
        title="Trellis API",
        description="Structured memory and learning for AI agents",
        version="0.2.0",
        lifespan=lifespan,
    )

    # Request-ID correlation — runs before everything so health,
    # version, and /api/v1 routes all log with the same request_id.
    app.add_middleware(BaseHTTPMiddleware, dispatch=request_id_middleware)

    # Per-key access log: one ``access.key_read`` row per authenticated read
    # by a real key. Advisory, wrapped whole -- see ``trellis_api.access_log``.
    app.add_middleware(AccessLogMiddleware)

    # The structured-500 / TrellisError / non-finite-422 handlers — shared
    # with the in-process testing shim, see register_exception_handlers.
    register_exception_handlers(app)

    # OpenTelemetry + Prometheus — no-op when the ``observability``
    # extra isn't installed or ``TRELLIS_DISABLE_OBSERVABILITY`` is set.
    # The /metrics endpoint mounted by the Prometheus instrumentator is
    # unauthenticated by default for orchestrator scrape jobs; set
    # TRELLIS_METRICS_PUBLIC=false to require a credential.
    install_observability(app)

    # Root redirect targets the UI when it's mounted, the version
    # handshake otherwise — never a dangling /ui/ that 404s.
    root_target = "/ui/" if ui_enabled else "/api/version"

    @app.get("/", include_in_schema=False)
    async def root_redirect() -> RedirectResponse:
        return RedirectResponse(url=root_target, status_code=307)

    # Version handshake — unversioned, mounted at /api/version (no prefix).
    # Deliberately outside /api/v1 because it describes which major is running.
    # Stays unauthenticated so clients can probe compatibility before
    # they have a key.
    app.include_router(version.router, tags=["version"])

    # Liveness/readiness probes — unversioned, deployment plumbing. Must
    # stay unauthenticated so orchestrator probes (k8s, ALB, etc.) work
    # without holding the API secret.
    app.include_router(health.router, tags=["health"])

    # Every ``/api/v1`` router requires one scope, enforced by
    # ``require_scope`` per the effective ``TRELLIS_AUTH_MODE`` (off /
    # optional / required — see ``trellis_api.auth``). The map:
    #
    #   retrieve                     -> read
    #   explore                      -> read, plus admin on the pack-
    #                                   telemetry routes (events, packs
    #                                   detail/list; route-level deps in
    #                                   routes/explore.py) — documents and
    #                                   graph history stay read
    #   analyze                      -> admin (every route replays other
    #                                   callers' pack telemetry)
    #   ingest                       -> ingest
    #   curate / extract             -> mutate
    #   mutations                    -> mutate, plus admin per command for
    #                                   any operation outside
    #                                   NON_DESTRUCTIVE_OPERATIONS (route-level
    #                                   check in routes/mutations.py)
    #   admin                        -> admin
    #   observations                 -> read, plus mutate on its two
    #                                   POST endpoints (route-level deps
    #                                   in routes/observations.py)
    #   policies                     -> read, plus admin on POST/DELETE
    #                                   (route-level deps in
    #                                   routes/policies.py)
    #   settings                     -> admin (both GET and PUT/POST)
    #   api_keys                     -> admin (list, mint, revoke)
    #   access-log                   -> admin
    #   classify_rules               -> read on GET /classify/rules, plus
    #                                   admin on the candidate list and
    #                                   mine/apply/revoke/dismiss
    #                                   (route-level deps in
    #                                   routes/classify_rules.py)
    #
    # ``admin`` implies every other scope; the legacy ``TRELLIS_API_KEY``
    # shared secret is granted all scopes for backwards compatibility.
    read_auth = [Depends(require_scope(SCOPE_READ))]
    ingest_auth = [Depends(require_scope(SCOPE_INGEST))]
    mutate_auth = [Depends(require_scope(SCOPE_MUTATE))]
    admin_auth = [Depends(require_scope(SCOPE_ADMIN))]
    app.include_router(
        admin.router, prefix="/api/v1", tags=["admin"], dependencies=admin_auth
    )
    app.include_router(
        settings.router, prefix="/api/v1", tags=["settings"], dependencies=admin_auth
    )
    app.include_router(
        api_keys.router, prefix="/api/v1", tags=["api-keys"], dependencies=admin_auth
    )
    app.include_router(
        access_log.router,
        prefix="/api/v1",
        tags=["access-log"],
        dependencies=admin_auth,
    )
    app.include_router(
        ingest.router, prefix="/api/v1", tags=["ingest"], dependencies=ingest_auth
    )
    app.include_router(
        retrieve.router, prefix="/api/v1", tags=["retrieve"], dependencies=read_auth
    )
    app.include_router(
        explore.router, prefix="/api/v1", tags=["explore"], dependencies=read_auth
    )
    app.include_router(
        analyze.router, prefix="/api/v1", tags=["analyze"], dependencies=admin_auth
    )
    app.include_router(
        curate.router, prefix="/api/v1", tags=["curate"], dependencies=mutate_auth
    )
    app.include_router(
        mutations.router,
        prefix="/api/v1",
        tags=["mutations"],
        dependencies=mutate_auth,
    )
    app.include_router(
        policies.router, prefix="/api/v1", tags=["policies"], dependencies=read_auth
    )
    app.include_router(
        extract.router, prefix="/api/v1", tags=["extract"], dependencies=mutate_auth
    )
    app.include_router(
        observations.router,
        prefix="/api/v1",
        tags=["observations"],
        dependencies=read_auth,
    )
    app.include_router(
        classify_rules.router,
        prefix="/api/v1",
        tags=["classify"],
        dependencies=read_auth,
    )

    # Static UI at /ui — the page itself is unauthenticated; the UI
    # calls /api/v1 routes which ARE gated, and the page stores its key
    # in localStorage and sends it as X-API-Key on every fetch.
    # Deployments that don't want the page served at all set
    # TRELLIS_UI_ENABLED=false (no mount, / redirects to /api/version).
    if ui_enabled and _STATIC_DIR.is_dir():
        app.mount("/ui", StaticFiles(directory=str(_STATIC_DIR), html=True), name="ui")

    return app


def main(
    host: str = DEFAULT_HOST,
    port: int | None = None,
    *,
    on_bind_ok: Callable[[], None] | None = None,
) -> None:
    """Run the API server.

    Host/port default to a container-friendly bind; a ``port`` of ``None``
    reads ``TRELLIS_API_PORT`` when called, so a bad value is a
    :class:`~trellis.errors.ConfigError` here and not an import failure.
    The ``trellis serve`` CLI subcommand is the preferred entrypoint — it exposes
    ``--host``/``--port``/``--config-dir`` flags and configures structured
    logging before the server starts. ``trellis admin serve`` delegates
    here too, so this is the sole place that calls ``uvicorn.run`` for
    the REST API (``tests/unit/test_rest_bind_rule.py``). The fail-closed
    bind check itself now runs inside :func:`create_app` (#189 follow-up),
    so it has already passed by the time ``app`` below exists.

    ``on_bind_ok``, if given, runs once :func:`create_app` returns — i.e.
    once the bind check has already passed — and before ``uvicorn.run``.
    ``trellis admin serve`` passes its "Starting Trellis API server..."
    message here instead of printing it before calling this function, so
    a refused bind stays silent instead of being announced first.
    """
    port = resolve_api_port(port)

    import uvicorn  # noqa: PLC0415

    from trellis.logging import uvicorn_log_config  # noqa: PLC0415
    from trellis_api.logging import configure_logging  # noqa: PLC0415

    configure_logging()
    app = create_app(host=host, port=port)
    # The lifespan builds this registry once uvicorn is running, where a
    # config error that raises there is a traceback and uvicorn's own exit 3.
    # Parsing the config here, as the lifespan will, lets the typed error
    # reach the callers below (the CLI boundary, ``console_main``) as exit 5.
    # It parses config.yaml only; ``validate`` still runs in the lifespan.
    StoreRegistry.from_config_dir()
    if on_bind_ok is not None:
        on_bind_ok()
    # uvicorn applies ``log_config`` with ``dictConfig`` once it starts,
    # after ``configure_logging``, so its loggers keep their own handlers and
    # format. This is uvicorn's default config plus the filter that withholds
    # a ``StoreDriverError``'s driver text from their tracebacks (#1384).
    uvicorn.run(app, host=host, port=port, log_config=uvicorn_log_config())


def console_main() -> None:
    """Console-script entry point for the standalone ``trellis-api`` binary.

    :func:`main` is also called directly by ``trellis serve`` and
    ``trellis admin serve``, which depend on a :class:`TrellisError` (a
    refused bind, #189, included) propagating out of it uncaught so
    ``trellis_cli``'s own Typer boundary can render and exit it
    consistently with every other CLI command. The bare ``trellis-api``
    script has no such boundary — nothing calls it through Typer — so
    without this wrapper the same refusal surfaced as a raw Python
    traceback instead. This catches the same ``TrellisError`` family the
    CLI boundary does, prints one line to stderr, and exits with the same
    code that boundary would have used
    (:func:`trellis_cli.exit_codes.exit_code_for`; ``EXIT_STORE`` for a
    ``ConfigError``) instead of letting the traceback escape.
    """
    import sys  # noqa: PLC0415

    from trellis.logging import install_crash_withholding  # noqa: PLC0415

    # An untyped crash below a StoreDriverError prints its traceback with the
    # driver's text withheld (#1387).
    install_crash_withholding()
    try:
        main()
    except TrellisError as exc:
        from trellis_cli.exit_codes import exit_code_for  # noqa: PLC0415

        print(f"{exc.code} — {exc.message}", file=sys.stderr)
        raise SystemExit(exit_code_for(exc)) from None


if __name__ == "__main__":
    main()
