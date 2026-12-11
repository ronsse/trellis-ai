"""The REST failure boundary — typed errors keep their words (#459).

``unhandled_exception_handler`` answers ``500 {"code": "internal_error",
"message": "internal server error"}`` for *anything* uncaught, and that is
right for an untyped failure: a body that leaks internal types or schema
detail is worse than an opaque one. It was wrong for the typed hierarchy in
:mod:`trellis.errors`, whose messages are written for an operator — a
damaged ``policies.json`` names the file, the specific problem and the
recovery command, and every word of it was discarded on the way out.

Every assertion here fails against the pre-fix source, where the status was
``500`` and the body was the fixed two-field envelope.

The client is built by :func:`~trellis_api.app.create_app` rather than
assembled locally, so "the handler exists" and "the handler is wired" are
the same test. A handler written and never registered is the shape this
repo keeps producing (the Stage 2 gate that was injected but never
supplied).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import trellis_api.app as app_module
from trellis.core.error_sanitize import SUPPRESSED_MARKER
from trellis.errors import (
    BackendNotInstalledError,
    ConfigError,
    DegradedStoreWriteError,
    StoreError,
    TrellisError,
)
from trellis.stores.registry import StoreRegistry
from trellis_api.app import create_app
from trellis_api.middleware import CONFIG_ERROR_STATUS

#: A JSON object with no ``"policies"`` key — one of the three shapes #423
#: widened the strict reader to raise on.
DAMAGED_POLICY_FILE = '{"polices": []}'

TRACE_BODY = {"source": "agent", "intent": "probe", "steps": [], "context": {}}


@pytest.fixture
def stores_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The registry's store directory, relative to ``tmp_path``.

    The test runs from ``tmp_path``, so the body under test names only
    components chosen here. Built from an absolute ``tmp_path``, the
    message also carried pytest's basetemp, and a basetemp component of 40
    or more ``[A-Za-z0-9+_-]`` characters (a long worktree slug passed as
    ``--basetemp``) makes ``sanitize_error_message`` replace the whole
    message with its suppression marker, file name and all.
    """
    monkeypatch.chdir(tmp_path)
    # Exercise the sanitizer's exact long-token boundary (#523). The
    # leading component is there because #532's exemption for this run
    # needs a path separator in front of it.
    path = Path("site") / ("a" * 40) / "stores"
    path.mkdir(parents=True)
    return path


@pytest.fixture
def registry(stores_dir: Path):
    reg = StoreRegistry(stores_dir=stores_dir)
    app_module._registry = reg
    yield reg
    reg.close()
    app_module._registry = None


@pytest.fixture
def client(registry) -> TestClient:
    """The real app, so registration is under test alongside the handler.

    ``raise_server_exceptions=False`` so the 500 control case renders its
    envelope instead of re-raising through the test client — the point of
    that case is what a *caller* sees.
    """
    return TestClient(create_app(), raise_server_exceptions=False)


@pytest.fixture
def damaged_policy_file(stores_dir: Path) -> Path:
    path = stores_dir / "policies.json"
    path.write_text(DAMAGED_POLICY_FILE, encoding="utf-8")
    return path


class TestDamagedPolicyFileIsLegibleOverRest:
    def test_status_is_not_a_server_fault(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        """500 says Trellis broke. The operator's file is damaged.

        409 rather than 503 because a damaged config file does not repair
        itself, and rather than 500 because
        ``GET /api/v1/policies/{policy_id}`` already answers 409 for this
        very file — one fault, one status across the governed writes.

        The precedent is that single-item read, not the collection route:
        ``GET /api/v1/policies`` answers **200** with a
        ``store_degradation`` block, deliberately, because display
        degrades where enforcement fails closed. Pinned below so the
        precedent this rests on cannot drift unnoticed.
        """
        resp = client.post("/api/v1/traces", json=TRACE_BODY)

        assert resp.status_code == CONFIG_ERROR_STATUS
        assert resp.status_code == 409

    def test_body_names_the_file_the_problem_and_the_recovery(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        resp = client.post("/api/v1/traces", json=TRACE_BODY)
        body = resp.json()

        assert body["code"] == "config_error"
        assert body["code"] != "internal_error"
        assert str(damaged_policy_file) in body["message"]
        assert 'no "policies" key' in body["message"]
        assert "remove the file to run with no policies" in body["message"]
        # The exception's own ``setting`` hint, carried through rather than
        # re-derived: it is what tells a caller which file to name.
        assert body["setting"] == "policies.json"

    def test_the_envelope_keys_are_unchanged(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        """A client already branching on ``code`` needs no new shape."""
        body = client.post("/api/v1/traces", json=TRACE_BODY).json()

        assert {"code", "message", "request_id"} <= set(body)

    def test_every_governed_write_route_answers_the_same_way(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        """The fault is the deployment's, not one route's.

        Three routes that each build their own executor; the handler is on
        the app, so they cannot drift apart the way the CLI's per-command
        renderings did.
        """
        responses = [
            client.post("/api/v1/traces", json=TRACE_BODY),
            client.post(
                "/api/v1/commands/batch",
                json={
                    "commands": [
                        {"operation": "trace.ingest", "args": {"trace": TRACE_BODY}}
                    ],
                    "strategy": "sequential",
                },
            ),
            client.post(
                "/api/v1/feedback",
                json={"target_id": "trace_1", "rating": 0.9},
            ),
        ]

        for resp in responses:
            assert resp.status_code == CONFIG_ERROR_STATUS, resp.request.url
            assert resp.json()["code"] == "config_error", resp.request.url

    def test_the_precedent_this_status_rests_on_is_the_single_item_read(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        """Naming the wrong route would make the 409 argument unfalsifiable.

        The collection route reads through the *lenient* ``PolicyStore``
        and serves 200; the single-item route escalates a miss it cannot
        vouch for to 409. Only the second is the precedent, and this is
        what fails if either moves.
        """
        assert client.get("/api/v1/policies").status_code == 200
        assert client.get("/api/v1/policies/nope").status_code == 409

    def test_a_healthy_deployment_is_untouched(self, client: TestClient) -> None:
        """No policy file means no policies means an empty, transparent gate.

        The boundary must not turn the shipped default into a failure — the
        whole posture rests on "no file" being indistinguishable from the
        no-gate world.
        """
        resp = client.post("/api/v1/traces", json=TRACE_BODY)

        assert resp.status_code == 200


class TestTheOtherConfigErrorTheSweepFound:
    """A read route, a different raiser, no policy file in sight.

    The gate was not the only ``ConfigError`` reaching the boundary.
    ``build_strategies`` used to resolve the embedder through
    ``getattr(registry, "embedding_fn", None)``, and ``getattr`` with a
    default does not suppress an exception raised *inside* the property —
    so a configured-but-uninstalled provider answered ``500
    internal_error`` on the pack routes, for a fault whose fix is the one
    ``pip install`` line the exception already carries.

    **Superseded by Q5-A.** ``build_strategies`` now catches that
    raise itself and reports it through ``PackBuilder.embedder_resolve_
    failure`` instead of letting it propagate — keyword and graph still
    run, and the response is a *degraded* 200 pack, not a 409. The
    ``CONFIG_ERROR_STATUS`` registration below this class is unchanged
    and still answers 409 for a ``ConfigError`` that reaches the boundary
    from anywhere else (e.g. the policy-gate tests above); this one
    exception, from this one property, on this one route family, simply
    no longer reaches it. ``backend_not_installed``'s install-command
    message is asserted via :mod:`trellis_wire.axes`'s
    ``format_embedder_failed_note`` instead — see
    ``tests/unit/retrieve/test_builder_factory.py`` and
    ``tests/unit/wire/test_axes.py``.
    """

    @pytest.mark.parametrize(
        ("endpoint", "request_body"),
        [
            ("/api/v1/packs", {"intent": "anything"}),
            (
                "/api/v1/packs/sectioned",
                {"intent": "anything", "sections": [{"name": "all"}]},
            ),
        ],
        ids=["flat", "sectioned"],
    )
    def test_an_uninstalled_backend_degrades_the_pack_instead_of_raising(
        self,
        client: TestClient,
        monkeypatch: pytest.MonkeyPatch,
        endpoint: str,
        request_body: dict[str, object],
    ) -> None:
        def _boom(_self: object) -> None:
            raise BackendNotInstalledError(backend_name="openai", extra="llm-openai")

        monkeypatch.setattr(StoreRegistry, "embedding_fn", property(_boom))
        resp = client.post(endpoint, json=request_body)
        body = resp.json()

        assert resp.status_code == 200
        axes = body["axes"]
        assert axes["semantic"] == "embedder_failed"
        assert axes["embedder_error_type"] == "BackendNotInstalledError"
        assert axes["embedder_setting"] == "backend.openai"
        assert "keyword" in axes["ran"]
        assert "graph" in axes["ran"]


class TestTheCatchAllKeepsWhatItShouldHave:
    def test_an_untyped_exception_is_still_an_opaque_500(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A ``RuntimeError`` leaking a message would be #206's defect.

        The narrowing is deliberate: the typed family was *written* for an
        operator, an arbitrary exception was not, and the sparse body stays
        the right answer for the second.
        """

        def _boom(*_args: object, **_kwargs: object) -> None:
            msg = "internal detail that must not ship"
            raise RuntimeError(msg)

        monkeypatch.setattr("trellis_api.routes.ingest.build_curate_executor", _boom)
        resp = client.post("/api/v1/traces", json=TRACE_BODY)

        assert resp.status_code == 500
        assert resp.json()["code"] == "internal_error"
        assert "internal detail" not in resp.text

    def test_a_non_config_trellis_error_keeps_500_but_gains_a_body(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Legibility and status are separate decisions, and only one moved.

        A ``StoreError`` from a backend that fell over really is a server
        fault, so 500 is honest — what was not honest was answering
        ``internal_error`` for an exception carrying a stable code and a
        written message.
        """

        def _boom(*_args: object, **_kwargs: object) -> None:
            msg = "sqlite database is locked"
            raise StoreError(msg, store="document")

        monkeypatch.setattr("trellis_api.routes.ingest.build_curate_executor", _boom)
        resp = client.post("/api/v1/traces", json=TRACE_BODY)
        body = resp.json()

        assert resp.status_code == 500
        assert body["code"] == "store_error"
        assert body["message"] == "sqlite database is locked"
        assert body["store"] == "document"

    def test_the_context_fields_are_leak_guarded_as_well(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The guard has to cover every key built from exception content.

        ``path`` and ``recovery`` are derived from a resolved filesystem
        path, so sanitizing only ``message`` put the suppressed text back
        into the same response body under a sibling key.
        """
        leaky = "/srv/deploy/token=s3cr3tvalue/policies.json"

        def _boom(*_args: object, **_kwargs: object) -> None:
            msg = "refused"
            raise DegradedStoreWriteError(
                msg,
                store="policy",
                path=leaky,
                recovery=f"mv {leaky} {leaky}.bak",
            )

        monkeypatch.setattr("trellis_api.routes.ingest.build_curate_executor", _boom)
        resp = client.post("/api/v1/traces", json=TRACE_BODY)

        assert "s3cr3tvalue" not in resp.text
        assert resp.json()["path"] == SUPPRESSED_MARKER

    def test_a_clean_context_field_still_reaches_the_caller(
        self, client: TestClient, damaged_policy_file: Path
    ) -> None:
        """The guard must not cost the legibility the change buys."""
        body = client.post("/api/v1/traces", json=TRACE_BODY).json()

        assert body["setting"] == "policies.json"
        assert str(damaged_policy_file) in body["message"]

    def test_the_message_is_leak_guarded(
        self, client: TestClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#206's guard is what makes handling the whole family safe.

        A driver-raised ``StoreError`` routinely echoes the DSN it failed
        to reach. Widening the boundary without the sanitizer would have
        widened the leak surface with it.
        """

        def _boom(*_args: object, **_kwargs: object) -> None:
            msg = "could not connect to postgresql://trellis:hunter2@db:5432/trellis"
            raise StoreError(msg)

        monkeypatch.setattr("trellis_api.routes.ingest.build_curate_executor", _boom)
        resp = client.post("/api/v1/traces", json=TRACE_BODY)

        assert resp.status_code == 500
        assert "hunter2" not in resp.text
        assert "suppressed" in resp.json()["message"]


class TestHandlerRegistration:
    def test_create_app_registers_the_typed_handler(self) -> None:
        """The half that cannot be observed from a response body.

        Starlette resolves a handler by walking the exception's MRO, so
        registering the *base* class is what makes a subclass added later
        legible without an edit here — pinning the base rather than
        ``ConfigError`` is the assertion that keeps that true.
        """
        handlers = create_app().exception_handlers

        assert TrellisError in handlers
        assert ConfigError not in handlers
        assert Exception in handlers


class TestAStoreDriverErrorAnswersByWhetherRetryingHelps:
    """A Postgres store's wrapped driver error answers 503 or 409 (#1364).

    ``retryable`` picks the status class, because that is what an HTTP
    client retries on: the SDK raises ``TrellisServerError`` (retry) for a
    5xx and ``TrellisClientError`` (do not retry) for a 4xx. The driver's
    message quotes an obviously fake DSN; the body carries the class name
    and ``retryable``, never that text. Every other ``StoreError`` keeps 500
    (the case above).
    """

    @pytest.mark.parametrize(
        ("driver_class", "retryable", "status", "sdk_error"),
        [
            ("OperationalError", True, 503, "TrellisServerError"),
            ("ProgrammingError", False, 409, "TrellisClientError"),
        ],
    )
    def test_a_document_read(
        self,
        client: TestClient,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        driver_class: str,
        retryable: bool,
        status: int,
        sdk_error: str,
    ) -> None:
        psycopg = pytest.importorskip("psycopg")
        pytest.importorskip("psycopg_pool")
        from tests.armed_pg_pool import LEAKS, ArmedPool, driver_error
        from trellis.stores.postgres.document import PostgresDocumentStore
        from trellis_api.middleware import (
            STORE_DRIVER_ERROR_STATUS,
            STORE_DRIVER_RETRYABLE_STATUS,
        )
        from trellis_sdk import exceptions as sdk_exceptions
        from trellis_sdk._http import raise_for_status

        pool = ArmedPool()
        pg = PostgresDocumentStore("postgresql://unused", pool=pool)
        pool.error = driver_error(getattr(psycopg, driver_class))
        docs = registry.knowledge.document_store
        docs.put("doc-syn-1", "synthetic text", {})
        monkeypatch.setattr(docs, "get", pg.get)

        path = "/api/v1/documents/doc-syn-1"
        resp = client.get(path)
        body = resp.json()

        assert (STORE_DRIVER_RETRYABLE_STATUS, STORE_DRIVER_ERROR_STATUS) == (503, 409)
        assert resp.status_code == status
        assert body["code"] == "store_error"
        assert body["message"] == f"Document store get failed: {driver_class}"
        assert body["store"] == "document"
        assert body["error_class"] == driver_class
        assert body["retryable"] is retryable
        for leak in LEAKS:
            assert leak not in resp.text
        # The SDK reads the status class the same way ``retryable`` reads.
        with pytest.raises(sdk_exceptions.TrellisHttpError) as caught:
            raise_for_status(resp, request_path=path)
        assert type(caught.value) is getattr(sdk_exceptions, sdk_error)
        assert isinstance(caught.value.body, dict)
        assert caught.value.body["retryable"] is retryable
