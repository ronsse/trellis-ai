"""A psycopg error leaves the Postgres stores as a type-only ``StoreDriverError``.

The document, trace and event-log stores run against a stand-in pool, so no
database is needed: the schema DDL succeeds, then every statement (or every
``connection()``) raises the scripted driver error. Its message carries an
obviously fake DSN, which must not reach the wrapped error's text (#1364).
"""

from __future__ import annotations

import ast
import sqlite3
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

psycopg = pytest.importorskip("psycopg")
pytest.importorskip("psycopg_pool")

from tests.armed_pg_pool import (  # noqa: E402
    FAKE_DSN,
    LEAKS,
    ArmedPool,
    FailingConnectionPool,
    driver_error,
    patch_connection_pool,
)
from trellis.errors import StoreDriverError, StoreError  # noqa: E402
from trellis.schemas.trace import Trace, TraceContext  # noqa: E402
from trellis.stores.base.event_log import Event, EventType  # noqa: E402
from trellis.stores.driver_errors import is_retryable  # noqa: E402
from trellis.stores.postgres.api_key import PostgresApiKeyStore  # noqa: E402
from trellis.stores.postgres.document import PostgresDocumentStore  # noqa: E402
from trellis.stores.postgres.event_log import PostgresEventLog  # noqa: E402
from trellis.stores.postgres.graph import PostgresGraphStore  # noqa: E402
from trellis.stores.postgres.trace import PostgresTraceStore  # noqa: E402


def _trace() -> Trace:
    return Trace(
        source="human",
        intent="synthetic intent",
        steps=[],
        context=TraceContext(agent_id="agent-synthetic", domain="synthetic"),
    )


def _event() -> Event:
    return Event(
        event_type=EventType.ENTITY_CREATED,
        source="syn-source",
        entity_id="syn-entity-1",
    )


StoreCall = Callable[[Any], Any]

#: Every public read and write of the three stores, by the operation name
#: its error message carries.
CALLS: dict[str, tuple[type, str, dict[str, StoreCall]]] = {
    "document": (
        PostgresDocumentStore,
        "Document store",
        {
            "put": lambda s: s.put("doc-syn-1", "synthetic text", {}),
            "get": lambda s: s.get("doc-syn-1"),
            "delete": lambda s: s.delete("doc-syn-1"),
            "search": lambda s: s.search("synthetic"),
            "list_documents": lambda s: s.list_documents(),
            "count": lambda s: s.count(),
            "get_by_hash": lambda s: s.get_by_hash("0" * 64),
        },
    ),
    "trace": (
        PostgresTraceStore,
        "Trace store",
        {
            "append": lambda s: s.append(_trace()),
            "get": lambda s: s.get("trace-syn-1"),
            "query": lambda s: s.query(),
            "count": lambda s: s.count(),
            "count_by_domain": lambda s: s.count_by_domain(),
        },
    ),
    "event_log": (
        PostgresEventLog,
        "Event log",
        {
            "append": lambda s: s.append(_event()),
            "has_idempotency_key": lambda s: s.has_idempotency_key("syn-key-1"),
            "get_event": lambda s: s.get_event("evt-syn-1"),
            "get_events": lambda s: s.get_events(),
            "count": lambda s: s.count(),
        },
    ),
}

_CASES = [
    pytest.param(store, operation, id=f"{store}-{operation}")
    for store, (_, _, calls) in CALLS.items()
    for operation in calls
]

#: (driver class, retryable): the four DB-API classes that name a fault in
#: the statement, schema or data are not retryable; a subclass follows its
#: base; everything else is.
_ERRORS = [
    pytest.param(psycopg.OperationalError, True, id="OperationalError"),
    pytest.param(psycopg.InterfaceError, True, id="InterfaceError"),
    pytest.param(psycopg.errors.DeadlockDetected, True, id="DeadlockDetected"),
    pytest.param(psycopg.ProgrammingError, False, id="ProgrammingError"),
    pytest.param(psycopg.errors.UndefinedTable, False, id="UndefinedTable"),
    pytest.param(psycopg.IntegrityError, False, id="IntegrityError"),
    pytest.param(psycopg.DataError, False, id="DataError"),
    pytest.param(psycopg.NotSupportedError, False, id="NotSupportedError"),
]


def _armed_store(name: str) -> tuple[Any, ArmedPool]:
    cls, _, _ = CALLS[name]
    pool = ArmedPool()
    return cls("postgresql://unused", pool=pool), pool


def _assert_type_only(err: StoreDriverError) -> None:
    for leak in LEAKS:
        assert leak not in str(err)
        assert leak not in err.message
        assert leak not in err.error_class


@pytest.mark.parametrize(("store_name", "operation"), _CASES)
def test_every_public_method_raises_a_type_only_store_driver_error(
    store_name: str, operation: str
) -> None:
    store, pool = _armed_store(store_name)
    _, label, calls = CALLS[store_name]
    cause = driver_error(psycopg.OperationalError)
    pool.error = cause

    with pytest.raises(StoreDriverError) as caught:
        calls[operation](store)

    err = caught.value
    assert str(err) == f"{label} {operation} failed: OperationalError"
    assert err.store == store_name
    assert err.code == "STORE_ERROR"
    assert err.error_class == "OperationalError"
    assert err.retryable is True
    assert err.__cause__ is cause
    _assert_type_only(err)


@pytest.mark.parametrize(("error_cls", "retryable"), _ERRORS)
@pytest.mark.parametrize("store_name", list(CALLS))
def test_the_class_is_kept_and_retryable_follows_it(
    store_name: str, error_cls: type[Exception], retryable: bool
) -> None:
    store, pool = _armed_store(store_name)
    _, _, calls = CALLS[store_name]
    pool.error = driver_error(error_cls)
    first = next(iter(calls.values()))

    with pytest.raises(StoreDriverError) as caught:
        first(store)

    assert caught.value.error_class == error_cls.__name__
    assert caught.value.retryable is retryable
    assert type(caught.value.__cause__) is error_cls
    _assert_type_only(caught.value)


@pytest.mark.parametrize("store_name", list(CALLS))
def test_failing_to_get_a_connection_is_wrapped_too(store_name: str) -> None:
    """A ``PoolTimeout`` is raised on pool entry, outside ``_conn``'s body."""
    from psycopg_pool import PoolTimeout

    store, pool = _armed_store(store_name)
    _, _, calls = CALLS[store_name]
    pool.error = driver_error(PoolTimeout)
    pool.on_connect = True

    with pytest.raises(StoreDriverError) as caught:
        next(iter(calls.values()))(store)

    assert caught.value.error_class == "PoolTimeout"
    assert caught.value.retryable is True
    _assert_type_only(caught.value)


_CONSTRUCTION_ERRORS = [
    pytest.param("PoolTimeout", True, id="PoolTimeout"),
    pytest.param("OperationalError", True, id="OperationalError"),
    pytest.param("UndefinedTable", False, id="UndefinedTable"),
]


def _driver_class(name: str) -> type[Exception]:
    if name == "PoolTimeout":
        from psycopg_pool import PoolTimeout

        return PoolTimeout
    found = getattr(psycopg, name, None) or getattr(psycopg.errors, name)
    assert isinstance(found, type)
    return found


@pytest.mark.parametrize(("error_name", "retryable"), _CONSTRUCTION_ERRORS)
@pytest.mark.parametrize("stage", ["open", "wait", "schema"])
@pytest.mark.parametrize("store_name", list(CALLS))
def test_construction_raises_a_type_only_store_driver_error(
    monkeypatch: pytest.MonkeyPatch,
    store_name: str,
    stage: str,
    error_name: str,
    retryable: bool,
) -> None:
    """Opening the pool, waiting for it and creating the schema are wrapped.

    The registry builds a store on first use, so a database that is down
    fails here, inside whichever command first touched the store; a raw
    ``PoolTimeout`` would leave the CLI as a traceback with exit 1.
    """
    cls, label, _ = CALLS[store_name]
    cause = driver_error(_driver_class(error_name))
    fake_pool = FailingConnectionPool.arm(stage, cause)
    patch_connection_pool(monkeypatch, cls, fake_pool)

    with pytest.raises(StoreDriverError) as caught:
        cls("postgresql://unused")

    err = caught.value
    assert str(err) == f"{label} open failed: {error_name}"
    assert err.store == store_name
    assert err.error_class == error_name
    assert err.retryable is retryable
    assert err.__cause__ is cause
    _assert_type_only(err)
    # A pool opened before the failure is closed rather than leaked.
    assert [p.closed for p in fake_pool.instances] == (
        [] if stage == "open" else [True]
    )


def _vector_store_cls() -> type:
    pytest.importorskip("pgvector")
    from trellis.stores.pgvector.store import PgVectorStore

    return PgVectorStore


#: Every store built on ``PostgresStoreBase``: (class, ``store`` key, the
#: label its messages start with). The key is the registry's for that store.
_OPENED_STORES = [
    pytest.param(
        lambda: PostgresDocumentStore, "document", "Document store", id="document"
    ),
    pytest.param(lambda: PostgresTraceStore, "trace", "Trace store", id="trace"),
    pytest.param(lambda: PostgresEventLog, "event_log", "Event log", id="event_log"),
    pytest.param(lambda: PostgresGraphStore, "graph", "Graph store", id="graph"),
    pytest.param(lambda: PostgresApiKeyStore, "api_key", "API key store", id="api_key"),
    pytest.param(_vector_store_cls, "vector", "Vector store", id="vector"),
]


def _open_without_a_database(
    monkeypatch: pytest.MonkeyPatch, cls: type, fake_pool: type
) -> Any:
    """Build ``cls`` against ``fake_pool``; pgvector's extension setup skipped.

    ``PgVectorStore`` provisions its extension on a connection of its own
    before the pool opens, which is not what these tests cover.
    """
    patch_connection_pool(monkeypatch, cls, fake_pool)
    if cls.__name__ == "PgVectorStore":
        monkeypatch.setitem(
            cls.__init__.__globals__, "_provision_vector_extension", lambda dsn: None
        )
    return cls("postgresql://unused")


@pytest.mark.parametrize(("get_cls", "store_name", "label"), _OPENED_STORES)
def test_each_store_names_itself_when_it_fails_to_open(
    monkeypatch: pytest.MonkeyPatch,
    get_cls: Callable[[], type],
    store_name: str,
    label: str,
) -> None:
    """No store falls back to the base's generic ``postgres`` name."""
    cls = get_cls()
    cause = driver_error(psycopg.OperationalError)
    fake_pool = FailingConnectionPool.arm("wait", cause)

    with pytest.raises(StoreDriverError) as caught:
        _open_without_a_database(monkeypatch, cls, fake_pool)

    err = caught.value
    assert str(err) == f"{label} open failed: OperationalError"
    assert err.store == store_name
    assert err.__cause__ is cause
    _assert_type_only(err)


@pytest.mark.parametrize(
    "close_error",
    [
        pytest.param(lambda: driver_error(psycopg.OperationalError), id="driver"),
        pytest.param(lambda: RuntimeError(f"close of {FAKE_DSN} failed"), id="other"),
    ],
)
def test_a_failing_close_keeps_the_open_error_and_logs_only_its_type(
    monkeypatch: pytest.MonkeyPatch, close_error: Callable[[], Exception]
) -> None:
    """Closing the pool a failed open left behind must not replace its error.

    The close error's text can quote the DSN, so neither the raised error
    nor the warning about the failed close may carry it.
    """
    cause = driver_error(psycopg.OperationalError)
    fake_pool = FailingConnectionPool.arm("wait", cause)
    raised = close_error()

    def failing_close(self: Any) -> None:
        self.closed = True
        raise raised

    monkeypatch.setattr(fake_pool, "close", failing_close)

    with capture_logs() as logs, pytest.raises(StoreDriverError) as caught:
        _open_without_a_database(monkeypatch, PostgresDocumentStore, fake_pool)

    err = caught.value
    assert str(err) == "Document store open failed: OperationalError"
    assert err.__cause__ is cause
    _assert_type_only(err)
    assert [p.closed for p in fake_pool.instances] == [True]
    warnings = [
        entry
        for entry in logs
        if entry["event"] == "pg_pool_close_after_failed_open_failed"
    ]
    assert warnings == [
        {
            "event": "pg_pool_close_after_failed_open_failed",
            "log_level": "warning",
            "error_type": type(raised).__name__,
        }
    ]
    for leak in LEAKS:
        assert leak not in repr(logs)


@pytest.mark.parametrize("store_name", list(CALLS))
def test_schema_setup_on_a_supplied_pool_is_wrapped_and_the_pool_kept(
    store_name: str,
) -> None:
    """A caller's pool is the caller's to close, even when construction fails."""
    cls, label, _ = CALLS[store_name]
    pool = ArmedPool()
    pool.error = driver_error(psycopg.OperationalError)
    closed: list[bool] = []
    pool.close = lambda: closed.append(True)  # type: ignore[method-assign]

    with pytest.raises(StoreDriverError) as caught:
        cls("postgresql://unused", pool=pool)

    assert str(caught.value) == f"{label} open failed: OperationalError"
    assert caught.value.retryable is True
    _assert_type_only(caught.value)
    assert closed == []


def test_a_duplicate_trace_is_still_already_exists() -> None:
    """The append's own duplicate check runs inside the mapped connection."""
    store, pool = _armed_store("trace")
    pool.error = psycopg.errors.UniqueViolation("duplicate key")
    trace = _trace()

    with pytest.raises(StoreError) as caught:
        store.append(trace)

    assert type(caught.value) is StoreError
    assert str(caught.value) == f"Trace {trace.trace_id} already exists"


def test_an_error_that_is_not_the_driver_s_passes_through() -> None:
    store, pool = _armed_store("document")
    pool.error = RuntimeError("not a driver error")

    with pytest.raises(RuntimeError):
        store.get("doc-syn-1")


def test_sqlite_errors_classify_by_the_same_rule() -> None:
    """The helper reads the classes by name off whichever DB-API module."""
    assert is_retryable(sqlite3.OperationalError("locked"), sqlite3) is True
    assert is_retryable(sqlite3.IntegrityError("dup"), sqlite3) is False
    assert is_retryable(sqlite3.ProgrammingError("bad"), sqlite3) is False


_POSTGRES_DIR = (
    Path(__file__).resolve().parents[3] / "src" / "trellis" / "stores" / "postgres"
)


@pytest.mark.parametrize("module", ["document.py", "trace.py", "event_log.py"])
def test_only_schema_setup_takes_an_unmapped_connection(module: str) -> None:
    """A new method that calls ``self._conn()`` would leak the driver's error."""
    tree = ast.parse((_POSTGRES_DIR / module).read_text())
    unmapped = [
        func.name
        for func in ast.walk(tree)
        if isinstance(func, ast.FunctionDef)
        for node in ast.walk(func)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "_conn"
    ]
    assert unmapped == ["_init_schema"], unmapped
