"""Base class for Postgres store implementations."""

from __future__ import annotations

import os
from abc import abstractmethod
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import structlog
from psycopg_pool import ConnectionPool

from trellis.stores.driver_errors import driver_errors_as_store_errors

if TYPE_CHECKING:
    import psycopg


def _env_int(name: str, default: int) -> int:
    """Read a positive int from ``os.environ`` or return the default.

    Garbage / non-numeric / non-positive values fall back so a malformed
    env var can never produce a pool with min_size > max_size or zero
    capacity.
    """
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        return default
    return value if value > 0 else default


class PostgresStoreBase:
    """Common init pattern for all Postgres-backed stores.

    Each store owns a :class:`psycopg_pool.ConnectionPool` so concurrent
    request handlers (FastAPI thread-pool workers, multiple agent
    sessions) don't serialise through a single TCP connection. Pool
    sizing reads ``TRELLIS_PG_POOL_MIN_SIZE`` /
    ``TRELLIS_PG_POOL_MAX_SIZE`` from env so deployments can tune
    without code changes; the defaults (2 / 20) are sized for a single
    uvicorn worker handling moderate agent traffic on AuraDB-Free-class
    Postgres.

    Callers acquire a connection via the :meth:`_conn` context manager
    rather than reaching into ``self._pool`` directly — the helper
    handles commit-on-success and rollback-on-exception so the dozens
    of call sites in subclasses don't have to.
    """

    DEFAULT_POOL_MIN_SIZE: int = 2
    DEFAULT_POOL_MAX_SIZE: int = 20
    # Bump per-subclass when a schema migration ships. Read by
    # ``StoreRegistry`` for the substrate-fingerprint check (Logic Gap 4.5).
    SCHEMA_VERSION: str = "1"
    # The ``store`` a wrapped driver error names (:meth:`_mapped_conn` and
    # construction). Every built-in subclass sets its own, the registry key
    # it is configured under; the label is ``driver_errors._STORE_LABELS``.
    STORE_NAME: str = "postgres"

    def __init__(
        self,
        dsn: str,
        *,
        pool: ConnectionPool | None = None,
        on_connect: Callable[[psycopg.Connection], None] | None = None,
    ) -> None:
        """Initialize the store.

        ``on_connect`` runs against each newly-opened pooled connection
        (used by ``PgVectorStore`` to register the ``pgvector`` type
        adapter on every connection — the per-connection setup that the
        single-conn era did once on ``__init__``). Ignored when ``pool``
        is supplied; the caller owns connection setup in that case.
        """
        import psycopg  # noqa: PLC0415

        self._dsn = dsn
        self._logger = structlog.get_logger(type(self).__name__)
        self._owns_pool = pool is None
        # Opening the pool, waiting for it and creating the schema raise a
        # psycopg error (a ``PoolTimeout`` is an ``OperationalError``) as a
        # ``StoreDriverError``, like every operation after it: the registry
        # builds a store on first use, so a database that is down surfaces
        # here, inside whatever command first touched the store (#1364).
        opened: ConnectionPool | None = None
        try:
            with driver_errors_as_store_errors(
                psycopg, store=self.STORE_NAME, operation="open"
            ):
                if pool is None:
                    min_size = _env_int(
                        "TRELLIS_PG_POOL_MIN_SIZE", self.DEFAULT_POOL_MIN_SIZE
                    )
                    max_size = _env_int(
                        "TRELLIS_PG_POOL_MAX_SIZE", self.DEFAULT_POOL_MAX_SIZE
                    )
                    min_size = min(min_size, max_size)
                    opened = pool = ConnectionPool(
                        conninfo=dsn,
                        min_size=min_size,
                        max_size=max_size,
                        kwargs={"autocommit": False},
                        configure=on_connect,
                        open=True,
                    )
                    pool.wait()
                    self._logger.info(
                        "pg_pool_opened", min_size=min_size, max_size=max_size
                    )
                self._pool = pool
                self._init_schema()
        except BaseException:
            if opened is not None:
                self._close_failed_pool(opened)
            raise
        self._logger.info("store_initialized")

    def _close_failed_pool(self, pool: ConnectionPool) -> None:
        """Close a pool this store opened before its construction failed.

        Wrapped whole: a failure to close must not replace the error that
        construction raised.
        """
        try:
            pool.close()
        except Exception as exc:
            self._logger.warning(
                "pg_pool_close_after_failed_open_failed", error_type=type(exc).__name__
            )

    @contextmanager
    def _conn(self) -> Iterator[psycopg.Connection]:
        """Yield a pooled connection; commit on success, rollback on error.

        Subclasses use this everywhere they previously reached for
        ``self.conn``::

            with self._conn() as conn, conn.cursor() as cur:
                cur.execute(SQL, params)
                # commit is automatic on with-block exit

        Multi-statement transactions wrap the whole block in one
        ``_conn()`` so all statements run on the same connection::

            with self._conn() as conn:
                with conn.cursor() as cur:
                    cur.execute(SQL_A)
                with conn.cursor() as cur:
                    cur.execute(SQL_B)
                # both committed atomically on exit
        """
        with self._pool.connection() as conn:
            try:
                yield conn
            except Exception:
                conn.rollback()
                raise
            conn.commit()

    @contextmanager
    def _mapped_conn(self, operation: str) -> Iterator[psycopg.Connection]:
        """:meth:`_conn`, raising a psycopg error as ``StoreDriverError``.

        The ``try`` sits outside ``_conn``, so failing to get a connection (a
        ``PoolTimeout``, which is a psycopg ``OperationalError``) and a failed
        commit are raised the same way as a failed statement. The message
        names :attr:`STORE_NAME`, ``operation`` and the error's class, never
        the server's text, which can carry a DSN, query text or values; the
        psycopg error stays on ``__cause__``
        (:mod:`trellis.stores.driver_errors`).
        """
        import psycopg  # noqa: PLC0415

        with (
            driver_errors_as_store_errors(
                psycopg, store=self.STORE_NAME, operation=operation
            ),
            self._conn() as conn,
        ):
            yield conn

    @abstractmethod
    def _init_schema(self) -> None:
        """Create tables and indexes. Implemented by each store."""

    def close(self) -> None:
        """Close the connection pool (if owned)."""
        if self._owns_pool:
            self._pool.close()
        self._logger.info("store_closed")
