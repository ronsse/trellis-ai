"""Base class for SQLite store implementations."""

from __future__ import annotations

import contextlib
import json
import sqlite3
import threading
import time
import weakref
from abc import abstractmethod
from pathlib import Path

import structlog

_WAL_RETRY_ATTEMPTS = 10
_WAL_RETRY_SLEEP_S = 0.05


def _ensure_wal_mode(conn: sqlite3.Connection) -> None:
    """Best-effort transition of ``conn``'s database file to WAL mode.

    journal_mode is a per-file setting persisted in the file header,
    so the first connection that opens a fresh database does the
    transition and every subsequent opener sees ``mode=wal`` and
    returns instantly.

    The rollback→WAL transition needs an exclusive lock and can fail
    with ``database is locked`` if another connection is mid-
    transaction. ``busy_timeout`` does not cover this case in all
    SQLite builds. We:

    1. Check the current mode — if already ``wal``, return.
    2. Try to switch; on ``OperationalError`` re-check the mode in
       case a concurrent opener won the race for us.
    3. If still not WAL and retries remain, sleep briefly and loop.

    A persistent failure to enter WAL is logged but does not raise:
    the database remains usable in rollback-journal mode (which is
    what existed before this change), and ``busy_timeout`` still
    serializes writers safely. Concurrent-Connection commit-race
    safety comes from Part B (per-thread Connections), not WAL.
    """

    def _current_mode() -> str:
        row = conn.execute("PRAGMA journal_mode").fetchone()
        if row is None:
            return ""
        # row_factory=sqlite3.Row may not be set yet on the calling
        # connection — handle both tuple and Row shapes.
        try:
            value = row[0]
        # GUARD: row may be a tuple or sqlite3.Row depending on whether
        # row_factory was set before this helper ran — accept either
        # shape (see comment above).
        except (IndexError, KeyError):
            return ""
        return str(value).lower()

    if _current_mode() == "wal":
        return

    for _ in range(_WAL_RETRY_ATTEMPTS):
        # Another concurrent opener may have just done the transition;
        # swallow the OperationalError and re-check the mode below.
        with contextlib.suppress(sqlite3.OperationalError):
            conn.execute("PRAGMA journal_mode=WAL")
        if _current_mode() == "wal":
            return
        time.sleep(_WAL_RETRY_SLEEP_S)

    structlog.get_logger(__name__).warning(
        "sqlite_wal_mode_unavailable",
        message=(
            "Could not switch journal_mode to WAL after retries; "
            "falling back to rollback-journal mode."
        ),
    )


class _ConnectionOwner:
    """Closes one thread's connection when that thread dies.

    The opening thread's ``threading.local`` slot holds the only lasting
    reference, so the owner is finalized as the thread exits. Dropping the
    connection itself would not close it then: ``sqlite3.Connection`` is in
    a reference cycle with its statement cache, so an unclosed one keeps
    its file descriptors until the garbage collector next runs.
    """

    def __init__(self, conn: sqlite3.Connection) -> None:
        self._conn = conn

    def close(self) -> None:
        """Close the connection. Closing it again is a no-op."""
        self._conn.close()

    def __del__(self) -> None:
        with contextlib.suppress(sqlite3.Error):
            self.close()


class _ConnectionRegistry:
    """Tracks the owner of every per-thread connection a store has open.

    ``threading.local`` only exposes data for the calling thread, so a
    naive ``close()`` from the main thread cannot reach connections
    opened by worker threads. The registry (guarded by a lock) lets
    :meth:`SQLiteStoreBase.close` close them all on teardown.

    References are weak. A strong one would keep the connection of every
    thread that has died, and a server whose idle worker threads retire
    would open connections until it ran out of file descriptors.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._owners: weakref.WeakSet[_ConnectionOwner] = weakref.WeakSet()

    def add(self, owner: _ConnectionOwner) -> None:
        with self._lock:
            self._owners.add(owner)

    def open_count(self) -> int:
        """How many tracked connections are still open."""
        with self._lock:
            return len(self._owners)

    def drain(self) -> list[_ConnectionOwner]:
        with self._lock:
            owners = list(self._owners)
            self._owners.clear()
            return owners


class SQLiteStoreBase:
    """Common init pattern for all SQLite-backed stores.

    Connection model: each thread that touches the store gets its own
    ``sqlite3.Connection`` via :meth:`_get_conn`. Sharing a single
    Connection across threads (the previous design) was sufficient at
    the SQLite-file level — WAL + ``busy_timeout`` serializes writers
    safely — but caused a Python-level race in ``sqlite3.Connection``'s
    transaction state. Two FastAPI worker threads could both observe
    "in transaction = True", both call ``commit()``, and the second one
    raised ``sqlite3.ProgrammingError: cannot commit - no transaction
    is active`` on Windows. Per-thread Connections eliminate that race.

    WAL mode (``journal_mode=WAL``) and ``synchronous=NORMAL`` allow
    concurrent readers + one writer at the DB-file level; ``busy_timeout``
    (10s in ms, superset of the ``timeout=`` constructor arg) queues
    blocked writers instead of failing immediately. WAL is skipped on
    ``:memory:`` databases where it is a no-op or warns.

    A thread's connection closes when the thread dies, rolling back
    anything it left uncommitted, so never hand a connection or cursor to
    another thread.

    Subclasses inherit ``SCHEMA_VERSION = "1"``; a subclass that ships
    a schema-changing migration must override the constant on itself
    (NOT mutate the base) so :class:`StoreRegistry` can fail-fast on
    a stale on-disk shape via the fingerprint check (Logic Gap 4.5).

    Subclasses must access the connection via ``self._get_conn()``;
    direct access to the legacy ``self._conn`` attribute is no longer
    supported.
    """

    SCHEMA_VERSION: str = "1"

    def __init__(self, db_path: str | Path) -> None:
        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._registry = _ConnectionRegistry()
        self._logger = structlog.get_logger(type(self).__name__)
        # Eagerly open the main-thread connection so a bad path fails
        # fast at construction time and the schema-init runs once on a
        # known thread.
        self._get_conn()
        self._init_schema()
        self._logger.info("store_initialized", db_path=str(self._db_path))

    # ------------------------------------------------------------------
    # Connection management
    # ------------------------------------------------------------------

    def _get_conn(self) -> sqlite3.Connection:
        """Return the calling thread's ``sqlite3.Connection``.

        Lazily opens a new connection on first access from each thread
        and applies the WAL + busy_timeout pragmas. Subsequent calls
        from the same thread return the cached Connection.
        """
        conn: sqlite3.Connection | None = getattr(self._local, "conn", None)
        if conn is not None:
            return conn

        conn = sqlite3.connect(
            str(self._db_path),
            # close() and a finalizer both close a connection from a
            # thread other than the one that opened it.
            check_same_thread=False,
            timeout=10.0,
        )
        # Owned from here, so a failing PRAGMA below closes it too.
        owner = _ConnectionOwner(conn)
        conn.row_factory = sqlite3.Row

        # busy_timeout MUST be set before any other PRAGMA that may
        # contend for the database lock. With busy_timeout in place,
        # ordinary read/write contention waits up to 10s for the lock
        # instead of raising ``database is locked``.
        conn.execute("PRAGMA busy_timeout=10000")

        # WAL is a no-op (or a warning) on in-memory databases — no
        # journal file exists. journal_mode is sticky on disk: once the
        # database file is in WAL mode, every connection that opens it
        # sees mode=wal and the SET below is a fast no-op.
        #
        # The first connection that converts a rollback-journal file
        # into WAL needs an exclusive lock, and that conversion CAN
        # fail with ``database is locked`` if another connection is
        # mid-transaction — ``busy_timeout`` does not cover the
        # rollback-journal exclusive-lock contention because SQLite
        # treats it as a fatal lock conflict, not a busy wait. We
        # check the current mode first and only attempt the SET if
        # the file is not yet in WAL; if the SET fails because
        # another concurrent opener won the race, that's fine —
        # subsequent reads will see ``mode=wal`` from the winner.
        if str(self._db_path) != ":memory:":
            _ensure_wal_mode(conn)
            conn.execute("PRAGMA synchronous=NORMAL")

        self._local.conn = conn
        self._local.owner = owner
        self._registry.add(owner)
        return conn

    @property
    def _conn(self) -> sqlite3.Connection:
        """Backwards-compat shim — forwards to :meth:`_get_conn`.

        Subclasses still reference ``self._conn`` throughout. Keeping
        this as a property avoids a 120-site rewrite and centralizes
        the lookup in :meth:`_get_conn`. Treat it as read-only — never
        rebind ``self._conn = ...``.
        """
        return self._get_conn()

    @abstractmethod
    def _init_schema(self) -> None:
        """Create tables and indexes. Implemented by each store."""

    def close(self) -> None:
        """Close all open per-thread connections.

        Drains the connection registry; safe to call from any thread
        whichever threads opened them. A dead thread's connection has
        already closed. Idempotent — second call finds an empty
        registry and no-ops.
        """
        owners = self._registry.drain()
        for owner in owners:
            try:
                owner.close()
            # GRACEFUL-DEGRADATION: a single misbehaving connection
            # should not block the rest of the close pass; matches
            # StoreRegistry.close()'s log-and-continue contract.
            except Exception as exc:
                self._logger.warning(
                    "store_close_connection_failed",
                    db_path=str(self._db_path),
                    error=str(exc),
                )
        # Drop the calling thread's local reference so a subsequent
        # access in the same thread reopens cleanly.
        if hasattr(self._local, "conn"):
            del self._local.conn
            del self._local.owner
        self._logger.info(
            "store_closed",
            db_path=str(self._db_path),
            connections_closed=len(owners),
        )


def reject_nul_key(key: str) -> None:
    """Raise ``ValueError`` if *key* holds a NUL character.

    No SQLite JSON path can name such a key (see :func:`json_key_path`). The
    graph, vector and document stores call this before building one from a
    filter key, so each refuses it with the same message.
    """
    if "\x00" in key:
        msg = (
            f"Filter key {key!r} holds a NUL character, "
            "which a SQLite JSON path cannot name"
        )
        raise ValueError(msg)


def json_key_path(key: str) -> str:
    """Return the JSON path naming *key* as one object member: ``$."<key>"``.

    The graph and vector stores bind this path as a statement parameter,
    ``json_extract(<column>, ?)``, so no part of the key is ever SQL text.
    Inside the quoted label a ``.``, ``[``, ``'`` or space is part of the
    key, as every other backend reads it.

    The label is the key as ``json.dumps`` writes it, the way both stores
    write their JSON columns, with each ``\\"`` rewritten ``\\u0022``, because
    a ``"`` written ``\\"`` matches on SQLite 3.53 but misses on 3.45 and
    3.46. SQLite 3.45, 3.46 and 3.53 decode the escapes on both sides, and
    releases before 3.45 compare the label with the stored text as written,
    so the one spelling matches on each, save that before 3.45 a key holding
    a ``"`` matches nothing under it. ``json.dumps`` also escapes a
    lone surrogate, which sqlite3 cannot bind raw.

    Raises:
        ValueError: *key* holds a NUL character. SQLite rejects a raw NUL as
            a bad path, and 3.45, 3.46 and 3.53 read ``\\u0000`` as the end
            of the label and match the key's prefix instead. The graph
            store's DSL compiler raises the same error for a field or
            operator it cannot compile.
    """
    reject_nul_key(key)
    escaped = json.dumps(key)[1:-1].replace('\\"', "\\u0022")
    return f'$."{escaped}"'
