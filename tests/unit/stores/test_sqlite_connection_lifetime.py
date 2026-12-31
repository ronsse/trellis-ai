"""A SQLite store's connection lives no longer than the thread that opened it.

Each thread that touches a store opens its own connection. A server whose
worker threads retire when idle opens one per new thread, so a connection
kept past its thread's death is a file-descriptor leak that ends in "too
many open files".
"""

from __future__ import annotations

import gc
import sqlite3
import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

import pytest

from trellis.stores.sqlite.api_key import SQLiteApiKeyStore
from trellis.stores.sqlite.base import SQLiteStoreBase
from trellis.stores.sqlite.document import SQLiteDocumentStore
from trellis.stores.sqlite.event_log import SQLiteEventLog
from trellis.stores.sqlite.graph import SQLiteGraphStore
from trellis.stores.sqlite.outcome import SQLiteOutcomeStore
from trellis.stores.sqlite.parameter import SQLiteParameterStore
from trellis.stores.sqlite.trace import SQLiteTraceStore
from trellis.stores.sqlite.tuner_state import SQLiteTunerStateStore
from trellis.stores.sqlite.vector import SQLiteVectorStore

STORES: list[type[SQLiteStoreBase]] = [
    SQLiteApiKeyStore,
    SQLiteDocumentStore,
    SQLiteEventLog,
    SQLiteGraphStore,
    SQLiteOutcomeStore,
    SQLiteParameterStore,
    SQLiteTraceStore,
    SQLiteTunerStateStore,
    SQLiteVectorStore,
]

#: More threads than any bound asserted below.
CHURN = 40


@pytest.fixture(autouse=True)
def _no_garbage_collector() -> Iterator[None]:
    """A connection must close as its thread dies, not at the next collection.

    ``sqlite3.Connection`` is in a reference cycle, so with the collector on
    a store that only dropped its reference could pass by luck.
    """
    gc.disable()
    yield
    gc.enable()


def _in_thread(fn: Callable[[], object]) -> None:
    """Run ``fn`` on a new thread, wait for it to die, re-raise its failure."""
    errors: list[BaseException] = []

    def run() -> None:
        try:
            fn()
        except BaseException as exc:
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]


def _query(store: SQLiteStoreBase) -> None:
    store._get_conn().execute("SELECT count(*) FROM sqlite_master").fetchone()


def _open_descriptors(db_path: Path) -> int:
    """Descriptors this process holds on ``db_path`` and its ``-wal``/``-shm``."""
    count = 0
    for fd in Path("/proc/self/fd").iterdir():
        try:
            target = str(fd.readlink())
        except FileNotFoundError:  # the listing's own descriptor
            continue
        count += target.startswith(str(db_path))
    return count


def test_every_sqlite_store_is_covered() -> None:
    shipped = {
        cls
        for cls in SQLiteStoreBase.__subclasses__()
        if cls.__module__.startswith("trellis.")
    }
    assert shipped == set(STORES)


@pytest.mark.parametrize("store_cls", STORES, ids=lambda cls: cls.__name__)
def test_dead_threads_leave_no_connection_open(
    store_cls: type[SQLiteStoreBase], tmp_path: Path
) -> None:
    store = store_cls(tmp_path / "store.db")
    try:
        for _ in range(CHURN):
            _in_thread(lambda: _query(store))
        assert store._registry.open_count() == 1  # the constructing thread's own
    finally:
        store.close()


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_dead_threads_leave_descriptors_bounded(tmp_path: Path) -> None:
    db_path = tmp_path / "keys.db"
    store = SQLiteApiKeyStore(db_path)
    try:
        _query(store)
        _in_thread(lambda: _query(store))
        # SQLite may keep one closed descriptor for reuse while another
        # connection holds a lock on the file, so the bound is the count
        # after one thread, not the count before any.
        after_one = _open_descriptors(db_path)
        assert after_one > 0
        for _ in range(CHURN):
            _in_thread(lambda: _query(store))
        assert _open_descriptors(db_path) <= after_one
    finally:
        store.close()
    assert _open_descriptors(db_path) == 0


def test_live_threads_keep_their_own_connection_while_others_die(
    tmp_path: Path,
) -> None:
    store = SQLiteApiKeyStore(tmp_path / "keys.db")
    workers = 4
    opened = threading.Barrier(workers + 1)
    churned = threading.Event()
    seen: list[tuple[sqlite3.Connection, sqlite3.Connection, int]] = []
    errors: list[BaseException] = []

    def live() -> None:
        try:
            before = store._get_conn()
            opened.wait(timeout=30)
            assert churned.wait(timeout=30)
            after = store._get_conn()
            (one,) = after.execute("SELECT 1").fetchone()
            seen.append((before, after, one))
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=live) for _ in range(workers)]
    try:
        for thread in threads:
            thread.start()
        opened.wait(timeout=30)
        for _ in range(CHURN):
            _in_thread(lambda: _query(store))
        assert store._registry.open_count() == workers + 1
        churned.set()
        for thread in threads:
            thread.join()
        assert errors == []
        assert len({id(before) for before, _, _ in seen}) == workers
        assert all(
            before is after and one == 1 and before is not store._get_conn()
            for before, after, one in seen
        )
    finally:
        churned.set()
        for thread in threads:
            thread.join()  # close() must not race a thread mid-query
        store.close()


def test_a_dead_threads_open_transaction_is_rolled_back(tmp_path: Path) -> None:
    store = SQLiteApiKeyStore(tmp_path / "keys.db")
    try:
        _in_thread(lambda: store._get_conn().execute("BEGIN IMMEDIATE"))
        conn = store._get_conn()
        conn.execute("PRAGMA busy_timeout=0")
        conn.execute("BEGIN IMMEDIATE")  # raises if the dead thread's lock remains
        conn.rollback()
    finally:
        store.close()


def test_close_closes_live_threads_connections(tmp_path: Path) -> None:
    store = SQLiteApiKeyStore(tmp_path / "keys.db")
    opened, closed = threading.Event(), threading.Event()
    outcome: list[str] = []

    def live() -> None:
        conn = store._get_conn()
        opened.set()
        closed.wait(timeout=30)
        try:
            conn.execute("SELECT 1")
        except sqlite3.ProgrammingError:
            outcome.append("closed")

    thread = threading.Thread(target=live)
    thread.start()
    assert opened.wait(timeout=30)
    store.close()
    closed.set()
    thread.join()
    assert outcome == ["closed"]
    assert store._registry.open_count() == 0


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_an_open_that_fails_part_way_leaves_no_descriptor(tmp_path: Path) -> None:
    db_path = tmp_path / "keys.db"
    db_path.write_bytes(b"not a database, padded past the header" * 40)
    with pytest.raises(sqlite3.DatabaseError):
        SQLiteApiKeyStore(db_path)
    assert _open_descriptors(db_path) == 0
