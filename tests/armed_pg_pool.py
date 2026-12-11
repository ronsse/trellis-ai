"""A stand-in Postgres pool whose statements raise a scripted driver error.

``PostgresDocumentStore("postgresql://unused", pool=ArmedPool())`` builds a
store that never opens a socket: the schema DDL runs against nothing, and
once :attr:`ArmedPool.error` is set every statement raises it (or, with
``on_connect``, every ``connection()`` does, where a ``PoolTimeout`` is
raised). Reads return no rows.

:func:`driver_error` builds an error whose message quotes an obviously fake
DSN, so a test can assert that no part of it (:data:`LEAKS`) reaches a
surface (#1364).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

# Built from parts so the source holds no URI with credentials.
FAKE_PASSWORD = "hunter" + "2"
FAKE_HOST = "db" + ".example"
FAKE_DSN = f"postgresql://user:{FAKE_PASSWORD}@{FAKE_HOST}:5432/x"
LEAKS = (FAKE_PASSWORD, FAKE_HOST)


def driver_error(cls: type[Exception]) -> Exception:
    """A driver error of ``cls`` whose text quotes the fake DSN."""
    return cls(f'connection to "{FAKE_DSN}" failed: server closed the connection')


class ArmedPool:
    """A pool whose statements succeed until armed, then raise ``error``.

    With ``on_connect`` the error is raised on taking a connection, where
    a ``PoolTimeout`` is raised; otherwise on the first ``execute``.
    """

    def __init__(self) -> None:
        self.error: BaseException | None = None
        self.on_connect = False
        self.rollbacks = 0

    @contextmanager
    def connection(self) -> Iterator[ArmedConnection]:
        if self.error is not None and self.on_connect:
            raise self.error
        yield ArmedConnection(self)

    def close(self) -> None:
        return None


class ArmedConnection:
    def __init__(self, pool: ArmedPool) -> None:
        self._pool = pool

    def cursor(self) -> ArmedCursor:
        return ArmedCursor(self._pool)

    def commit(self) -> None:
        return None

    def rollback(self) -> None:
        self._pool.rollbacks += 1


class ArmedCursor:
    def __init__(self, pool: ArmedPool) -> None:
        self._pool = pool
        self.rowcount = 0

    def __enter__(self) -> ArmedCursor:
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def execute(self, sql: Any, params: Any = None) -> None:
        if self._pool.error is not None:
            raise self._pool.error

    def fetchone(self) -> None:
        return None

    def fetchall(self) -> list[Any]:
        return []
