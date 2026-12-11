"""A stand-in Postgres pool whose statements raise a scripted driver error.

``PostgresDocumentStore("postgresql://unused", pool=ArmedPool())`` builds a
store that never opens a socket: the schema DDL runs against nothing, and
once :attr:`ArmedPool.error` is set every statement raises it (or, with
``on_connect``, every ``connection()`` does, where a ``PoolTimeout`` is
raised). Reads return no rows. Arming it before construction fails the
schema DDL, so the store's constructor raises.

:class:`FailingConnectionPool` stands in for ``psycopg_pool.ConnectionPool``
itself, for a store built without ``pool=``: installed with
:func:`patch_connection_pool`, it raises a scripted error when opened or in
``wait()``, and records whether it was closed.

:func:`driver_error` builds an error whose message quotes an obviously fake
DSN, so a test can assert that no part of it (:data:`LEAKS`) reaches a
surface (#1364).
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    import pytest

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


class FailingConnectionPool:
    """A ``ConnectionPool`` stand-in that fails at ``stage`` with ``error``.

    ``stage`` is ``"open"`` (the constructor raises), ``"wait"`` (``wait()``
    raises) or ``"schema"`` (the pool opens and the first statement raises).
    Every instance is kept in :attr:`instances` so a test can check it was
    closed.
    """

    error: ClassVar[BaseException | None] = None
    stage: ClassVar[str] = "open"
    instances: ClassVar[list[FailingConnectionPool]] = []

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if type(self).stage == "open":
            raise self._armed()
        self.closed = False
        self._inner = ArmedPool()
        if type(self).stage == "schema":
            self._inner.error = self._armed()
        type(self).instances.append(self)

    @classmethod
    def arm(cls, stage: str, error: BaseException) -> type[FailingConnectionPool]:
        """A fresh subclass armed for one test, so no state leaks between tests."""
        return type(
            "ArmedFailingConnectionPool",
            (cls,),
            {"stage": stage, "error": error, "instances": []},
        )

    @classmethod
    def _armed(cls) -> BaseException:
        assert cls.error is not None
        return cls.error

    def wait(self, timeout: float = 30.0) -> None:
        if type(self).stage == "wait":
            raise self._armed()

    def connection(self) -> Any:
        return self._inner.connection()

    def close(self) -> None:
        self.closed = True


def patch_connection_pool(
    monkeypatch: pytest.MonkeyPatch, store_cls: type, pool_cls: type
) -> None:
    """Make ``store_cls`` open ``pool_cls`` in place of ``ConnectionPool``.

    Patches the globals the store's base ``__init__`` actually reads, found
    through the class, not the ``trellis.stores.postgres.base`` module by
    name: a test elsewhere in the suite re-imports the Postgres modules, after
    which the module that name resolves to need not be the one the class was
    defined in, and the real pool would open instead.
    """
    base_cls = next(c for c in store_cls.__mro__ if c.__name__ == "PostgresStoreBase")
    monkeypatch.setitem(base_cls.__init__.__globals__, "ConnectionPool", pool_cls)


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
