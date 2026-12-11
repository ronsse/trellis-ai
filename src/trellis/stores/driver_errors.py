"""Raise a database driver's error as a :class:`~trellis.errors.StoreDriverError`.

The CLI and REST boundaries catch only :class:`~trellis.errors.TrellisError`,
so a driver error that escapes a store leaves the CLI as a traceback with exit
1, and its message can carry a DSN or a host. A store wraps the body of each
public read and write in :func:`driver_errors_as_store_errors`, which re-raises
the driver's error as a ``StoreDriverError`` that keeps the class name, drops
the message and chains the original with ``raise ... from``.

The Postgres document, trace and event-log stores use it through
:meth:`trellis.stores.postgres.base.PostgresStoreBase._mapped_conn`. The SQLite
stores do not: retrieval and the egress verdict classify a raw
``sqlite3.OperationalError`` from a document read by its text
(:func:`trellis.retrieve.sensitivity._row_cannot_be_parsed`), so wrapping it
there would change what is served.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING

from trellis.errors import StoreDriverError

if TYPE_CHECKING:
    from collections.abc import Iterator
    from types import ModuleType

#: DB-API (PEP 249) exception classes that name a fault in the statement, the
#: schema or the data. Running the same operation again cannot succeed, so a
#: wrapped error of one of these classes, or a subclass, is not retryable.
NON_RETRYABLE_DRIVER_CLASSES = (
    "ProgrammingError",
    "IntegrityError",
    "DataError",
    "NotSupportedError",
)

#: How a message names a store whose ``store`` key does not read as
#: ``<Name> store`` once capitalised.
_STORE_LABELS = {"event_log": "Event log", "api_key": "API key store"}


def is_retryable(exc: BaseException, driver: ModuleType) -> bool:
    """Whether ``exc``, an error from ``driver``, can clear by retrying.

    ``driver`` is the DB-API module (``psycopg`` or ``sqlite3``); its classes
    are looked up by name, so a driver subclass such as psycopg's
    ``UndefinedColumn`` (a ``ProgrammingError``) is classified with its base.
    """
    found = (getattr(driver, name, None) for name in NON_RETRYABLE_DRIVER_CLASSES)
    fatal = tuple(cls for cls in found if isinstance(cls, type))
    return not isinstance(exc, fatal)


def store_error_from_driver(
    exc: BaseException, *, driver: ModuleType, store: str, operation: str
) -> StoreDriverError:
    """The ``StoreDriverError`` for ``exc``: its class name, never its text."""
    error_class = type(exc).__name__
    label = _STORE_LABELS.get(store) or (
        store.replace("_", " ").capitalize() + " store"
    )
    msg = f"{label} {operation} failed: {error_class}"
    return StoreDriverError(
        msg,
        store=store,
        error_class=error_class,
        retryable=is_retryable(exc, driver),
    )


@contextmanager
def driver_errors_as_store_errors(
    driver: ModuleType, *, store: str, operation: str
) -> Iterator[None]:
    """Re-raise ``driver.Error`` raised in the block as a ``StoreDriverError``.

    Anything else, a ``TrellisError`` the store raised itself included, passes
    through unchanged.
    """
    try:
        yield
    except driver.Error as exc:
        raise store_error_from_driver(
            exc, driver=driver, store=store, operation=operation
        ) from exc


__all__ = [
    "NON_RETRYABLE_DRIVER_CLASSES",
    "driver_errors_as_store_errors",
    "is_retryable",
    "store_error_from_driver",
]
