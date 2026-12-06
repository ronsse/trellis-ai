"""ApiKeyStore — abstract interface for scoped REST API credentials."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import TYPE_CHECKING

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel, utc_now

if TYPE_CHECKING:
    from collections.abc import Callable

logger = structlog.get_logger(__name__)


class ApiKeyDefaults(TrellisModel):
    """Server-side defaults a key fills into a write that omitted the field.

    One field today, ``domain``: a trace written with the key whose
    ``context.domain`` is missing or blank gets this value (decision-ledger
    D-6). Reads never consume it (D-5), so a key's default never narrows a
    pack. ``None`` means "this key sets no default for it". It is a block, not
    a bare column, so a later field (``agent_id``) needs no second migration;
    ``extra="forbid"`` (from :class:`TrellisModel`) refuses a field this build
    does not know rather than storing it silently.
    """

    domain: str | None = None

    def is_empty(self) -> bool:
        """Whether the block sets nothing (and so is stored as no block)."""
        return not self.domain


def read_stored_defaults(
    key_id: str, decode: Callable[[], ApiKeyDefaults]
) -> ApiKeyDefaults | None:
    """A store's decoded defaults block, or ``None`` when it cannot be used.

    Shared by every :class:`ApiKeyStore` backend. *decode* parses the stored
    column. Wrapped whole: any failure (corrupt JSON, a later build's field, a
    nesting deep enough to raise ``RecursionError``) reads as no defaults with
    the ``api_key_defaults_unreadable`` warning, so it never fails the key's
    lookup; the key still authenticates and fills nothing. A decoded value the
    write path would refuse (:func:`trellis.auth.api_keys.key_default_refusal`,
    e.g. one with a newline) degrades the same way, so a row edited outside the
    API cannot stamp what the API itself would not store.
    """
    try:
        defaults = decode()
        # Imported here: trellis.auth.api_keys imports this module.
        from trellis.auth.api_keys import key_default_refusal  # noqa: PLC0415

        for field, value in defaults.model_dump(exclude_none=True).items():
            if key_default_refusal(field, value) is not None:
                logger.warning(
                    "api_key_defaults_unreadable", key_id=key_id, field=field
                )
                return None
    except Exception:  # advisory; never fail a key lookup
        logger.warning("api_key_defaults_unreadable", key_id=key_id)
        return None
    return defaults


class ApiKeyRecord(TrellisModel):
    """One scoped API credential as persisted by the store.

    Only the SHA-256 hex digest of the secret half of the token is
    stored — the full token (``trellis_ak_<key_id>.<secret>``) is shown
    exactly once at creation time and is unrecoverable afterwards.
    ``revoked_at`` doubles as the revocation flag: ``None`` means the
    key is live. ``defaults`` is ``None`` for a key that sets none, which
    is every key minted before the block existed.
    """

    key_id: str
    name: str
    scopes: tuple[str, ...]
    secret_hash: str
    created_at: datetime = Field(default_factory=utc_now)
    revoked_at: datetime | None = None
    defaults: ApiKeyDefaults | None = None


class ApiKeyStore(ABC):
    """Persistence for scoped REST API credentials (operational plane).

    Records are append-then-revoke: ``create`` inserts a new key,
    ``revoke`` closes it by stamping ``revoked_at``. The credential itself
    (name, scopes, secret hash) is never rewritten and there is no delete:
    a compromised or stale key is revoked and a new one is minted, which
    keeps the audit trail intact. One non-credential column may change,
    through :meth:`set_defaults`: the ``defaults`` block.
    """

    @abstractmethod
    def create(self, record: ApiKeyRecord) -> ApiKeyRecord:
        """Persist a new API key record.  Returns the stored copy.

        Raises :class:`~trellis.errors.StoreError` when ``key_id``
        already exists — key ids are minted from
        ``secrets.token_hex`` so a collision indicates caller misuse,
        not bad luck.
        """

    @abstractmethod
    def get(self, key_id: str) -> ApiKeyRecord | None:
        """Fetch a record by ``key_id``, or ``None`` when absent."""

    @abstractmethod
    def list(self) -> list[ApiKeyRecord]:
        """Return every record (live and revoked), newest first."""

    @abstractmethod
    def revoke(self, key_id: str) -> bool:
        """Stamp ``revoked_at`` on a live key.

        Returns ``False`` (and logs loudly) when the key is unknown or
        already revoked — callers surface that as an operator error
        rather than treating revocation as idempotent, per the
        loud-on-misuse directive.
        """

    @abstractmethod
    def set_defaults(self, key_id: str, defaults: ApiKeyDefaults | None) -> bool:
        """Replace the ``defaults`` block of a live key; ``None`` clears it.

        Returns ``False`` when the key is unknown or revoked. Never touches
        the scopes, the name or the secret hash.
        """

    @abstractmethod
    def close(self) -> None:
        """Cleanup."""
