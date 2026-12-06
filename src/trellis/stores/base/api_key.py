"""ApiKeyStore — abstract interface for scoped REST API credentials."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime

from pydantic import Field

from trellis.core.base import TrellisModel, utc_now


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
