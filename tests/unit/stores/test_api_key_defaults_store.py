"""The API-key store's ``defaults`` block (decision-ledger D-6).

A table created before the block existed gains the column on open, and every
old row reads as "no defaults". ``set_defaults`` rewrites only that column of
a live key; an unknown or revoked key answers ``False``.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest
from pydantic import ValidationError
from structlog.testing import capture_logs

from trellis.auth import generate_api_key
from trellis.stores.base.api_key import ApiKeyDefaults, read_stored_defaults
from trellis.stores.sqlite.api_key import SQLiteApiKeyStore

#: The table as every release before the defaults block created it.
_OLD_TABLE = """\
CREATE TABLE trellis_api_keys (
    key_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    scopes TEXT NOT NULL DEFAULT '[]',
    secret_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    revoked_at TEXT
)"""


def _columns(path: Path) -> set[str]:
    conn = sqlite3.connect(path)
    try:
        return {row[1] for row in conn.execute("PRAGMA table_info(trellis_api_keys)")}
    finally:
        conn.close()


class TestMigration:
    def test_an_old_table_gains_the_column_and_old_rows_read_as_no_defaults(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "api_keys.db"
        _, record = generate_api_key("legacy", ["read"])
        conn = sqlite3.connect(db)
        conn.execute(_OLD_TABLE)
        conn.execute(
            "INSERT INTO trellis_api_keys VALUES (?, ?, ?, ?, ?, NULL)",
            (
                record.key_id,
                record.name,
                '["read"]',
                record.secret_hash,
                record.created_at.isoformat(),
            ),
        )
        conn.commit()
        conn.close()
        assert "defaults" not in _columns(db)

        store = SQLiteApiKeyStore(db)
        try:
            assert "defaults" in _columns(db)
            loaded = store.get(record.key_id)
            assert loaded is not None
            assert loaded.defaults is None
            assert loaded.secret_hash == record.secret_hash
            assert store.set_defaults(record.key_id, ApiKeyDefaults(domain="platform"))
        finally:
            store.close()

        # A second open finds the column present and changes nothing.
        reopened = SQLiteApiKeyStore(db)
        try:
            again = reopened.get(record.key_id)
            assert again is not None
            assert again.defaults == ApiKeyDefaults(domain="platform")
        finally:
            reopened.close()


@pytest.fixture
def store(tmp_path: Path):  # type: ignore[no-untyped-def]
    s = SQLiteApiKeyStore(tmp_path / "api_keys.db")
    yield s
    s.close()


class TestSetDefaults:
    def test_create_round_trips_the_block(self, store: SQLiteApiKeyStore) -> None:
        _, record = generate_api_key("k", ["ingest"])
        record = record.model_copy(update={"defaults": ApiKeyDefaults(domain="data")})
        store.create(record)
        loaded = store.get(record.key_id)
        assert loaded is not None
        assert loaded.defaults == ApiKeyDefaults(domain="data")

    def test_set_then_clear_touches_only_the_block(
        self, store: SQLiteApiKeyStore
    ) -> None:
        _, record = generate_api_key("k", ["read", "ingest"])
        store.create(record)
        assert store.set_defaults(record.key_id, ApiKeyDefaults(domain="platform"))
        after = store.get(record.key_id)
        assert after is not None
        assert after.defaults == ApiKeyDefaults(domain="platform")
        assert (after.name, after.scopes, after.secret_hash) == (
            record.name,
            record.scopes,
            record.secret_hash,
        )
        assert store.set_defaults(record.key_id, None)
        cleared = store.get(record.key_id)
        assert cleared is not None
        assert cleared.defaults is None

    def test_an_empty_block_is_stored_as_no_block(
        self, store: SQLiteApiKeyStore
    ) -> None:
        _, record = generate_api_key("k", ["read"])
        store.create(record)
        assert store.set_defaults(record.key_id, ApiKeyDefaults())
        loaded = store.get(record.key_id)
        assert loaded is not None
        assert loaded.defaults is None

    def test_unknown_or_revoked_key_answers_false(
        self, store: SQLiteApiKeyStore
    ) -> None:
        assert store.set_defaults("000000000000", ApiKeyDefaults(domain="x")) is False
        _, record = generate_api_key("k", ["read"])
        store.create(record)
        assert store.revoke(record.key_id)
        assert store.set_defaults(record.key_id, ApiKeyDefaults(domain="x")) is False
        loaded = store.get(record.key_id)
        assert loaded is not None
        assert loaded.defaults is None

    def test_listing_carries_the_block(self, store: SQLiteApiKeyStore) -> None:
        _, record = generate_api_key("k", ["read"])
        store.create(record)
        store.set_defaults(record.key_id, ApiKeyDefaults(domain="platform"))
        (listed,) = store.list()
        assert listed.defaults == ApiKeyDefaults(domain="platform")


def test_the_block_refuses_a_field_this_build_does_not_know() -> None:
    with pytest.raises(ValidationError):
        ApiKeyDefaults.model_validate({"domain": "x", "agent_id": "y"})


@pytest.mark.parametrize(
    "raw",
    [
        '{"domain": "x", "agent_id": "a later field"}',
        "not json",
        '["a list"]',
        # Deep nesting (RecursionError from json.loads on the Postgres path).
        "[" * 200_000,
        # Parses, but the write path refuses it (a newline forges a line).
        '{"domain": "a\\nb"}',
        '{"domain": "   "}',
    ],
    ids=["later-field", "not-json", "list", "deep-nesting", "newline", "blank"],
)
def test_an_unreadable_block_reads_as_no_defaults_and_the_key_still_loads(
    tmp_path: Path, raw: str
) -> None:
    """A corrupt or later-build block must never fail the key's lookup."""
    db = tmp_path / "api_keys.db"
    store = SQLiteApiKeyStore(db)
    try:
        _, record = generate_api_key("k", ["ingest"])
        store.create(record)
        conn = sqlite3.connect(db)
        try:
            conn.execute(
                "UPDATE trellis_api_keys SET defaults = ? WHERE key_id = ?",
                (raw, record.key_id),
            )
            conn.commit()
        finally:
            conn.close()
        with capture_logs() as logs:
            loaded = store.get(record.key_id)
        assert loaded is not None
        assert loaded.secret_hash == record.secret_hash
        assert loaded.defaults is None
        assert [e["event"] for e in logs if e["log_level"] == "warning"] == [
            "api_key_defaults_unreadable"
        ]
        (listed,) = store.list()
        assert listed.defaults is None
    finally:
        store.close()


def test_read_stored_defaults_wraps_a_decoder_failure_of_any_type() -> None:
    """The shared loader every backend uses is wrapped whole, so an exception
    outside ``ValueError`` cannot fail a key lookup. This is the Postgres
    store's decode of a raw-string block: ``json.loads`` of a deep nesting
    raises ``RecursionError``, which an ``except ValueError`` let through."""

    def decode() -> ApiKeyDefaults:
        return ApiKeyDefaults.model_validate(json.loads("[" * 200_000))

    with capture_logs() as logs:
        assert read_stored_defaults("k1", decode) is None
    assert [e["event"] for e in logs] == ["api_key_defaults_unreadable"]


def test_read_stored_defaults_keeps_a_value_the_write_path_accepts() -> None:
    loaded = read_stored_defaults("k1", lambda: ApiKeyDefaults(domain="payments"))
    assert loaded == ApiKeyDefaults(domain="payments")
