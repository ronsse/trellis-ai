"""PostgresGraphStore — Postgres-backed graph store with SCD Type 2 versioning."""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from datetime import datetime
from typing import TYPE_CHECKING, Any

import structlog

if TYPE_CHECKING:
    import psycopg

from trellis.core.base import utc_now
from trellis.core.ids import generate_ulid
from trellis.errors import StoreError
from trellis.schemas.graph import CompactionReport
from trellis.schemas.well_known import normalize_entity_name
from trellis.stores.base.edge_provenance import (
    EDGE_PROVENANCE_FIELDS,
    EDGE_TOP_LEVEL_COLUMNS,
    extract_edge_provenance,
    normalize_edge_provenance,
)
from trellis.stores.base.event_log import EventLog, EventType
from trellis.stores.base.graph import (
    AliasBindResult,
    AliasBindStatus,
    GraphStore,
    check_node_role_immutable,
    node_search_like_pattern,
    validate_document_ids,
    validate_node_role_args,
    validate_node_search_args,
    validate_subgraph_depth,
    validate_version_token,
)
from trellis.stores.base.graph_query import (
    DOC_LINK_FIELD,
    RANGE_OP_GLYPH,
    check_doc_link_clause,
)
from trellis.stores.postgres.base import PostgresStoreBase

logger = structlog.get_logger(__name__)


def _alias_lock_key(source_system: str, raw_id: str) -> str:
    """Encode an alias tuple as PostgreSQL-safe advisory-lock text."""
    return json.dumps([source_system, raw_id], separators=(",", ":"))


def _edge_lock_key(source_id: str, target_id: str, edge_type: str) -> str:
    """Return the advisory-lock text for one logical edge.

    JSON-encoding (as ``_alias_lock_key`` does) keeps distinct triples
    distinct, and the ``"edge:"`` prefix keeps this text apart from
    ``_alias_lock_key``'s bare JSON arrays, which share the database-wide
    advisory-lock key space. Distinct texts can still collide once
    ``hashtextextended`` maps them to 64 bits; the odds are negligible,
    and the cost is a wait, or a deadlock Postgres detects and aborts.
    """
    return "edge:" + json.dumps(
        [source_id, target_id, edge_type], separators=(",", ":")
    )


def _contains_nul(value: str) -> bool:
    """True if ``value`` holds a raw NUL byte.

    PostgreSQL ``text`` columns can never store one: binding it raises
    ``psycopg.errors.DataError`` client-side, before any SQL reaches the
    server. A node, edge, or alias keyed on such a value can therefore
    never exist as a row here, so every reader and the deleter below
    answer "not found" for it instead of surfacing that driver error.
    """
    return "\x00" in value


def _lock_edge_keys(
    conn: psycopg.Connection, keys: Iterable[tuple[str, str, str]]
) -> None:
    """Take a transaction-scoped advisory lock on every distinct edge key.

    Locks are acquired in one sorted, de-duplicated order (sorted on the
    encoded lock key, not caller-supplied order) so two writers whose
    batches touch an overlapping set of edges in different orders can't
    deadlock: both converge on the same lock sequence, so the second
    writer blocks behind the first instead of forming a wait cycle.
    ``pg_advisory_xact_lock`` releases automatically at commit or
    rollback, same as :func:`_alias_lock_key`'s callers.
    """
    with conn.cursor() as cur:
        for lock_key in sorted({_edge_lock_key(*key) for key in keys}):
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (lock_key,),
            )


#: How many times ``delete_node`` runs a purge that PostgreSQL aborts as a
#: deadlock victim or on a serialization failure. The abort rolls the whole
#: purge back, so running it again is safe.
_PURGE_ATTEMPTS = 3

#: Name of the partial unique index that enforces one current (``valid_to
#: IS NULL``) row per ``node_id``. Matched against
#: ``exc.diag.constraint_name``, never the driver's message text, which
#: follows the server's ``lc_messages``.
_NODE_CURRENT_INDEX = "idx_nodes_current"

#: Attempts ``upsert_node`` makes when a concurrent writer of the same
#: ``node_id`` wins ``_NODE_CURRENT_INDEX``. One retry: the conflict
#: means that writer has committed, so the retry finds its row.
_NODE_WRITE_RACE_ATTEMPTS = 2


def _delete_until_none(
    cur: psycopg.Cursor[Any], sql: str, params: tuple[str, ...]
) -> int:
    """Repeat a DELETE until it removes no row; return the rows removed.

    Under READ COMMITTED each statement reads a fresh snapshot. A DELETE
    that waited on a writer's row lock re-checks only the row it waited
    for, so a version that writer inserted is invisible to that statement
    and visible to the next one. The loop ends at the first statement that
    finds no row: a writer that locks the newest version before the next
    statement reaches it adds one more, so sustained writers lengthen the
    loop, while a writer that reaches a row this transaction deleted waits
    for it to commit.
    """
    removed = 0
    while True:
        cur.execute(sql, params)
        if cur.rowcount <= 0:
            return removed
        removed += cur.rowcount


_CREATE_NODES = """\
CREATE TABLE IF NOT EXISTS nodes (
    version_id TEXT PRIMARY KEY,
    node_id TEXT NOT NULL,
    node_type TEXT NOT NULL,
    node_role TEXT NOT NULL DEFAULT 'semantic',
    generation_spec JSONB DEFAULT NULL,
    document_ids JSONB DEFAULT NULL,
    properties JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ DEFAULT NULL
)"""

# The columns every node SELECT reads, in the order ``_node_row_to_dict``
# maps them back by name. One list for both sides, so a query and the
# mapper cannot disagree about a slot. Never ``SELECT *``: a column added
# by ``ALTER TABLE ... ADD COLUMN`` lands last in the physical order, so
# on a migrated database ``*`` does not follow ``_CREATE_NODES``.
_NODE_COLUMNS: tuple[str, ...] = (
    "version_id",
    "node_id",
    "node_type",
    "node_role",
    "generation_spec",
    "document_ids",
    "properties",
    "created_at",
    "updated_at",
    "valid_from",
    "valid_to",
)


def _node_select_list(table_alias: str = "") -> str:
    """Render :data:`_NODE_COLUMNS` as a SELECT list, optionally qualified."""
    prefix = f"{table_alias}." if table_alias else ""
    return ", ".join(f"{prefix}{column}" for column in _NODE_COLUMNS)


# Additive migrations run after CREATE TABLE so upgrades from older
# schema versions pick up new columns without a rebuild.
_MIGRATE_ADD_NODE_ROLE = [
    # v2 → v3
    (
        "ALTER TABLE nodes "
        "ADD COLUMN IF NOT EXISTS node_role TEXT NOT NULL DEFAULT 'semantic'"
    ),
    "ALTER TABLE nodes ADD COLUMN IF NOT EXISTS generation_spec JSONB DEFAULT NULL",
    # v3 → v4: document_ids (Phase 4 of ADR planes-and-substrates).
    # Pre-existing rows stay NULL, which the read path surfaces as [].
    "ALTER TABLE nodes ADD COLUMN IF NOT EXISTS document_ids JSONB DEFAULT NULL",
]

_CREATE_EDGES = """\
CREATE TABLE IF NOT EXISTS edges (
    version_id TEXT PRIMARY KEY,
    edge_id TEXT NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    edge_type TEXT NOT NULL,
    properties JSONB NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ DEFAULT NULL,
    -- Provenance columns (Phase 3 of adr-graph-ontology §6.4 /
    -- item 2 of plan-self-improvement-program). NULL by default;
    -- ``confidence`` carries a CHECK constraint mirroring the
    -- schema-layer validator so out-of-range values fail at the
    -- DB boundary too.
    source_trace_id TEXT DEFAULT NULL,
    agent_id TEXT DEFAULT NULL,
    confidence DOUBLE PRECISION DEFAULT NULL
        CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0)),
    evidence_ref TEXT DEFAULT NULL,
    extractor_tier TEXT DEFAULT NULL
)"""

# Additive ALTERs for databases created against pre-v5 schemas. Each
# statement is idempotent (``IF NOT EXISTS``); the CHECK constraint on
# ``confidence`` is attached separately because ``IF NOT EXISTS`` on
# CHECK requires a NAME, and Postgres has no plain "add check if
# missing" form — we wrap it in a DO block so re-running is safe.
_MIGRATE_ADD_EDGE_PROVENANCE = [
    "ALTER TABLE edges ADD COLUMN IF NOT EXISTS source_trace_id TEXT DEFAULT NULL",
    "ALTER TABLE edges ADD COLUMN IF NOT EXISTS agent_id TEXT DEFAULT NULL",
    (
        "ALTER TABLE edges "
        "ADD COLUMN IF NOT EXISTS confidence DOUBLE PRECISION DEFAULT NULL"
    ),
    "ALTER TABLE edges ADD COLUMN IF NOT EXISTS evidence_ref TEXT DEFAULT NULL",
    "ALTER TABLE edges ADD COLUMN IF NOT EXISTS extractor_tier TEXT DEFAULT NULL",
    # CHECK constraint on confidence range. Wrapped in DO so re-running
    # against an already-migrated database is a no-op rather than a
    # "constraint already exists" error.
    """\
DO $$
BEGIN
    IF NOT EXISTS (
        SELECT 1 FROM pg_constraint WHERE conname = 'edges_confidence_range_check'
    ) THEN
        ALTER TABLE edges ADD CONSTRAINT edges_confidence_range_check
            CHECK (confidence IS NULL OR (confidence >= 0.0 AND confidence <= 1.0));
    END IF;
END$$""",
]

_CREATE_ENTITY_ALIASES = """\
CREATE TABLE IF NOT EXISTS entity_aliases (
    version_id TEXT PRIMARY KEY,
    alias_id TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    source_system TEXT NOT NULL,
    raw_id TEXT NOT NULL,
    raw_name TEXT DEFAULT NULL,
    match_confidence DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    is_primary BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL,
    valid_from TIMESTAMPTZ NOT NULL,
    valid_to TIMESTAMPTZ DEFAULT NULL
)"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_nodes_node_id ON nodes(node_id)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(node_type)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_role ON nodes(node_role)",
    "CREATE INDEX IF NOT EXISTS idx_nodes_valid ON nodes(valid_from, valid_to)",
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_nodes_current"
        " ON nodes(node_id) WHERE valid_to IS NULL"
    ),
    "CREATE INDEX IF NOT EXISTS idx_edges_edge_id ON edges(edge_id)",
    "CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id)",
    "CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id)",
    "CREATE INDEX IF NOT EXISTS idx_edges_type ON edges(edge_type)",
    ("CREATE INDEX IF NOT EXISTS idx_edges_valid ON edges(valid_from, valid_to)"),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_edges_current"
        " ON edges(edge_id) WHERE valid_to IS NULL"
    ),
    "CREATE INDEX IF NOT EXISTS idx_aliases_alias_id ON entity_aliases(alias_id)",
    "CREATE INDEX IF NOT EXISTS idx_aliases_entity_id ON entity_aliases(entity_id)",
    (
        "CREATE INDEX IF NOT EXISTS idx_aliases_source_raw"
        " ON entity_aliases(source_system, raw_id)"
    ),
    (
        "CREATE INDEX IF NOT EXISTS idx_aliases_valid"
        " ON entity_aliases(valid_from, valid_to)"
    ),
    (
        "CREATE UNIQUE INDEX IF NOT EXISTS idx_aliases_current"
        " ON entity_aliases(source_system, raw_id) WHERE valid_to IS NULL"
    ),
]


class PostgresGraphStore(PostgresStoreBase, GraphStore):
    """Postgres-backed graph store with SCD Type 2 temporal versioning."""

    STORE_NAME = "graph"

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(_CREATE_NODES)
            # Additive v3 migration: pick up node_role / generation_spec on
            # databases that were created against an older schema.
            for alter_sql in _MIGRATE_ADD_NODE_ROLE:
                cur.execute(alter_sql)
            cur.execute(_CREATE_EDGES)
            # Additive v5 migration: pick up provenance columns on
            # databases that were created against pre-v5 schemas. Each
            # ALTER is idempotent (``IF NOT EXISTS``); the CHECK on
            # ``confidence`` is guarded by a DO block.
            for alter_sql in _MIGRATE_ADD_EDGE_PROVENANCE:
                cur.execute(alter_sql)
            cur.execute(_CREATE_ENTITY_ALIASES)
            for idx_sql in _CREATE_INDEXES:
                cur.execute(idx_sql)

    # ------------------------------------------------------------------
    # Temporal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _temporal_filter(as_of: datetime | None, table_alias: str = "") -> str:
        prefix = f"{table_alias}." if table_alias else ""
        if as_of is None:
            return f"{prefix}valid_to IS NULL"
        return (
            f"{prefix}valid_from <= %s AND "
            f"({prefix}valid_to IS NULL OR {prefix}valid_to > %s)"
        )

    @staticmethod
    def _temporal_params(as_of: datetime | None) -> list[datetime]:
        if as_of is None:
            return []
        return [as_of, as_of]

    # ------------------------------------------------------------------
    # Nodes
    # ------------------------------------------------------------------

    def upsert_node(
        self,
        node_id: str | None,
        node_type: str,
        properties: dict[str, Any],
        *,
        node_role: str = "semantic",
        generation_spec: dict[str, Any] | None = None,
        document_ids: list[str] | None = None,
        commit: bool = True,  # noqa: ARG002
    ) -> str:
        validate_node_role_args(node_role, generation_spec)
        validate_document_ids(document_ids)

        if node_id is None:
            node_id = generate_ulid()

        properties_json = json.dumps(properties, allow_nan=False)
        generation_spec_json = (
            json.dumps(generation_spec, allow_nan=False)
            if generation_spec is not None
            else None
        )
        document_ids_json = (
            json.dumps(document_ids, allow_nan=False)
            if document_ids is not None
            else None
        )

        # Each attempt is one transaction on one pooled connection. Its
        # ``FOR UPDATE`` read does not keep two writers of the same node_id
        # from both reaching the INSERT (see
        # ``_fetch_current_node_for_update``), and the later INSERT raises a
        # ``UniqueViolation`` on ``_NODE_CURRENT_INDEX`` once the other
        # writer commits. One retry in a fresh transaction then finds that
        # writer's row and writes this version over it, as SQLite's single
        # writer would have.
        import psycopg.errors  # noqa: PLC0415

        for attempt in range(_NODE_WRITE_RACE_ATTEMPTS):
            try:
                with self._conn() as conn:
                    self._write_node_version(
                        conn,
                        node_id,
                        node_type,
                        node_role,
                        generation_spec_json,
                        document_ids_json,
                        properties_json,
                    )
            except psycopg.errors.UniqueViolation as exc:
                if getattr(exc.diag, "constraint_name", None) != _NODE_CURRENT_INDEX:
                    raise
                is_last_attempt = attempt == _NODE_WRITE_RACE_ATTEMPTS - 1
                logger.info(
                    "pg_node_write_race",
                    node_type=node_type,
                    attempt=attempt,
                    gave_up=is_last_attempt,
                )
                if is_last_attempt:
                    msg = (
                        "Node write conflicted with a concurrent writer on "
                        f"retry: {type(exc).__name__}"
                    )
                    raise StoreError(msg, store="graph") from exc
            else:
                return node_id
        # Unreachable: the loop above always either returns or raises.
        unreachable_msg = "unreachable"
        raise AssertionError(unreachable_msg)  # pragma: no cover

    def _write_node_version(
        self,
        conn: psycopg.Connection,
        node_id: str,
        node_type: str,
        node_role: str,
        generation_spec_json: str | None,
        document_ids_json: str | None,
        properties_json: str,
    ) -> None:
        """Write one node version on ``conn``: close the current row (if
        any) and insert the new one. One attempt — callers retry.
        """
        existing = self._fetch_current_node_for_update(conn, node_id)
        # Read the clock under the lock, so versions are stamped in the
        # order they commit.
        now = utc_now()
        if existing:
            check_node_role_immutable(node_id, existing, node_role)
            created_at = existing["created_at"]
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE nodes SET valid_to = %s"
                    " WHERE node_id = %s AND valid_to IS NULL",
                    (now, node_id),
                )
                version_id = generate_ulid()
                cur.execute(
                    """
                    INSERT INTO nodes
                        (version_id, node_id, node_type, node_role,
                         generation_spec, document_ids, properties,
                         created_at, updated_at, valid_from, valid_to)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    """,
                    (
                        version_id,
                        node_id,
                        node_type,
                        node_role,
                        generation_spec_json,
                        document_ids_json,
                        properties_json,
                        created_at,
                        now,
                        now,
                    ),
                )
        else:
            version_id = generate_ulid()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO nodes
                        (version_id, node_id, node_type, node_role,
                         generation_spec, document_ids, properties,
                         created_at, updated_at, valid_from, valid_to)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    """,
                    (
                        version_id,
                        node_id,
                        node_type,
                        node_role,
                        generation_spec_json,
                        document_ids_json,
                        properties_json,
                        now,
                        now,
                        now,
                    ),
                )

    def update_node_if_current(
        self,
        node_id: str,
        expected_valid_from: str,
        node_type: str,
        properties: dict[str, Any],
        *,
        node_role: str,
        generation_spec: dict[str, Any] | None = None,
        document_ids: list[str] | None = None,
    ) -> bool:
        validate_version_token(expected_valid_from)
        validate_node_role_args(node_role, generation_spec)
        validate_document_ids(document_ids)
        with self._conn() as conn:
            # ``FOR UPDATE`` waits out a concurrent UPDATE or DELETE of the
            # row and then re-reads it, so a writer that lost either race
            # sees the closed or purged version here and refuses.
            current = self._fetch_current_node_for_update(conn, node_id)
            if current is None or current["valid_from"] != expected_valid_from:
                return False
            check_node_role_immutable(node_id, current, node_role)
            # Read the clock under the lock, so versions are stamped in
            # the order they commit.
            now = utc_now()
            new_version: dict[str, Any] = {
                "version_id": generate_ulid(),
                "node_id": node_id,
                "node_type": node_type,
                "node_role": node_role,
                "generation_spec": (
                    json.dumps(generation_spec, allow_nan=False)
                    if generation_spec is not None
                    else None
                ),
                "document_ids": (
                    json.dumps(document_ids, allow_nan=False)
                    if document_ids is not None
                    else None
                ),
                "properties": json.dumps(properties, allow_nan=False),
                "created_at": current["created_at"],
                "updated_at": now,
                "valid_from": now,
                "valid_to": None,
            }
            with conn.cursor() as cur:
                cur.execute(
                    "UPDATE nodes SET valid_to = %s"
                    " WHERE node_id = %s AND valid_to IS NULL",
                    (now, node_id),
                )
                cur.execute(
                    f"INSERT INTO nodes ({', '.join(_NODE_COLUMNS)})"
                    f" VALUES ({', '.join(['%s'] * len(_NODE_COLUMNS))})",
                    tuple(new_version[column] for column in _NODE_COLUMNS),
                )
        return True

    def create_node_if_absent(
        self,
        node_id: str,
        node_type: str,
        properties: dict[str, Any],
        *,
        node_role: str = "semantic",
        generation_spec: dict[str, Any] | None = None,
        document_ids: list[str] | None = None,
    ) -> bool:
        validate_node_role_args(node_role, generation_spec)
        validate_document_ids(document_ids)
        now = utc_now()
        version: dict[str, Any] = {
            "version_id": generate_ulid(),
            "node_id": node_id,
            "node_type": node_type,
            "node_role": node_role,
            "generation_spec": (
                json.dumps(generation_spec, allow_nan=False)
                if generation_spec is not None
                else None
            ),
            "document_ids": (
                json.dumps(document_ids, allow_nan=False)
                if document_ids is not None
                else None
            ),
            "properties": json.dumps(properties, allow_nan=False),
            "created_at": now,
            "updated_at": now,
            "valid_from": now,
            "valid_to": None,
        }
        # ``_NODE_CURRENT_INDEX`` is the arbiter: of two writers that both see
        # no current row, the one that commits second inserts nothing, and
        # ``rowcount`` says which this call was.
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"INSERT INTO nodes ({', '.join(_NODE_COLUMNS)})"
                f" VALUES ({', '.join(['%s'] * len(_NODE_COLUMNS))})"
                " ON CONFLICT (node_id) WHERE valid_to IS NULL DO NOTHING",
                tuple(version[column] for column in _NODE_COLUMNS),
            )
            return bool(cur.rowcount == 1)

    def _fetch_current_node_for_update(
        self, conn: psycopg.Connection, node_id: str
    ) -> dict[str, Any] | None:
        """Read the current (valid_to IS NULL) node row on ``conn``, with
        ``FOR UPDATE`` so a concurrent writer of that row waits until this
        transaction ends.

        The lock does not stop two writers both inserting a current row.
        A new node_id has no row to lock, and under READ COMMITTED a writer
        that waited re-checks the row, finds it closed and skips it, and
        cannot see the version this transaction inserted: it reads no
        current version. ``upsert_node`` retries the loser of
        ``_NODE_CURRENT_INDEX``; ``update_node_if_current`` refuses.
        """
        with conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_node_select_list()}
                FROM nodes
                WHERE node_id = %s AND valid_to IS NULL
                FOR UPDATE
                """,
                (node_id,),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._node_row_to_dict(row)

    def upsert_nodes_bulk(self, nodes: list[dict[str, Any]]) -> list[str]:
        # ``executemany`` + a single commit, mirroring the SQLite bulk
        # fast path. The previous implementation looped ``upsert_node``
        # with a network-round-trip commit per row — every row paid for
        # one ``get_node`` SELECT, one INSERT (and one UPDATE if a prior
        # version existed), and a commit. Across managed Postgres (Neon)
        # those round trips dominate.
        #
        # Atomicity-of-validation contract: ``_pre_validate_nodes_bulk``
        # runs every per-row validator (including role immutability via
        # one bulk ``get_nodes_bulk``) before any write touches the DB.
        if not nodes:
            return []
        self._pre_validate_nodes_bulk(nodes)

        node_ids: list[str] = [spec.get("node_id") or generate_ulid() for spec in nodes]

        # Serialise every row before the transaction opens, so a bad value
        # raises while nothing is locked. ``created_at`` and the stamps need
        # the clock and the locked rows, so they are added inside it.
        row_prefixes: list[tuple[Any, ...]] = []
        for spec, nid in zip(nodes, node_ids, strict=True):
            generation_spec = spec.get("generation_spec")
            document_ids = spec.get("document_ids")
            row_prefixes.append(
                (
                    generate_ulid(),
                    nid,
                    spec["node_type"],
                    spec.get("node_role", "semantic"),
                    (
                        json.dumps(generation_spec, allow_nan=False)
                        if generation_spec is not None
                        else None
                    ),
                    json.dumps(document_ids, allow_nan=False)
                    if document_ids is not None
                    else None,
                    json.dumps(spec.get("properties") or {}, allow_nan=False),
                )
            )

        # No retry here, unlike ``upsert_node``. The ``FOR UPDATE`` below
        # waits out a concurrent writer of a row and then finds it closed,
        # without seeing the version that writer inserted, so that node is
        # written as new and conflicts on ``_NODE_CURRENT_INDEX``. A conflict
        # rolls the whole batch back, and the caller can re-run it.
        import psycopg.errors  # noqa: PLC0415

        try:
            with self._conn() as conn, conn.cursor() as cur:
                # Lock the current rows first, in node_id order so two
                # overlapping batches cannot deadlock, and read the clock
                # after the lock is granted: a stamp taken before the
                # transaction predates any version a concurrent writer
                # committed meanwhile, and the ``UPDATE`` below would close
                # that version with a ``valid_to`` earlier than its own
                # ``valid_from``. ``created_at`` carries forward from the
                # locked row, mirroring the single-row method.
                cur.execute(
                    "SELECT node_id, created_at FROM nodes"
                    " WHERE node_id = ANY(%s) AND valid_to IS NULL"
                    " ORDER BY node_id FOR UPDATE",
                    (node_ids,),
                )
                prior_created_at = {row[0]: row[1] for row in cur.fetchall()}
                now = utc_now()
                if prior_created_at:
                    cur.execute(
                        "UPDATE nodes SET valid_to = %s "
                        "WHERE node_id = ANY(%s) AND valid_to IS NULL",
                        (now, list(prior_created_at)),
                    )
                cur.executemany(
                    """
                    INSERT INTO nodes
                        (version_id, node_id, node_type, node_role,
                         generation_spec, document_ids, properties,
                         created_at, updated_at, valid_from, valid_to)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    """,
                    [
                        (*prefix, prior_created_at.get(prefix[1], now), now, now)
                        for prefix in row_prefixes
                    ],
                )
        except psycopg.errors.UniqueViolation as exc:
            if getattr(exc.diag, "constraint_name", None) != _NODE_CURRENT_INDEX:
                raise
            msg = (
                "Bulk node write conflicted with a concurrent writer: "
                f"{type(exc).__name__}"
            )
            raise StoreError(msg, store="graph") from exc
        return node_ids

    def get_node(
        self,
        node_id: str,
        as_of: datetime | None = None,
    ) -> dict[str, Any] | None:
        if _contains_nul(node_id):
            return None
        temporal = self._temporal_filter(as_of)
        params: list[Any] = [node_id, *self._temporal_params(as_of)]
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_node_select_list()}
                FROM nodes
                WHERE node_id = %s AND {temporal}
                """,
                params,
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._node_row_to_dict(row)

    def get_nodes_bulk(
        self,
        node_ids: list[str],
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        if not node_ids:
            return []
        # Use ANY(%s) for list-based IN queries
        temporal = self._temporal_filter(as_of)
        params: list[Any] = [node_ids, *self._temporal_params(as_of)]
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_node_select_list()}
                FROM nodes
                WHERE node_id = ANY(%s) AND {temporal}
                """,
                params,
            )
            rows = cur.fetchall()
        return [self._node_row_to_dict(row) for row in rows]

    def get_node_history(self, node_id: str) -> list[dict[str, Any]]:
        if _contains_nul(node_id):
            return []
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_node_select_list()}
                FROM nodes
                WHERE node_id = %s
                ORDER BY valid_from DESC
                """,
                (node_id,),
            )
            rows = cur.fetchall()
        return [self._node_row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Aliases
    # ------------------------------------------------------------------

    def upsert_alias(
        self,
        entity_id: str,
        source_system: str,
        raw_id: str,
        *,
        raw_name: str | None = None,
        match_confidence: float = 1.0,
        is_primary: bool = False,
    ) -> str:
        # Hold one connection across the resolve+update+insert so the
        # SCD-2 close-and-reinsert is transactionally consistent.
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (_alias_lock_key(source_system, raw_id),),
                )
            # Read the clock under the lock, so versions are stamped in the
            # order they commit.
            now = utc_now()
            existing = self._resolve_alias_for_update(conn, source_system, raw_id)
            if existing:
                alias_id = existing["alias_id"]
                created_at = existing["created_at"]
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE entity_aliases SET valid_to = %s"
                        " WHERE alias_id = %s AND valid_to IS NULL",
                        (now, alias_id),
                    )
            else:
                alias_id = generate_ulid()
                created_at = now

            version_id = generate_ulid()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO entity_aliases
                        (version_id, alias_id, entity_id, source_system,
                         raw_id, raw_name, match_confidence, is_primary,
                         created_at, updated_at, valid_from, valid_to)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                    """,
                    (
                        version_id,
                        alias_id,
                        entity_id,
                        source_system,
                        raw_id,
                        raw_name,
                        match_confidence,
                        is_primary,
                        created_at,
                        now,
                        now,
                    ),
                )
        return str(alias_id)

    def bind_alias_if_absent(
        self,
        entity_id: str,
        source_system: str,
        raw_id: str,
        *,
        raw_name: str | None = None,
        match_confidence: float = 1.0,
        is_primary: bool = False,
        stale_owner_name_key: str | None = None,
    ) -> AliasBindResult:
        """Atomically claim the current-alias key or replace a stale owner."""
        alias_id = generate_ulid()
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (_alias_lock_key(source_system, raw_id),),
            )
            # Read the clock under the lock, so versions are stamped in the
            # order they commit.
            now = utc_now()
            cur.execute(
                """
                INSERT INTO entity_aliases
                    (version_id, alias_id, entity_id, source_system,
                     raw_id, raw_name, match_confidence, is_primary,
                     created_at, updated_at, valid_from, valid_to)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NULL)
                ON CONFLICT (source_system, raw_id) WHERE valid_to IS NULL
                DO NOTHING
                RETURNING alias_id, entity_id
                """,
                (
                    generate_ulid(),
                    alias_id,
                    entity_id,
                    source_system,
                    raw_id,
                    raw_name,
                    match_confidence,
                    is_primary,
                    now,
                    now,
                    now,
                ),
            )
            inserted = cur.fetchone()
            if inserted is not None:
                return AliasBindResult(
                    status=AliasBindStatus.BOUND,
                    alias_id=str(inserted[0]),
                    entity_id=str(inserted[1]),
                )
            cur.execute(
                """
                SELECT version_id, alias_id, entity_id, created_at
                FROM entity_aliases
                WHERE source_system = %s AND raw_id = %s AND valid_to IS NULL
                FOR UPDATE
                """,
                (source_system, raw_id),
            )
            winner_row = cur.fetchone()
            if winner_row is None:
                msg = "Alias claim conflicted but no current winner was readable"
                raise RuntimeError(msg)
            winner = str(winner_row[2])
            if winner != entity_id and stale_owner_name_key is not None:
                owner_row = self._share_lock_current_node_properties(cur, winner)
                if owner_row is None:
                    # Nothing read does not yet mean no owner. A concurrent
                    # write that closed the owner's row and committed while
                    # the read above waited leaves it closed on recheck, and
                    # the version that write inserted is not visible to the
                    # same statement. A new statement sees it. Only a second
                    # empty read means the owner has no current row.
                    owner_row = self._share_lock_current_node_properties(cur, winner)
                owner_name = None
                if owner_row is not None:
                    properties = owner_row[0]
                    if isinstance(properties, str):
                        properties = json.loads(properties)
                    if isinstance(properties, dict):
                        owner_name = properties.get("name")
                owner_key = (
                    normalize_entity_name(owner_name)
                    if isinstance(owner_name, str)
                    else ""
                )
                if owner_key != stale_owner_name_key:
                    cur.execute(
                        """
                        UPDATE entity_aliases
                        SET valid_to = %s
                        WHERE version_id = %s AND valid_to IS NULL
                        """,
                        (now, winner_row[0]),
                    )
                    cur.execute(
                        """
                        INSERT INTO entity_aliases
                            (version_id, alias_id, entity_id, source_system,
                             raw_id, raw_name, match_confidence, is_primary,
                             created_at, updated_at, valid_from, valid_to)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s,
                                %s, %s, %s, NULL)
                        """,
                        (
                            generate_ulid(),
                            winner_row[1],
                            entity_id,
                            source_system,
                            raw_id,
                            raw_name,
                            match_confidence,
                            is_primary,
                            winner_row[3],
                            now,
                            now,
                        ),
                    )
                    return AliasBindResult(
                        status=AliasBindStatus.REBOUND,
                        alias_id=str(winner_row[1]),
                        entity_id=entity_id,
                    )
            return AliasBindResult(
                status=(
                    AliasBindStatus.ALREADY_BOUND
                    if winner == entity_id
                    else AliasBindStatus.CONFLICT
                ),
                alias_id=str(winner_row[1]),
                entity_id=winner,
            )

    @staticmethod
    def _share_lock_current_node_properties(
        cur: psycopg.Cursor, node_id: str
    ) -> tuple[Any, ...] | None:
        """Read a node's current ``properties`` row on ``cur`` with
        ``FOR SHARE``, so a concurrent writer of that row waits for this
        transaction. One statement: a row closed while it waited reads as
        ``None``.
        """
        cur.execute(
            """
            SELECT properties
            FROM nodes
            WHERE node_id = %s AND valid_to IS NULL
            FOR SHARE
            """,
            (node_id,),
        )
        row: tuple[Any, ...] | None = cur.fetchone()
        return row

    def _resolve_alias_for_update(
        self,
        conn: psycopg.Connection,
        source_system: str,
        raw_id: str,
    ) -> dict[str, Any] | None:
        """Read the current alias row on ``conn`` with ``FOR UPDATE``.

        See ``_fetch_current_node_for_update`` for the row-lock rationale.
        """
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT version_id, alias_id, entity_id,
                       source_system, raw_id, raw_name,
                       match_confidence, is_primary,
                       created_at, updated_at, valid_from, valid_to
                FROM entity_aliases
                WHERE source_system = %s AND raw_id = %s AND valid_to IS NULL
                FOR UPDATE
                """,
                (source_system, raw_id),
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._alias_row_to_dict(row)

    def resolve_alias(
        self,
        source_system: str,
        raw_id: str,
        as_of: datetime | None = None,
    ) -> dict[str, Any] | None:
        temporal = self._temporal_filter(as_of)
        params: list[Any] = [source_system, raw_id, *self._temporal_params(as_of)]
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT version_id, alias_id, entity_id,
                       source_system, raw_id, raw_name,
                       match_confidence, is_primary,
                       created_at, updated_at, valid_from, valid_to
                FROM entity_aliases
                WHERE source_system = %s AND raw_id = %s AND {temporal}
                """,
                params,
            )
            row = cur.fetchone()
        if row is None:
            return None
        return self._alias_row_to_dict(row)

    def get_aliases(
        self,
        entity_id: str,
        source_system: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        if _contains_nul(entity_id):
            return []
        conditions = ["entity_id = %s"]
        params: list[Any] = [entity_id]
        if source_system:
            conditions.append("source_system = %s")
            params.append(source_system)
        conditions.append(self._temporal_filter(as_of))
        params.extend(self._temporal_params(as_of))
        where_clause = " AND ".join(conditions)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT version_id, alias_id, entity_id,
                       source_system, raw_id, raw_name,
                       match_confidence, is_primary,
                       created_at, updated_at, valid_from, valid_to
                FROM entity_aliases
                WHERE {where_clause}
                ORDER BY source_system, raw_id
                """,
                params,
            )
            rows = cur.fetchall()
        return [self._alias_row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------

    def upsert_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        properties: dict[str, Any] | None = None,
        *,
        commit: bool = True,  # noqa: ARG002
        source_trace_id: str | None = None,
        agent_id: str | None = None,
        confidence: float | None = None,
        evidence_ref: str | None = None,
        extractor_tier: str | None = None,
    ) -> str:
        # Validate provenance up-front so the SQL never sees an
        # out-of-range confidence or unknown extractor_tier. Mirrors
        # the schema-layer validation in :class:`trellis.schemas.graph.Edge`.
        extractor_tier = normalize_edge_provenance(
            source_trace_id=source_trace_id,
            agent_id=agent_id,
            confidence=confidence,
            evidence_ref=evidence_ref,
            extractor_tier=extractor_tier,
        )["extractor_tier"]

        properties_json = json.dumps(properties or {}, allow_nan=False)

        # Single connection for the read+write so the SCD-2 close-and-
        # reinsert is transactional. ``FOR UPDATE`` alone does NOT
        # serialize two concurrent upserts of the same edge tuple: on a
        # miss (no current row yet, or the row another writer just
        # closed) there is nothing for it to lock, so both writers can
        # mint their own edge_id and both commit a current row. What
        # actually serializes this is the ``pg_advisory_xact_lock`` taken
        # below, on the logical key, before the read — the same idiom
        # ``upsert_alias`` uses on the alias key.
        with self._conn() as conn:
            _lock_edge_keys(conn, [(source_id, target_id, edge_type)])
            # Read the clock under the lock, so versions are stamped in the
            # order they commit.
            now = utc_now()
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT edge_id, created_at FROM edges
                    WHERE source_id = %s AND target_id = %s AND edge_type = %s
                      AND valid_to IS NULL
                    FOR UPDATE
                    """,
                    (source_id, target_id, edge_type),
                )
                row = cur.fetchone()

            if row:
                edge_id: str = row[0]
                # Carry created_at forward from the version being closed,
                # matching upsert_edges_bulk and the Bolt store's coalesce
                # (contract: test_upsert_edge_carries_created_at_forward): a
                # re-upsert is a new version of the same logical edge, not a
                # new edge.
                created_at = row[1]
                with conn.cursor() as cur:
                    cur.execute(
                        "UPDATE edges SET valid_to = %s"
                        " WHERE edge_id = %s AND valid_to IS NULL",
                        (now, edge_id),
                    )
                    version_id = generate_ulid()
                    cur.execute(
                        """
                        INSERT INTO edges
                            (version_id, edge_id, source_id, target_id, edge_type,
                             properties, created_at, valid_from, valid_to,
                             source_trace_id, agent_id, confidence,
                             evidence_ref, extractor_tier)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL,
                                %s, %s, %s, %s, %s)
                        """,
                        (
                            version_id,
                            edge_id,
                            source_id,
                            target_id,
                            edge_type,
                            properties_json,
                            created_at,
                            now,
                            source_trace_id,
                            agent_id,
                            confidence,
                            evidence_ref,
                            extractor_tier,
                        ),
                    )
            else:
                edge_id = generate_ulid()
                version_id = generate_ulid()
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        INSERT INTO edges
                            (version_id, edge_id, source_id, target_id, edge_type,
                             properties, created_at, valid_from, valid_to,
                             source_trace_id, agent_id, confidence,
                             evidence_ref, extractor_tier)
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL,
                                %s, %s, %s, %s, %s)
                        """,
                        (
                            version_id,
                            edge_id,
                            source_id,
                            target_id,
                            edge_type,
                            properties_json,
                            now,
                            now,
                            source_trace_id,
                            agent_id,
                            confidence,
                            evidence_ref,
                            extractor_tier,
                        ),
                    )

        return edge_id

    def upsert_edges_bulk(self, edges: list[dict[str, Any]]) -> list[str]:
        # ``executemany`` + single commit, same shape as
        # ``upsert_nodes_bulk``. Postgres' single-row ``upsert_edge``
        # doesn't validate endpoints; the bulk method tightens that
        # contract so callers can rely on it across backends.
        self._validate_bulk_required_keys(
            edges, ("source_id", "target_id", "edge_type"), "upsert_edges_bulk"
        )
        self._pre_validate_edges_bulk(edges)
        if not edges:
            return []

        unique_endpoints = {spec["source_id"] for spec in edges} | {
            spec["target_id"] for spec in edges
        }
        existing_nodes = {
            row["node_id"] for row in self.get_nodes_bulk(list(unique_endpoints))
        }
        for i, spec in enumerate(edges):
            if spec["source_id"] not in existing_nodes:
                msg = (
                    f"upsert_edges_bulk[{i}]: source "
                    f"{spec['source_id']!r} has no current version"
                )
                raise ValueError(msg)
            if spec["target_id"] not in existing_nodes:
                msg = (
                    f"upsert_edges_bulk[{i}]: target "
                    f"{spec['target_id']!r} has no current version"
                )
                raise ValueError(msg)

        # Pull existing current edges in one shot, keyed by source.
        # The indexed ``idx_edges_source`` covers the lookup; client-
        # side post-filtering on the (source, target, edge_type)
        # triplet is cheap at this scale. ``_pre_validate_edges_bulk``
        # already rejected in-batch duplicate triplets.
        triplets = {
            (spec["source_id"], spec["target_id"], spec["edge_type"]) for spec in edges
        }
        sources = {spec["source_id"] for spec in edges}
        # Single connection for the bulk pre-fetch + UPDATE + INSERT so
        # the SCD-2 close-and-reinsert is transactional across all edges
        # in this batch. Two overlapping batches are serialized by the
        # advisory locks below, taken on every triplet's logical key in
        # one sorted, de-duplicated order before the pre-fetch — sorted
        # so two batches that share edges in different orders converge
        # on the same lock sequence instead of deadlocking.
        with self._conn() as conn:
            _lock_edge_keys(conn, triplets)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT edge_id, source_id, target_id, edge_type, created_at
                    FROM edges
                    WHERE source_id = ANY(%s) AND valid_to IS NULL
                    """,
                    (list(sources),),
                )
                existing_edges: dict[tuple[str, str, str], tuple[Any, ...]] = {
                    (r[1], r[2], r[3]): r
                    for r in cur.fetchall()
                    if (r[1], r[2], r[3]) in triplets
                }

            now = utc_now()
            edge_ids: list[str] = []
            insert_rows: list[tuple[Any, ...]] = []
            for i, spec in enumerate(edges):
                key = (spec["source_id"], spec["target_id"], spec["edge_type"])
                prior = existing_edges.get(key)
                if prior is not None:
                    edge_id = str(prior[0])
                    created_at = prior[4]
                else:
                    edge_id = generate_ulid()
                    created_at = now
                edge_ids.append(edge_id)
                try:
                    prov = normalize_edge_provenance(**extract_edge_provenance(spec))
                except (ValueError, TypeError) as exc:
                    msg = f"upsert_edges_bulk[{i}]: {exc}"
                    raise type(exc)(msg) from exc
                insert_rows.append(
                    (
                        generate_ulid(),
                        edge_id,
                        spec["source_id"],
                        spec["target_id"],
                        spec["edge_type"],
                        json.dumps(spec.get("properties") or {}, allow_nan=False),
                        created_at,
                        now,
                        prov["source_trace_id"],
                        prov["agent_id"],
                        prov["confidence"],
                        prov["evidence_ref"],
                        prov["extractor_tier"],
                    )
                )

            with conn.cursor() as cur:
                if existing_edges:
                    cur.execute(
                        "UPDATE edges SET valid_to = %s "
                        "WHERE edge_id = ANY(%s) AND valid_to IS NULL",
                        (now, [str(prior[0]) for prior in existing_edges.values()]),
                    )
                cur.executemany(
                    """
                    INSERT INTO edges
                        (version_id, edge_id, source_id, target_id, edge_type,
                         properties, created_at, valid_from, valid_to,
                         source_trace_id, agent_id, confidence,
                         evidence_ref, extractor_tier)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, NULL,
                            %s, %s, %s, %s, %s)
                    """,
                    insert_rows,
                )
        return edge_ids

    def get_edges(
        self,
        node_id: str,
        direction: str = "both",
        edge_type: str | None = None,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        if _contains_nul(node_id):
            return []
        conditions: list[str] = []
        params: list[Any] = []

        if direction in ("outgoing", "both"):
            conditions.append("source_id = %s")
            params.append(node_id)
        if direction in ("incoming", "both"):
            conditions.append("target_id = %s")
            params.append(node_id)

        where_clause = " OR ".join(conditions)

        if edge_type:
            where_clause = f"({where_clause}) AND edge_type = %s"
            params.append(edge_type)

        temporal = self._temporal_filter(as_of)
        where_clause = f"({where_clause}) AND {temporal}"
        params.extend(self._temporal_params(as_of))

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT version_id, edge_id, source_id, target_id, edge_type,
                       properties, created_at, valid_from, valid_to,
                       source_trace_id, agent_id, confidence,
                       evidence_ref, extractor_tier
                FROM edges WHERE {where_clause}
                """,
                params,
            )
            rows = cur.fetchall()
        return [self._edge_row_to_dict(row) for row in rows]

    # ------------------------------------------------------------------
    # Subgraph (recursive CTE)
    # ------------------------------------------------------------------

    def get_subgraph(
        self,
        seed_ids: list[str],
        depth: int = 2,
        edge_types: list[str] | None = None,
        as_of: datetime | None = None,
    ) -> dict[str, Any]:
        validate_subgraph_depth(depth)
        if not seed_ids:
            return {"nodes": [], "edges": []}

        node_temporal = self._temporal_filter(as_of, "n")
        node_temporal_params = self._temporal_params(as_of)
        edge_temporal = self._temporal_filter(as_of, "e")
        edge_temporal_params = self._temporal_params(as_of)

        # Edge type filter
        edge_filter = ""
        edge_params: list[Any] = []
        if edge_types:
            edge_filter = "AND e.edge_type = ANY(%s)"
            edge_params = [edge_types]

        # ``COLLATE "C"`` orders ids by code point, as SQLite and the Bolt
        # backends do. The column's own collation reorders ids that differ in
        # case or punctuation, and the graph axis keeps a prefix of this order (#966).
        query = f"""
        WITH RECURSIVE traversal(node_id, depth) AS (
            SELECT n.node_id, 0 FROM nodes n
            WHERE n.node_id = ANY(%s)
              AND {node_temporal}

            UNION

            SELECT
                CASE
                    WHEN e.source_id = t.node_id THEN e.target_id
                    ELSE e.source_id
                END AS node_id,
                t.depth + 1
            FROM traversal t
            JOIN edges e ON (e.source_id = t.node_id OR e.target_id = t.node_id)
                AND {edge_temporal}
                {edge_filter}
            WHERE t.depth < %s
        ),
        unique_nodes AS (
            SELECT node_id, MIN(depth) AS min_depth
            FROM traversal
            GROUP BY node_id
        )
        SELECT {_node_select_list("n")}
        FROM unique_nodes un
        JOIN nodes n ON n.node_id = un.node_id AND {node_temporal}
        ORDER BY un.min_depth, n.node_id COLLATE "C"
        """

        params: list[Any] = [
            seed_ids,
            *node_temporal_params,  # base case temporal
            *edge_temporal_params,  # recursive case temporal
            *edge_params,
            depth,
            *node_temporal_params,  # final JOIN temporal
        ]
        # Hold one connection across both fetches so the node + edge
        # snapshot is consistent (no rows added between the two reads).
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                node_rows = cur.fetchall()

            collected_nodes: list[dict[str, Any]] = []
            node_id_set: set[str] = set()
            for row in node_rows:
                node = self._node_row_to_dict(row)
                node_id_set.add(node["node_id"])
                collected_nodes.append(node)

            collected_edges: list[dict[str, Any]] = []
            if node_id_set:
                node_list = list(node_id_set)
                edge_temporal_frag = self._temporal_filter(as_of)

                edge_query = f"""
                SELECT version_id, edge_id, source_id, target_id, edge_type,
                       properties, created_at, valid_from, valid_to,
                       source_trace_id, agent_id, confidence,
                       evidence_ref, extractor_tier
                FROM edges
                WHERE source_id = ANY(%s)
                  AND target_id = ANY(%s)
                  AND {edge_temporal_frag}
                """
                eq_params: list[Any] = [
                    node_list,
                    node_list,
                    *self._temporal_params(as_of),
                ]
                if edge_types:
                    edge_query += " AND edge_type = ANY(%s)"
                    eq_params.append(edge_types)

                with conn.cursor() as cur:
                    cur.execute(edge_query, eq_params)
                    edge_rows = cur.fetchall()
                collected_edges = [self._edge_row_to_dict(row) for row in edge_rows]

        logger.debug(
            "subgraph_fetched",
            seed_count=len(seed_ids),
            depth=depth,
            nodes_found=len(collected_nodes),
            edges_found=len(collected_edges),
        )

        return {"nodes": collected_nodes, "edges": collected_edges}

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        node_type: str | None = None,
        properties: dict[str, Any] | None = None,
        limit: int = 50,
        as_of: datetime | None = None,
    ) -> list[dict[str, Any]]:
        temporal = self._temporal_filter(as_of)
        conditions = [temporal]
        params: list[Any] = list(self._temporal_params(as_of))

        if node_type:
            conditions.append("node_type = %s")
            params.append(node_type)

        complex_filters: dict[str, Any] = {}
        if properties:
            for key, value in properties.items():
                if isinstance(value, str | int | float | bool):
                    conditions.append("properties->>%s = %s")
                    params.extend([key, str(value)])
                elif value is None:
                    conditions.append("properties->>%s IS NULL")
                    params.append(key)
                else:
                    complex_filters[key] = value

        where_clause = " AND ".join(conditions)
        params.append(limit)

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                SELECT {_node_select_list()}
                FROM nodes
                WHERE {where_clause}
                ORDER BY created_at DESC
                LIMIT %s
                """,
                params,
            )
            rows = cur.fetchall()

        results: list[dict[str, Any]] = []
        for row in rows:
            node = self._node_row_to_dict(row)
            if complex_filters:
                props = node["properties"]
                if not all(props.get(k) == v for k, v in complex_filters.items()):
                    continue
            results.append(node)
        return results

    # ------------------------------------------------------------------
    # Delete
    # ------------------------------------------------------------------

    def delete_node(self, node_id: str) -> bool:
        """Purge the node, running the purge again when PostgreSQL aborts it.

        Each DELETE repeats until it removes nothing, so a version written
        by a transaction the DELETE waited on is removed too. A purge that
        locks rows in the opposite order to another purge or a writer can be
        aborted as the deadlock victim. The abort rolls the purge back whole,
        so it runs again, at most ``_PURGE_ATTEMPTS`` times in all, and a run
        that finds the node already purged returns ``False``.

        Raises :class:`StoreError` naming the node and the error's type when
        every attempt is aborted, and at once on any other database error.
        A lost connection is not retried: the purge may have committed, and
        a second run would report it as ``False``.
        """
        if _contains_nul(node_id):
            return False

        import psycopg  # noqa: PLC0415

        aborted: psycopg.Error | None = None
        for attempt in range(1, _PURGE_ATTEMPTS + 1):
            try:
                with self._conn() as conn, conn.cursor() as cur:
                    _delete_until_none(
                        cur,
                        "DELETE FROM edges WHERE source_id = %s OR target_id = %s",
                        (node_id, node_id),
                    )
                    _delete_until_none(
                        cur,
                        "DELETE FROM entity_aliases WHERE entity_id = %s",
                        (node_id,),
                    )
                    removed = _delete_until_none(
                        cur, "DELETE FROM nodes WHERE node_id = %s", (node_id,)
                    )
            except (
                psycopg.errors.DeadlockDetected,
                psycopg.errors.SerializationFailure,
            ) as exc:
                aborted = exc
                logger.warning(
                    "node_delete_aborted",
                    node_id=node_id,
                    attempt=attempt,
                    attempts=_PURGE_ATTEMPTS,
                    error_type=type(exc).__name__,
                )
                continue
            except psycopg.Error as exc:
                msg = f"Purge of node {node_id} failed: {type(exc).__name__}"
                raise StoreError(msg, store="graph") from exc
            if removed > 0:
                logger.debug("node_deleted", node_id=node_id)
            return removed > 0
        msg = (
            f"Purge of node {node_id} was aborted in each of {_PURGE_ATTEMPTS} "
            f"attempts: {type(aborted).__name__}"
        )
        raise StoreError(msg, store="graph") from aborted

    def delete_edge(self, edge_id: str) -> bool:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM edges WHERE edge_id = %s", (edge_id,))
            deleted = bool(cur.rowcount > 0)
        if deleted:
            logger.debug("edge_deleted", edge_id=edge_id)
        return deleted

    # ------------------------------------------------------------------
    # Counts
    # ------------------------------------------------------------------

    def count_nodes(self) -> int:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM nodes WHERE valid_to IS NULL")
            row = cur.fetchone()
        assert row is not None
        return int(row[0])

    @staticmethod
    def _node_search_where(search: str | None) -> tuple[str, list[Any]]:
        """Current nodes matching GET /graph/search's ``q``, and the params.

        The one predicate behind :meth:`count_nodes_by_type` and
        :meth:`search_nodes`, so the type chips sum to the list's total.
        """
        where = "valid_to IS NULL"
        params: list[Any] = []
        if search:
            where += (
                " AND (properties->>'name' ILIKE %s ESCAPE '\\'"
                " OR node_id ILIKE %s ESCAPE '\\'"
                " OR node_type ILIKE %s ESCAPE '\\')"
            )
            pattern = node_search_like_pattern(search)
            params = [pattern, pattern, pattern]
        return where, params

    def count_nodes_by_type(self, *, search: str | None = None) -> dict[str, int]:
        where, params = self._node_search_where(search)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT node_type, COUNT(*) FROM nodes"
                f" WHERE {where} GROUP BY node_type",
                params,
            )
            rows = cur.fetchall()
        return {str(row[0]): int(row[1]) for row in rows}

    def search_nodes(
        self,
        *,
        search: str | None = None,
        node_type: str | None = None,
        sort: str = "created_at",
        descending: bool = True,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[dict[str, Any]], int]:
        validate_node_search_args(sort=sort, limit=limit, offset=offset)
        where, params = self._node_search_where(search)
        if node_type:
            where += " AND node_type = %s"
            params.append(node_type)
        sort_col = {
            "name": "properties->>'name'",
            "node_type": "node_type",
        }.get(sort, "created_at")
        sort_dir = "DESC" if descending else "ASC"
        # The node_id tie-break is ``COLLATE "C"`` for the same reason as in
        # ``get_subgraph`` (#966).
        # Both reads share one pooled connection, but under the default READ
        # COMMITTED isolation each statement takes its own snapshot, so a
        # write landing between them can make the count disagree with the
        # page.
        with self._conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT COUNT(*) FROM nodes WHERE {where}",
                    params,
                )
                count_row = cur.fetchone()
            with conn.cursor() as cur:
                cur.execute(
                    f"SELECT {_node_select_list()} FROM nodes"
                    f" WHERE {where}"
                    f" ORDER BY {sort_col} {sort_dir},"
                    f' node_id COLLATE "C" {sort_dir}'
                    " LIMIT %s OFFSET %s",
                    [*params, limit, offset],
                )
                rows = cur.fetchall()
        assert count_row is not None
        return [self._node_row_to_dict(row) for row in rows], int(count_row[0])

    def count_edges(self) -> int:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM edges WHERE valid_to IS NULL")
            row = cur.fetchone()
        assert row is not None
        return int(row[0])

    # ------------------------------------------------------------------
    # Canonical DSL — Phase 2 compiler
    # ------------------------------------------------------------------

    def execute_node_query(self, query: Any) -> list[dict[str, Any]]:
        """Compile :class:`NodeQuery` to a Postgres SELECT and run it.

        * ``node_type`` / ``node_role`` / ``node_id``: ``eq``, ``in``,
          ``exists`` and the range ops compare the column; ``contains``
          is refused.
        * ``document_ids``: ``exists`` only.
        * ``properties.<key>``: ``eq`` / ``in`` by JSONB containment
          (``@>``), ``exists`` by key existence (``?``), ``contains`` by
          membership of the array at the key, and the range ops compare
          the value cast to ``numeric``. Every op binds the key.
        """
        sql, params = self._compile_node_query(query)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._node_row_to_dict(row) for row in rows]

    def _compile_node_query(self, query: Any) -> tuple[str, list[Any]]:
        """Pure compile step — returns (sql, params). No I/O."""
        where_parts: list[str] = [self._temporal_filter(query.as_of)]
        params: list[Any] = list(self._temporal_params(query.as_of))
        for clause in query.filters:
            frag, p = self._compile_clause_postgres(clause)
            where_parts.append(frag)
            params.extend(p)
        sql = (
            f"SELECT {_node_select_list()} FROM nodes WHERE "
            + " AND ".join(where_parts)
            + " ORDER BY created_at DESC LIMIT %s"
        )
        params.append(query.limit)
        return sql, params

    @staticmethod
    def _compile_clause_postgres(clause: Any) -> tuple[str, list[Any]]:
        """Translate one node-side :class:`FilterClause` to a Postgres WHERE fragment.

        Top-level columns (``node_type`` / ``node_role`` / ``node_id``)
        compile to direct ``=`` / ``IN`` / ``IS NOT NULL`` predicates.

        ``properties.<key>`` paths use the JSONB containment operator
        (``@>``) for ``eq`` / ``in`` so the comparison is *type-aware*
        — ``properties->>'tier' = '1'`` would compare the TEXT
        rendering, which silently reinterprets ints, floats and bools.
        Containment matches the full JSON value at the path.
        ``exists`` uses the JSONB key-existence operator (``?``).
        """
        check_doc_link_clause(clause.field, clause.op)
        if clause.field.startswith("properties."):
            return PostgresGraphStore._compile_properties_clause(clause)
        column = PostgresGraphStore._field_to_column(clause.field)
        return PostgresGraphStore._render_top_level_clause(column, clause)

    @staticmethod
    def _render_top_level_clause(column: str, clause: Any) -> tuple[str, list[Any]]:
        """Render a Postgres WHERE fragment for a top-level column clause."""
        op = clause.op
        if op == "eq":
            return f"{column} = %s", [clause.value]
        if op == "in":
            placeholders = ", ".join("%s" for _ in clause.value)
            return f"{column} IN ({placeholders})", list(clause.value)
        if op == "exists":
            return f"{column} IS NOT NULL", []
        if op == "contains":
            # Top-level columns are scalar TEXT (node_type / edge
            # provenance columns etc.), not JSONB arrays — ``contains``
            # against them is nonsense.  Reject explicitly to match the
            # SQLite path's error rather than silently degrade.
            msg = (
                f"FilterClause op='contains' requires a 'properties.<key>' "
                f"path; got {clause.field!r}.  Top-level columns are "
                "scalar TEXT, not JSONB arrays."
            )
            raise ValueError(msg)
        sql_op = RANGE_OP_GLYPH.get(op)
        if sql_op is None:
            msg = f"Unknown filter op {clause.op!r}"
            raise ValueError(msg)
        return f"{column} {sql_op} %s", [clause.value]

    @staticmethod
    def _compile_properties_clause(clause: Any) -> tuple[str, list[Any]]:
        key = clause.field.split(".", 1)[1]
        if clause.op == "eq":
            return "properties @> %s::jsonb", [json.dumps({key: clause.value})]
        if clause.op == "in":
            ors = " OR ".join("properties @> %s::jsonb" for _ in clause.value)
            return (
                f"({ors})",
                [json.dumps({key: v}) for v in clause.value],
            )
        if clause.op == "exists":
            return "properties ? %s", [key]
        if clause.op == "contains":
            # ``contains`` asks: is the scalar value a member of the
            # JSON array at ``properties->key``?  JSONB's ``@>``
            # array-contains-primitive exception applies ONLY at the
            # top level — ``'{"a": ["x"]}' @> '{"a": "x"}'`` is FALSE.
            # At nested levels structure must match, so the scalar must
            # be wrapped in an array: ``{"key": [value]}``.  The
            # ``jsonb_typeof`` guard keeps scalar-valued properties from
            # ever matching (``'{"a": "x"}' @> '{"a": ["x"]}'`` is
            # already false, but the guard documents the list-only
            # contract and protects against future shape drift).  The
            # key and the value JSON are bound as parameters, as every
            # ``properties.<key>`` op binds its key: psycopg would read
            # a ``%`` in a spliced key as placeholder syntax.
            return (
                (
                    "(jsonb_typeof(properties->%s) = 'array' "
                    "AND properties @> %s::jsonb)"
                ),
                [key, json.dumps({key: [clause.value]})],
            )
        sql_op = RANGE_OP_GLYPH.get(clause.op)
        if sql_op is not None:
            # JSON-path range comparisons need the JSONB ``->>`` text
            # extraction plus a numeric cast.  We can't know the dtype
            # statically; coerce to ``NUMERIC`` since the consumer
            # asking ``properties.confidence < ?`` is by construction
            # asking a numeric question.  String range filters on
            # ``properties.<key>`` are not in scope today.
            return (
                f"(properties->>%s)::numeric {sql_op} %s",
                [key, clause.value],
            )
        msg = f"Unknown filter op {clause.op!r}"
        raise ValueError(msg)

    @staticmethod
    def _field_to_column(field: str) -> str:
        if field in {"node_type", "node_role", "node_id", DOC_LINK_FIELD}:
            # ``document_ids`` is a JSONB array column rather than a
            # scalar; ``check_doc_link_clause`` has already narrowed the
            # op to ``exists``, which renders as ``IS NOT NULL`` the
            # same way it does for the scalar columns.
            return field
        msg = f"Unsupported DSL field path: {field!r}"
        raise ValueError(msg)

    # --------------------------------------------------------------
    # Edge-side DSL — Phase 2 of plan-provenance-columns.md
    # --------------------------------------------------------------

    def execute_edge_query(self, query: Any) -> list[dict[str, Any]]:
        """Compile :class:`EdgeQuery` to a Postgres SELECT.

        Allowed field paths mirror the SQLite backend:
        edge columns (``edge_type`` / ``source_id`` / ``target_id`` /
        ``edge_id``), provenance columns, or ``properties.<key>``.

        Range ops route to ``column <op> %s``; out-of-range values
        pass through (caller business).
        """
        sql, params = self._compile_edge_query(query)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()
        return [self._edge_row_to_dict(row) for row in rows]

    def _compile_edge_query(self, query: Any) -> tuple[str, list[Any]]:
        """Pure compile step for :class:`EdgeQuery`."""
        where_parts: list[str] = [self._temporal_filter(query.as_of)]
        params: list[Any] = list(self._temporal_params(query.as_of))
        for clause in query.filters:
            frag, p = self._compile_edge_clause_postgres(clause)
            where_parts.append(frag)
            params.extend(p)
        sql = (
            "SELECT * FROM edges WHERE "
            + " AND ".join(where_parts)
            + " ORDER BY created_at DESC LIMIT %s"
        )
        params.append(query.limit)
        return sql, params

    @staticmethod
    def _compile_edge_clause_postgres(clause: Any) -> tuple[str, list[Any]]:
        """Translate one edge-side :class:`FilterClause` for Postgres."""
        if clause.field.startswith("properties."):
            return PostgresGraphStore._compile_properties_clause(clause)
        column = PostgresGraphStore._edge_field_to_column(clause.field)
        return PostgresGraphStore._render_top_level_clause(column, clause)

    @staticmethod
    def _edge_field_to_column(field: str) -> str:
        if field in EDGE_TOP_LEVEL_COLUMNS:
            return field
        msg = f"Unsupported DSL edge field path: {field!r}"
        raise ValueError(msg)

    # ------------------------------------------------------------------
    # Compaction (Gap 4.2 — SCD2 retention)
    # ------------------------------------------------------------------

    _COMPACTABLE_TABLES = ("nodes", "edges", "entity_aliases")

    def compact_versions(
        self,
        before: datetime,
        *,
        dry_run: bool = False,
        event_log: EventLog | None = None,
    ) -> CompactionReport:
        start_ns = time.monotonic_ns()
        counts: dict[str, int] = {}
        range_valid_to: list[datetime] = []

        with self._conn() as conn, conn.cursor() as cur:
            for table in self._COMPACTABLE_TABLES:
                cur.execute(
                    f"SELECT COUNT(*) AS cnt, "
                    f"MIN(valid_to) AS oldest, MAX(valid_to) AS newest "
                    f"FROM {table} "
                    f"WHERE valid_to IS NOT NULL AND valid_to < %s",
                    (before,),
                )
                row = cur.fetchone()
                count = int(row[0]) if row is not None else 0
                counts[table] = count
                if count > 0 and row is not None:
                    if row[1] is not None:
                        range_valid_to.append(row[1])
                    if row[2] is not None:
                        range_valid_to.append(row[2])
                if count > 0 and not dry_run:
                    cur.execute(
                        f"DELETE FROM {table} "
                        f"WHERE valid_to IS NOT NULL AND valid_to < %s",
                        (before,),
                    )

        report = CompactionReport(
            before=before,
            nodes_compacted=counts.get("nodes", 0),
            edges_compacted=counts.get("edges", 0),
            aliases_compacted=counts.get("entity_aliases", 0),
            oldest_compacted_valid_to=min(range_valid_to) if range_valid_to else None,
            newest_compacted_valid_to=max(range_valid_to) if range_valid_to else None,
            dry_run=dry_run,
            duration_ms=max((time.monotonic_ns() - start_ns) // 1_000_000, 0),
        )
        logger.info(
            "graph_versions_compacted",
            before=before.isoformat(),
            dry_run=dry_run,
            nodes=report.nodes_compacted,
            edges=report.edges_compacted,
            aliases=report.aliases_compacted,
            duration_ms=report.duration_ms,
        )
        if event_log is not None:
            event_log.emit(
                EventType.GRAPH_VERSIONS_COMPACTED,
                source="graph_store",
                payload=report.model_dump(mode="json"),
            )
        return report

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_iso(val: Any) -> str | None:
        """Convert a datetime-like value to ISO string."""
        if val is None:
            return None
        if hasattr(val, "isoformat"):
            return str(val.isoformat())
        return str(val)

    @classmethod
    def _node_row_to_dict(cls, row: tuple[Any, ...]) -> dict[str, Any]:
        # Read by name from the row a ``_node_select_list()`` query
        # returned. ``strict=True`` makes a SELECT whose column count
        # differs from ``_NODE_COLUMNS`` raise here; before it, a missing
        # column shifted every later field one slot and the isinstance
        # fallbacks below dropped the misplaced values without a sound.
        col = dict(zip(_NODE_COLUMNS, row, strict=True))
        gen_spec_raw = col["generation_spec"]
        if gen_spec_raw is None:
            generation_spec: dict[str, Any] | None = None
        elif isinstance(gen_spec_raw, str):
            generation_spec = json.loads(gen_spec_raw)
        elif isinstance(gen_spec_raw, dict):
            generation_spec = gen_spec_raw
        else:
            generation_spec = None

        doc_ids_raw = col["document_ids"]
        if doc_ids_raw is None:
            document_ids: list[str] = []
        elif isinstance(doc_ids_raw, str):
            document_ids = json.loads(doc_ids_raw) or []
        elif isinstance(doc_ids_raw, list):
            document_ids = doc_ids_raw
        else:
            document_ids = []

        props_raw = col["properties"]
        if isinstance(props_raw, str):
            props = json.loads(props_raw)
        elif isinstance(props_raw, dict):
            props = props_raw
        else:
            props = {}

        return {
            "node_id": col["node_id"],
            "node_type": col["node_type"],
            "node_role": col["node_role"] or "semantic",
            "generation_spec": generation_spec,
            "document_ids": document_ids,
            "properties": props,
            "created_at": cls._to_iso(col["created_at"]),
            "updated_at": cls._to_iso(col["updated_at"]),
            "valid_from": cls._to_iso(col["valid_from"]),
            "valid_to": cls._to_iso(col["valid_to"]),
        }

    @classmethod
    def _edge_row_to_dict(cls, row: tuple[Any, ...]) -> dict[str, Any]:
        # Row layout (v5 — added provenance columns at indices 9-13):
        # 0 version_id, 1 edge_id, 2 source_id, 3 target_id, 4 edge_type,
        # 5 properties, 6 created_at, 7 valid_from, 8 valid_to,
        # 9 source_trace_id, 10 agent_id, 11 confidence,
        # 12 evidence_ref, 13 extractor_tier.
        # Older row tuples (length 9 — pre-v5 callers built rows by hand
        # without the provenance trailing columns) read back as None for
        # each provenance field, mirroring the SQLite tolerance pattern.
        props_raw = row[5]
        if isinstance(props_raw, str):
            props = json.loads(props_raw)
        elif isinstance(props_raw, dict):
            props = props_raw
        else:
            props = {}

        result: dict[str, Any] = {
            "edge_id": row[1],
            "source_id": row[2],
            "target_id": row[3],
            "edge_type": row[4],
            "properties": props,
            "created_at": cls._to_iso(row[6]),
            "valid_from": cls._to_iso(row[7]),
            "valid_to": cls._to_iso(row[8]),
        }
        # Provenance columns are v5 additive. Tolerate shorter row
        # tuples from callers that pre-date the SELECT extension.
        for i, field in enumerate(EDGE_PROVENANCE_FIELDS, start=9):
            result[field] = row[i] if len(row) > i else None
        return result

    @classmethod
    def _alias_row_to_dict(cls, row: tuple[Any, ...]) -> dict[str, Any]:
        return {
            "alias_id": row[1],
            "entity_id": row[2],
            "source_system": row[3],
            "raw_id": row[4],
            "raw_name": row[5],
            "match_confidence": row[6],
            "is_primary": row[7],
            "created_at": cls._to_iso(row[8]),
            "updated_at": cls._to_iso(row[9]),
            "valid_from": cls._to_iso(row[10]),
            "valid_to": cls._to_iso(row[11]),
        }
