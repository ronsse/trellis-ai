"""PgVectorStore — PostgreSQL + pgvector backed vector store."""

from __future__ import annotations

import json
from typing import Any

import structlog

from trellis.errors import ConfigError
from trellis.stores.base.vector import VectorStore, as_float_list
from trellis.stores.postgres.base import PostgresStoreBase

logger = structlog.get_logger(__name__)

try:
    import psycopg

    HAS_PSYCOPG = True
except ImportError:
    HAS_PSYCOPG = False

try:
    from pgvector.psycopg import register_vector

    HAS_PGVECTOR = True
except ImportError:
    HAS_PGVECTOR = False


def _format_vector(vec: list[float]) -> str:
    # pgvector's psycopg dumper only adapts numpy.ndarray; a plain Python list
    # gets sent as a Postgres array (e.g. smallint[]) and the ::vector cast
    # then fails with "cannot cast smallint[] to vector". Formatting as the
    # vector text literal lets the cast succeed without pulling in numpy.
    from trellis.stores.base.vector import format_vector_literal  # noqa: PLC0415

    return format_vector_literal(vec)


def _provision_vector_extension(dsn: str) -> None:
    """Create pgvector before pooled connections register its type."""
    try:
        with psycopg.connect(dsn) as conn, conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
    except psycopg.Error as exc:
        msg = (
            "PgVectorStore could not provision the required PostgreSQL "
            "vector extension before opening its connection pool. Connect "
            "as the database owner or an administrator and run "
            "`CREATE EXTENSION vector;`, then retry."
        )
        raise ConfigError(msg, setting="stores.vector.dsn") from exc


class PgVectorStore(PostgresStoreBase, VectorStore):
    """PostgreSQL + pgvector backed vector store with HNSW indexing.

    Parameters
    ----------
    dsn:
        PostgreSQL connection string (e.g. ``"postgresql://user:pass@host/db"``).
    dimensions:
        Dimensionality of stored vectors. Defaults to 1536 (OpenAI ada-002).
    """

    STORE_NAME = "vector"

    def __init__(self, dsn: str, dimensions: int = 1536) -> None:
        if not HAS_PSYCOPG:
            msg = (
                "psycopg is required for PgVectorStore. "
                "Install it with: pip install psycopg[binary]"
            )
            raise ImportError(msg)
        if not HAS_PGVECTOR:
            msg = (
                "pgvector is required for PgVectorStore. "
                "Install it with: pip install pgvector"
            )
            raise ImportError(msg)

        self._dimensions = dimensions
        _provision_vector_extension(dsn)
        # ``register_vector`` adapts the ``vector`` type so psycopg can
        # round-trip Python lists / numpy arrays without our own casts.
        # Each pooled connection needs the adapter registered, hence the
        # ``on_connect`` hook.
        super().__init__(dsn, on_connect=register_vector)

    # ------------------------------------------------------------------
    # Schema
    # ------------------------------------------------------------------

    def _init_schema(self) -> None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS vectors (
                    item_id    TEXT PRIMARY KEY,
                    embedding  vector({self._dimensions}),
                    metadata   JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    created_at TIMESTAMPTZ DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_vectors_embedding
                    ON vectors USING hnsw (embedding vector_cosine_ops)
                """
            )
            # pgvector columns carry a fixed dimension. ``CREATE TABLE
            # IF NOT EXISTS`` is a no-op against an existing table, so a
            # caller that constructs the store with a different
            # ``dimensions`` value than the column was provisioned with
            # will silently inherit the old dim and crash on the first
            # ``upsert`` with ``DataException: expected N dimensions,
            # not M``. Fail fast at construction with an actionable
            # message instead. ``format_type(atttypid, atttypmod)``
            # returns the column's full pgvector type literal
            # (``vector(3)`` etc.) which we parse for the dim.
            cur.execute(
                """
                SELECT format_type(atttypid, atttypmod)
                FROM pg_attribute
                WHERE attrelid = 'vectors'::regclass
                  AND attname = 'embedding'
                  AND NOT attisdropped
                """
            )
            row = cur.fetchone()
        if row is None:
            return
        existing_type = str(row[0])
        # Format is ``vector(N)``; pull N out and compare. If parsing
        # fails (unexpected format from a future pgvector release),
        # skip the check rather than block construction.
        try:
            existing_dim = int(existing_type.split("(", 1)[1].rstrip(")"))
        # GUARD: future pgvector releases may change the type-literal
        # format; skipping the dim-check is safer than refusing to
        # construct the store (a real dim mismatch will still fail
        # loud on the first upsert with DataException).
        except (IndexError, ValueError):
            return
        if existing_dim != self._dimensions:
            msg = (
                f"pgvector ``vectors.embedding`` column was provisioned at "
                f"dimensions={existing_dim} but this store was constructed "
                f"with dimensions={self._dimensions}. pgvector columns "
                f"carry a fixed dim and CREATE TABLE IF NOT EXISTS is a "
                f"no-op against the existing table. Either pass "
                f"dimensions={existing_dim} to match what's there, or "
                f"DROP TABLE vectors and let this store recreate it at "
                f"dimensions={self._dimensions} (destroys existing data)."
            )
            raise ValueError(msg)

    def reset_storage(self) -> None:
        """Drop the ``vectors`` table and recreate it empty.

        The DROP and the recreate are separate pooled transactions: the
        recreate is ``_init_schema``, which opens its own. This is the
        body that used to sit inline in
        ``trellis_api.routes.admin.reset_vectors``, driving ``self._conn``
        from outside the package (#512).
        """
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS vectors")
        self._init_schema()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def dimensions(self) -> int | None:
        """The width this store was constructed with.

        Never ``None``: a pgvector column carries a fixed dimension and
        ``vectors.embedding`` is created at this one. ``_init_schema``
        also *checks* it against an existing column and refuses on a
        mismatch — but that check is skipped when the column's type
        literal will not parse, so this is the constructor's number
        rather than a reading of the live column.
        """
        return self._dimensions

    def upsert(
        self,
        item_id: str,
        vector: list[float],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        # The column is ``vector(N)`` so the server rejects a mismatch
        # anyway — as ``psycopg.errors.DataError``, mid-INSERT, naming
        # neither this store nor the constructor argument that set N.
        # Checked here so the width this backend *declares* and the width
        # it *accepts* are one fact, refused the way the two other
        # dimension-pinning backends refuse it (``Neo4jVectorStore`` and
        # ``ArcadeDBVectorStore`` both raise ``ValueError`` from their own
        # upsert) and the way ``VectorStore.upsert_bulk`` has always
        # documented.
        if len(vector) != self._dimensions:
            msg = (
                f"vector has {len(vector)} dimensions but store was "
                f"configured for {self._dimensions}"
            )
            raise ValueError(msg)
        meta_json = json.dumps(metadata or {}, allow_nan=False)
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vectors (item_id, embedding, metadata)
                VALUES (%s, %s::vector, %s::jsonb)
                ON CONFLICT (item_id)
                DO UPDATE SET embedding  = EXCLUDED.embedding,
                              metadata   = EXCLUDED.metadata
                """,
                (item_id, _format_vector(vector), meta_json),
            )

    def upsert_bulk(self, items: list[dict[str, Any]]) -> None:
        # Network-bound but no UNWIND-style batching here — simple
        # loop. Bulk method exists for API symmetry with Neo4j (which
        # has its own UNWIND override). Pre-validates keys so missing
        # fields surface as ValueError-with-index instead of KeyError
        # mid-loop, then rejects within-batch duplicate item_ids so
        # the contract matches the network-bound backends.
        self._validate_bulk_required_keys(items, ("item_id", "vector"), "upsert_bulk")
        self._pre_validate_bulk_item_ids(items)
        for spec in items:
            self.upsert(
                item_id=spec["item_id"],
                vector=spec["vector"],
                metadata=spec.get("metadata"),
            )

    def query(
        self,
        vector: list[float],
        top_k: int = 10,
        filters: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        where_clauses: list[str] = []
        filter_params: list[Any] = []
        if filters:
            for key, value in filters.items():
                where_clauses.append("metadata @> %s::jsonb")
                filter_params.append(json.dumps({key: value}))

        where_sql = ""
        if where_clauses:
            where_sql = "WHERE " + " AND ".join(where_clauses)

        sql = f"""
            SELECT item_id,
                   1 - (embedding <=> %s::vector) AS score,
                   metadata
            FROM vectors
            {where_sql}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """

        formatted = _format_vector(vector)
        # Param order must match placeholder order: SELECT vector, then filter
        # JSONs (in WHERE), then ORDER BY vector, then LIMIT.
        params: list[Any] = [formatted, *filter_params, formatted, top_k]

        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(sql, params)
            rows = cur.fetchall()

        return [
            {
                "item_id": row[0],
                "score": float(row[1]),
                "metadata": row[2] if isinstance(row[2], dict) else json.loads(row[2]),
            }
            for row in rows
        ]

    def get(self, item_id: str) -> dict[str, Any] | None:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT item_id, embedding, metadata
                FROM vectors WHERE item_id = %s
                """,
                (item_id,),
            )
            row = cur.fetchone()

        if row is None:
            return None

        vec = as_float_list(row[1])
        meta = row[2] if isinstance(row[2], dict) else json.loads(row[2])
        return {
            "item_id": row[0],
            "vector": vec,
            "dimensions": len(vec),
            "metadata": meta,
        }

    def delete(self, item_id: str) -> bool:
        # A PostgreSQL ``text`` column can never hold a raw NUL byte: binding
        # one raises ``psycopg.errors.DataError`` client-side before any SQL
        # reaches the server. No row keyed on such a value can exist here,
        # so "nothing to delete" is the exact answer, not a driver error.
        if "\x00" in item_id:
            return False
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute(
                "DELETE FROM vectors WHERE item_id = %s",
                (item_id,),
            )
            return bool(cur.rowcount > 0)

    def count(self) -> int:
        with self._conn() as conn, conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM vectors")
            row = cur.fetchone()
        return int(row[0]) if row else 0
