"""Dataclasses and identity helpers for corpus ingestion."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, TypeAlias

#: Separator between a parent document id and its chunk suffix. Chunk doc
#: ids are ``f"{parent_doc_id}{CHUNK_ID_SEPARATOR}{index}"``.
#:
#: This marker is the repo's chunk discriminator. **Who filters on it is a
#: rule, not a roster**, and the rule is:
#:
#:     A surface that hands back *whole document rows* excludes chunks by
#:     default. A surface that feeds the pack budget keeps them, because
#:     there the chunk is the retrievable unit and the excerpt is what the
#:     budget prices.
#:
#: Stated as a rule because the roster form has now been wrong twice in
#: three changes. It first said "the explore/documents views filter chunk
#: rows by this marker", which was false — ``GET /api/v1/documents``
#: applied no filter at all and served 740 of 1,317 rows as fragments
#: (#385). The enumeration that replaced it listed only the
#: ``list_documents`` callers, so it omitted every
#: :meth:`~trellis.stores.base.document.DocumentStore.search` caller —
#: including a second unfiltered REST surface, ``GET /api/v1/search``
#: (#396). A list of call sites is a snapshot of one commit; both times it
#: was already stale in the commit that wrote it.
#:
#: ``tests/unit/test_chunk_visibility_rule.py`` holds the rule up, and it is
#: worth being exact about how much it can hold. The pack half is enforced
#: directly: :class:`~trellis.retrieve.strategies.KeywordSearch` must keep
#: returning chunk rows, so a future "cleanup" cannot quietly cost the pack
#: its retrievable unit. The whole-row half is enforced *one step short* of
#: the rule — every ``search`` / ``list_documents`` call the scan detects in
#: :mod:`trellis_api.routes` and :mod:`trellis_cli` must **name**
#: ``include_chunks``, not necessarily set it to ``False``, because a walker
#: living in those packages that needs chunk rows is a correct caller. What
#: it buys is that a new whole-row surface cannot inherit a default nobody
#: chose, which is how both #385 and #396 happened. "The scan detects" is
#: also load-bearing: it matches on receiver name, so a document store
#: reached through a receiver not named ``*store*`` slips it.
#:
#: The mechanism is ``include_chunks`` on ``list_documents`` / ``search`` /
#: ``count``, always pushed into SQL. ``list_documents`` and ``count`` take
#: the whole standalone ``WHERE`` from
#: :func:`~trellis.stores.base.document.chunk_exclusion_clause`; ``search``
#: already has a ``WHERE`` (the full-text match), so it appends
#: ``doc_id NOT LIKE`` to its own condition list with
#: :func:`~trellis.stores.base.document.chunk_id_like_pattern` — the same
#: predicate, spelled for a different clause structure. Never a filter over
#: the returned page: ``LIMIT`` is applied after the predicate,
#: so pushing down refills the page with real documents whereas a post-hoc
#: filter yields a short one the caller cannot tell from the end of the
#: data. It defaults to ``True`` at the store, so a caller that does not
#: name it keeps seeing every row — which is what the reindex, resync,
#: retention and classify walkers need, chunks being what carry the
#: embeddings.
#:
#: Code that reads the marker directly rather than through the store flag
#: uses :func:`is_chunk_doc_id` (or, to roll a chunk id up to its parent
#: instead of dropping it, :func:`chunk_parent_id`). Both match the exact
#: shape :func:`chunk_doc_id` mints, ``<parent>#chunk-<digits>``, not the
#: substring the SQL ``LIKE`` above can only spell. ``grep`` finds those;
#: this comment deliberately no longer tries to.
CHUNK_ID_SEPARATOR = "#chunk-"

#: Actions the sync plan can assign to a walked file.
FileAction = Literal["new", "update", "skip", "move"]


def corpus_doc_id(source_system: str, relpath: str) -> str:
    """Stable document id for a corpus file.

    ``corpus:<source_system>:<sha1(relpath)>`` — stable across runs and
    independent of content, so edits re-use the same row (ADR §4). The
    human-readable path travels in ``metadata.source_path``.
    """
    digest = hashlib.sha1(  # noqa: S324 - identity, not security
        relpath.encode()
    ).hexdigest()
    return f"corpus:{source_system}:{digest}"


def corpus_id_prefix(source_system: str) -> str:
    """Doc-id prefix shared by every document of one corpus source."""
    return f"corpus:{source_system}:"


def chunk_doc_id(parent_doc_id: str, index: int) -> str:
    """Doc id of chunk *index* of *parent_doc_id*."""
    return f"{parent_doc_id}{CHUNK_ID_SEPARATOR}{index}"


def chunk_parent_id(doc_id: str) -> str | None:
    """Parent doc id of *doc_id*, or ``None`` if it is not a minted chunk id.

    Matches exactly the shape :func:`chunk_doc_id` mints,
    ``<parent><CHUNK_ID_SEPARATOR><digits>``, split at the *last* separator so
    a parent that itself contains ``#chunk-`` rolls up whole. A substring test
    took any caller-named id such as ``notes#chunk-intro`` for a chunk of
    ``notes``; a reader that acts on that (the class prior's chunk scope
    withholds by the parent's form) would act on a document that is no
    chunk's child. An id that is exactly ``<x>#chunk-<digits>`` is still read
    as a chunk: nothing in the id tells it from a minted one, which is why a
    caller may not name a document that way (:func:`reserved_chunk_doc_id_message`).
    """
    parent, separator, index = doc_id.rpartition(CHUNK_ID_SEPARATOR)
    if parent and separator and index.isascii() and index.isdigit():
        return parent
    return None


def is_chunk_doc_id(doc_id: str) -> bool:
    """``True`` iff *doc_id* has the shape of a chunk id :func:`chunk_doc_id` mints."""
    return chunk_parent_id(doc_id) is not None


def reserved_chunk_doc_id_message(field: str, doc_id: str) -> str:
    """The refusal text for a caller-chosen ``doc_id`` in the minted chunk shape.

    Only corpus ingestion writes ``<parent>#chunk-<digits>`` rows, and every
    reader takes that shape for a chunk, so a document a caller named that way
    is read as a fragment of another (#1008): left out of whole-document
    listings and skipped by every reader that rolls a chunk up to its parent.
    ``field`` names where the caller supplied it (``evidence.doc_id``,
    ``evidence_id``).
    """
    return (
        f"{field} {doc_id!r} has the shape of a chunk id "
        f"(<parent>{CHUNK_ID_SEPARATOR}<digits>), which only corpus ingestion "
        "writes; name the document without that suffix"
    )


@dataclass
class SyncRecord:
    """One document to sync, as produced by a source reader.

    The record-oriented seam between a *reader* (file walker, conversation
    export parser, future REST bulk route) and the shared idempotent sync
    core (:func:`trellis.ingest_corpus.sync.sync_records`). A reader is
    responsible only for turning its source into these; every write
    decision (new/update/skip/move, chunking, embedding, events) is the
    core's.
    """

    #: Stable document id — the reader owns the id scheme
    #: (``corpus:<sys>:<sha1(relpath)>``, ``conversation:<sys>:<uuid>``…).
    doc_id: str
    #: Human-readable source locator stored as ``metadata.source_path``
    #: and shown in the run report (a relpath, a conversation title…).
    source_key: str
    #: Full document content, stored verbatim on the parent row.
    content: str
    #: Reader-extracted metadata (frontmatter, conversation fields…).
    handler_metadata: dict[str, Any] = field(default_factory=dict)
    #: Non-fatal reader findings surfaced in the run report.
    warnings: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ChunkSpan:
    """One chunk of a parent document, as a span into its content.

    ``start``/``end`` index the parent's content string; the chunk's
    stored content is exactly ``parent_content[start:end]``, so spans
    are reproducible from the parent row alone.
    """

    index: int
    start: int
    end: int


@dataclass
class FileOutcome:
    """Per-file result (or dry-run plan entry) of a sync run."""

    relpath: str
    doc_id: str
    action: FileAction
    chunk_count: int = 0
    #: Doc id the content previously lived under, for ``action="move"``.
    moved_from: str | None = None
    #: Chunk docs actually (re-)written — differs from ``chunk_count``
    #: when an edit leaves some chunks byte-identical.
    chunks_written: int = 0

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": self.relpath,
            "doc_id": self.doc_id,
            "action": self.action,
            "chunks": self.chunk_count,
        }
        if self.moved_from is not None:
            payload["moved_from"] = self.moved_from
        return payload


@dataclass(frozen=True)
class SourceUnverified:
    """A prune candidate whose source could not be checked (#633).

    Prune deletes a document only when its source is *verifiably* gone. A
    source it could not look at — an unreadable directory, a broken path,
    an export that was not read whole — is not evidence of absence, so the
    candidate is kept and reported under
    :attr:`CorpusSyncReport.prune_withheld` with this ``detail``.
    """

    #: Why the source could not be checked, for the operator.
    detail: str


#: What a :data:`PruneCheck` says about one prune candidate's source:
#: ``"vanished"`` (delete it), ``"present"`` (keep it), or
#: :class:`SourceUnverified` (keep it and report it as withheld).
SourceState: TypeAlias = Literal["vanished", "present"] | SourceUnverified

#: The source-specific verdict ``sync_records`` asks about each prune
#: candidate, called with its ``doc_id`` and stored metadata. Passing one is
#: what turns prune on; ``None`` means no prune.
PruneCheck: TypeAlias = Callable[[str, Mapping[str, Any]], SourceState]


@dataclass
class CorpusSyncReport:
    """Full report of one ``sync_corpus`` run."""

    root: str
    source_system: str
    dry_run: bool
    prune: bool
    files: list[FileOutcome] = field(default_factory=list)
    #: Walked files that pass ``include`` but no handler supports (reported,
    #: never ingested). Paths the walker skips (see
    #: :mod:`trellis.ingest_corpus.walker`) never appear here.
    unsupported: list[str] = field(default_factory=list)
    #: Parent doc ids deleted (or, on dry runs, that would be deleted)
    #: because their source is verifiably gone. Only populated with ``prune``.
    pruned: list[dict[str, Any]] = field(default_factory=list)
    #: Prune candidates kept because their source could not be checked
    #: (#633): ``{doc_id, source_path, detail}``. Non-empty means the prune
    #: did not finish, and the CLI exits 5 with ``status: "partial"``.
    prune_withheld: list[dict[str, Any]] = field(default_factory=list)
    #: Non-fatal findings: near-duplicate pairs, unreadable files and
    #: directories, malformed frontmatter. Each entry has a ``kind`` key.
    warnings: list[dict[str, Any]] = field(default_factory=list)
    #: Entities created by the optional ``--extract`` pass this run.
    entities_extracted: int = 0
    #: Edges created by the optional ``--extract`` pass this run.
    edges_extracted: int = 0
    #: Documents the ``--extract`` pass left alone because they are labelled
    #: above ``internal``: the entities it would mint carry no label.
    extraction_skipped_labelled: int = 0
    #: Documents and chunks stored without a vector row because the egress gate
    #: kept them off the embedder (``egress_withheld``): labelled above
    #: ``internal`` while ``embeddings.local`` is not declared true. Keyword and
    #: graph retrieval still find them. A fact about what is stored.
    embed_skipped_egress_withheld: int = 0
    #: Stored without a vector row because a store could not be asked for the
    #: label (``egress_unreadable``). A fault a later sync may clear.
    embed_skipped_egress_unreadable: int = 0
    #: Parent rows whose stored ``signal_quality = "noise"`` this run's tags
    #: would have lifted, and the write kept (on a dry run, would keep; #1456).
    demotions_kept: int = 0

    def counts(self) -> dict[str, int]:
        by_action = {"new": 0, "update": 0, "skip": 0, "move": 0}
        for outcome in self.files:
            by_action[outcome.action] += 1
        return {
            "files_seen": len(self.files),
            "ingested": by_action["new"],
            "updated": by_action["update"],
            "moved": by_action["move"],
            "skipped_unchanged": by_action["skip"],
            "skipped_unsupported": len(self.unsupported),
            "pruned": len(self.pruned),
            "prune_withheld": len(self.prune_withheld),
            "chunks_written": sum(o.chunks_written for o in self.files),
            "entities_extracted": self.entities_extracted,
            "edges_extracted": self.edges_extracted,
            "extraction_skipped_labelled": self.extraction_skipped_labelled,
            "embed_skipped_egress_withheld": self.embed_skipped_egress_withheld,
            "embed_skipped_egress_unreadable": self.embed_skipped_egress_unreadable,
            "demotions_kept": self.demotions_kept,
            "warnings": len(self.warnings),
        }

    def to_payload(self) -> dict[str, Any]:
        """JSON-ready shape shared by the CLI and the summary event."""
        return {
            "root": self.root,
            "source_system": self.source_system,
            "dry_run": self.dry_run,
            "prune": self.prune,
            "counts": self.counts(),
            "files": [o.to_payload() for o in self.files],
            "unsupported": list(self.unsupported),
            "pruned": list(self.pruned),
            "prune_withheld": list(self.prune_withheld),
            "warnings": list(self.warnings),
        }
