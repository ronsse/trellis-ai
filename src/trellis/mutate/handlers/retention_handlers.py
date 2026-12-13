"""The ``retention.prune``, ``retention.restore`` and ``retention.archive`` handlers."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.document_write import is_redaction_tombstone, put_document
from trellis.core.hashing import content_hash
from trellis.core.precedent_document import is_promoted_precedent_document
from trellis.core.vector_metadata import resolve_vector_store
from trellis.errors import ValidationError
from trellis.mutate.commands import HANDLER_OUTCOME_KEY, OUTCOME_LEFT_ALONE, Command
from trellis.mutate.handlers._common import (
    _LINKED_SIGNAL_LIMIT,
    _current_lifecycle_state,
    _rewrite_current_node,
    _sync_vector_lifecycle,
)
from trellis.mutate.overwrite_record import content_digest
from trellis.mutate.retention import (
    ARCHIVED_STATE,
    CURRENT_STATE,
    MAX_DOCUMENTS_SCANNED,
    MAX_ENTITIES_SCANNED,
    ResolutionReport,
    RetentionCandidate,
    RetentionCriteria,
    resolve_candidates,
)
from trellis.mutate.sensitivity_floor import (
    visible_document,
    visible_node,
    visible_row,
)
from trellis.retrieve.lifecycle import declared_successor, is_archived
from trellis.schemas.classification import LIFECYCLE_KEY, Lifecycle
from trellis.stores.base.event_log import EventType
from trellis.stores.base.graph import GraphStore
from trellis.stores.null.event_log import NullEventLog
from trellis.stores.registry import StoreRegistry

if TYPE_CHECKING:
    from trellis.schemas.classification import Sensitivity

logger = structlog.get_logger(__name__)


MAX_RETENTION_REASON_CHARS = 2000

#: Most other readable holders of a restored plain document's text that its
#: duplicate-text warning walks (#1392). The same bound ``content_exists`` puts
#: on its walk. Walks share one batch's ``get_by_hash`` answers
#: (:class:`_HashHolders`, #1401), so a batch restoring many copies of one text
#: asks the store about that text at most this bound plus two times, plus once
#: per holder the caller cannot read (which the walk skips uncounted), however
#: many items the batch holds. Rule 3
#: (``retention_restore_successor_text_live``) walks unbounded: a refusal must
#: not depend on how many archived copies sit before the live one.
MAX_HASH_HOLDERS = 50

#: Most holder ids one restore message or warning names; the rest are counted.
MAX_NAMED_HOLDERS = 5


def _prune_message(
    report: ResolutionReport,
    by_reason: dict[str, int],
    *,
    dry_run: bool,
    archived: int,
    skipped: int,
    resynced: int,
) -> str:
    """Render the operator-facing summary for one prune run.

    Every qualifier here reports something that would otherwise be silent:
    a capped scan (the candidate set is a prefix), a requested lifecycle
    state this phase cannot select at all, items that vanished mid-run,
    vector rows repaired, and items protected because a human restored them.
    """
    verb = "would archive" if dry_run else "archived"
    counts = ", ".join(f"{k}={v}" for k, v in sorted(by_reason.items())) or "none"
    message = (
        f"retention.prune ({'dry run' if dry_run else 'applied'}): "
        f"{verb} {len(report.candidates) if dry_run else archived} item(s) "
        f"[{counts}]"
    )
    if report.unselectable_lifecycle_states:
        # #419: without this the operator cannot tell "no rows are in that
        # state" from "this phase can never select that state".
        inert = ", ".join(report.unselectable_lifecycle_states)
        # Phrased as the rule, not the writer: "current items were explicitly
        # restored" would be the same provenance claim #419's dangerous half
        # was about. ``current`` is protected for what the value asserts,
        # whoever wrote it.
        message += (
            f"; WARNING lifecycle state(s) [{inert}] cannot be selected by "
            "phase one (archived is already archived; current asserts the "
            "item belongs in service) — they scanned nothing and their zero "
            "says nothing about the corpus"
        )
    if report.scan_truncated:
        # The document plane stops at its cap and nothing else, so it can name
        # one. The entity scan can also stop on the walk's read budget or on a
        # store whose total contradicts its pages, so "capped" would be false
        # for two of its three causes.
        causes = {
            "document": f"scan capped at {MAX_DOCUMENTS_SCANNED} documents",
            "entity": (
                f"entity scan stopped early (the {MAX_ENTITIES_SCANNED}-entity cap, "
                "the read budget, or store totals that disagreed)"
            ),
        }
        stopped = (
            " and ".join(causes[plane] for plane in report.scan_truncated_planes)
            or causes["document"]
        )
        message += (
            f"; WARNING {stopped} — candidate set is a prefix "
            "of the real population, not the whole of it"
        )
    if skipped:
        message += f"; {skipped} skipped (vanished between resolve and write)"
    if resynced:
        message += f"; {resynced} stale vector row(s) re-synced"
    if report.skipped_restored:
        # Not "(explicitly restored)": ``retention.restore`` is the writer
        # that motivated the guard, not the only one that can trip it — an
        # ``entity.update`` property merge or any bag-forwarding save writes
        # ``current`` too, and lands in this same counter (#419).
        message += (
            f"; {report.skipped_restored} protected (state=current — "
            "asserted in service)"
        )
    if report.skipped_precedent:
        message += (
            f"; {report.skipped_precedent} promoted-precedent item(s) (document "
            "rows and graph nodes) exempt (their lifecycle belongs to the "
            "precedent handlers)"
        )
    return message


def archived_lifecycle(reason: str) -> dict[str, Any]:
    """The ``Lifecycle`` record an archival writes, as stored metadata.

    The one definition ``retention.prune`` and ``retention.archive`` share, so
    an item archived by name carries exactly the stamp a criteria run leaves.
    """
    return Lifecycle(
        state=ARCHIVED_STATE,
        valid_until=datetime.now(UTC),
        deprecation_reason=reason,
    ).model_dump(mode="json")


def write_document_lifecycle(
    registry: StoreRegistry,
    doc_id: str,
    doc: dict[str, Any],
    lifecycle: dict[str, Any] | None,
) -> None:
    """Rewrite one document row with ``lifecycle`` as its only change.

    ``None`` removes the lifecycle record rather than writing one, which is
    how ``retention.archive`` clears a superseded stamp: the row asserts
    nothing about its state afterwards, as before it was stamped.
    ``put_document`` mirrors the change onto the vector row, an absent key
    included.

    Metadata-only: the content written back is the row's own, and only the
    lifecycle stamp changes.

    Masked on the *pack* surfaces for an archival — ``retrieve.lifecycle``'s
    ``exclude_archived`` drops the row at the collect seam — and ``_restore``
    is the operation that hands it back to retrieval still carrying whatever
    stamp this write left. But that is not the same as latent (#406):
    ``retrieve.file_context`` reads the column straight off
    ``list_documents``, with no lifecycle predicate, so an archived
    document's bump would move the ``newest_item_at`` its path reports to the
    read hook's staleness gate immediately; hence ``preserve_updated_at``.
    """
    metadata = dict(doc.get("metadata") or {})
    if lifecycle is None:
        metadata.pop(LIFECYCLE_KEY, None)
    else:
        metadata[LIFECYCLE_KEY] = lifecycle
    put_document(
        registry.knowledge.document_store,
        resolve_vector_store(registry),
        doc_id,
        doc["content"],
        metadata,
        preserve_updated_at=True,
    )


class RetentionPruneHandler:
    """Resolve retention criteria and archive the resulting candidates.

    Wires :data:`Operation.RETENTION_PRUNE` into the governed pipeline. The
    enum verb shipped with an empty ``set()`` args schema and no handler, so
    the executor rejected every ``retention.prune`` command with "No handler
    registered" — the exact gap ``redaction.apply`` had before
    :class:`RedactionApplyHandler`, and the reason 24 noise-tagged captures
    had to be demoted-and-kept rather than removed. Decision record:
    ``docs/design/adr-retention-prune.md`` (Option A, phase one).

    **Phase one is archival, not purge.** The handler stamps
    :class:`~trellis.schemas.classification.Lifecycle`
    ``state="archived"`` and retrieval stops serving the item
    (:mod:`trellis.retrieve.lifecycle`). Physical removal is deliberately
    deferred until the archived population is real: retention is criteria-
    driven and a criteria bug is a *batch* mistake, so the version an
    operator can walk back is the one worth shipping first. This makes
    ``Lifecycle`` — schema-without-behaviour since it landed — both its
    first writer and its first enforcement point.

    **Dry-run by default.** ``dry_run`` defaults to ``True`` when the caller
    omits it. Destructive-by-default is right for a single named redaction
    target and wrong for a predicate that resolves to a set the caller has
    not seen; a dry run emits the same event flagged ``dry_run=True`` so the
    preview is as auditable as the real thing.

    **Criteria-driven batches tolerate a moving candidate set.** An item
    that vanishes between resolution and write is counted in ``skipped``,
    not raised — unlike redaction's single-target
    :class:`~trellis.errors.NotFoundError`, a batch whose population shifts
    underneath it has not failed. Items already archived are filtered during
    resolution, so a re-run is a no-op rather than a second version bump.
    Use ``Command.idempotency_key`` when at-most-once semantics are needed.

    **Never traces, never event rows.** Enforced by construction:
    :func:`~trellis.mutate.retention.resolve_candidates` reads the document
    and graph stores and nothing else. Confirmed entities are dropped on
    every criterion — confirmation is a human's judgment that the entity is
    real, and age is not evidence against it.

    ``PolicyType.RETENTION`` gets its first consumer here: a deny rule on
    ``retention.prune`` is evaluated by the executor's standard policy stage
    before this handler runs, which is the operator's kill switch.
    """

    def __init__(self, registry: StoreRegistry) -> None:
        self._registry = registry

    def handle(self, command: Command) -> tuple[str | None, str]:
        raw_criteria = command.args["criteria"]
        if not isinstance(raw_criteria, dict):
            msg = "retention.prune criteria must be an object"
            raise ValidationError(msg, code="retention_criteria_invalid")
        criteria = RetentionCriteria.model_validate(raw_criteria)

        reason = str(command.args["reason"] or "").strip()
        if not reason:
            msg = "retention.prune requires a non-empty reason for the audit trail"
            raise ValidationError(msg, code="retention_reason_required")
        if len(reason) > MAX_RETENTION_REASON_CHARS:
            msg = (
                f"retention.prune reason exceeds {MAX_RETENTION_REASON_CHARS} "
                "chars; it is written verbatim to the append-only audit log — "
                "keep it short and content-free"
            )
            raise ValidationError(msg, code="retention_reason_too_long")

        dry_run = bool(command.args.get("dry_run", True))

        event_log = self._registry.operational.event_log
        if not dry_run and isinstance(event_log, NullEventLog):
            msg = (
                "retention.prune requires a persisting event log for a "
                "non-dry run: the RETENTION_PRUNED event is the only record "
                "that the archival happened, and this deployment's event_log "
                "backend is 'null'"
            )
            raise ValidationError(msg, code="retention_requires_event_log")

        report = resolve_candidates(criteria, self._registry)

        archived = 0
        skipped = 0
        resynced = 0
        unfinished: Exception | None = None
        if not dry_run:
            try:
                for candidate in report.candidates:
                    if self._archive(candidate, reason):
                        archived += 1
                    else:
                        skipped += 1
                # Self-healing: an item archived before the vector sync
                # existed still has a stale snapshot, and the semantic path
                # serves from that snapshot. Re-running the prune repairs
                # them — no new verb for what is a one-shot consequence of
                # shipping the sync late.
                resynced = self._resync_archived(report.already_archived_ids)
            except Exception as exc:
                # Re-raised after the event: what was archived stays archived.
                unfinished = exc

        by_reason: dict[str, int] = {}
        by_kind: dict[str, int] = {}
        for candidate in report.candidates:
            code = candidate.reason_code
            by_reason[code] = by_reason.get(code, 0) + 1
            by_kind[candidate.kind] = by_kind.get(candidate.kind, 0) + 1

        payload: dict[str, Any] = {
            "criteria": criteria.model_dump(mode="json"),
            "reason": reason,
            "command_id": command.command_id,
            "requested_by": command.requested_by,
            "dry_run": dry_run,
            "phase": "archival",
            "candidates": len(report.candidates),
            "archived": archived,
            "skipped": skipped,
            "by_reason": by_reason,
            "by_kind": by_kind,
            "documents_scanned": report.documents_scanned,
            "entities_scanned": report.entities_scanned,
            "scan_truncated": report.scan_truncated,
            "scan_truncated_planes": report.scan_truncated_planes,
            "skipped_already_archived": report.skipped_already_archived,
            "skipped_confirmed": report.skipped_confirmed,
            "skipped_restored": report.skipped_restored,
            "skipped_precedent": report.skipped_precedent,
            # #419: which requested lifecycle states contributed a
            # guaranteed zero. Audited alongside the criteria that named
            # them so a reviewer reading this event later can tell an inert
            # criterion from an empty corpus.
            "unselectable_lifecycle_states": report.unselectable_lifecycle_states,
            "vector_rows_resynced": resynced,
            # Capped pointer, not an index — see _LINKED_SIGNAL_LIMIT.
            "item_ids": [c.item_id for c in report.candidates[:_LINKED_SIGNAL_LIMIT]],
        }

        message = _prune_message(
            report,
            by_reason,
            dry_run=dry_run,
            archived=archived,
            skipped=skipped,
            resynced=resynced,
        )

        try:
            event_log.emit(
                EventType.RETENTION_PRUNED,
                source="mutation_executor",
                entity_id=command.command_id,
                entity_type="retention_run",
                payload=payload,
            )
        except Exception:
            # Same discipline as RedactionApplyHandler: for a non-dry run the
            # archival already happened, so raising would report FAILED for
            # completed work. Preserve the payload in operator logs.
            logger.warning(
                "retention_audit_emit_failed",
                command_id=command.command_id,
                retention_payload=payload,
                exc_info=True,
            )
            message += (
                " (WARNING: RETENTION_PRUNED audit emit failed; "
                "payload preserved in operator logs)"
            )
        if unfinished is not None:
            raise unfinished
        return command.command_id, message

    def _resync_archived(self, item_ids: list[str]) -> int:
        """Re-stamp vector rows for already-archived items whose row is stale.

        Returns the number actually repaired — a row that already carries the
        archived stamp is left alone, so a steady-state re-run reports zero.
        """
        if not item_ids:
            return 0
        lifecycle = Lifecycle(state=ARCHIVED_STATE).model_dump(mode="json")
        vector_store = self._registry.knowledge.vector_store
        repaired = 0
        for item_id in item_ids:
            try:
                row = vector_store.get(item_id)
            except Exception:
                logger.warning(
                    "retention_vector_resync_read_failed",
                    item_id=item_id,
                    exc_info=True,
                )
                continue
            if row is None:
                continue
            metadata = row.get("metadata") or {}
            record = metadata.get(LIFECYCLE_KEY)
            if isinstance(record, dict) and record.get("state") == ARCHIVED_STATE:
                continue
            _sync_vector_lifecycle(self._registry, item_id, lifecycle)
            repaired += 1
        return repaired

    def _archive(self, candidate: RetentionCandidate, reason: str) -> bool:
        """Stamp one candidate archived. Returns False if it vanished."""
        lifecycle = archived_lifecycle(reason)

        if candidate.kind == "document":
            store = self._registry.knowledge.document_store
            doc = store.get(candidate.item_id)
            if doc is None:
                return False
            write_document_lifecycle(self._registry, candidate.item_id, doc, lifecycle)
            return True

        graph = self._registry.knowledge.graph_store

        def archive(node: dict[str, Any]) -> dict[str, Any]:
            props = dict(node["properties"])
            props[LIFECYCLE_KEY] = lifecycle
            return {"properties": props}

        # SCD-2: the rewrite closes the current version and opens a new one,
        # so the pre-archival state stays readable via get_node_history and
        # ``as_of``. A node purged since the resolve is skipped, not re-created.
        return _rewrite_current_node(graph, candidate.item_id, archive) is not None


def _pre_archival_lifecycle(graph: GraphStore, item_id: str) -> dict[str, Any]:
    """Return the ``Lifecycle`` dict ``item_id`` held right before its most
    recent archival, read from SCD-2 history rather than assumed.

    A plain ``Lifecycle(state="current")`` here would restore a precedent
    that was *demoted*, then pruned, straight back to ``"current"`` --
    laundering the demotion through a prune/restore round-trip with no
    trace of it in the new version (the demoted one is still in history,
    but nothing about the restored version says to look). A promoted
    precedent in the ``precedent://learning/`` namespace is never pruned
    now, so that case is reachable only for a precedent outside the
    namespace or one archived before the exemption existed. Walks back past
    every consecutive archived-state version -- an intervening write that
    never touches ``lifecycle`` (e.g. ``entity.update``) carries
    ``"archived"`` forward through the property merge, so more than one
    version can read as archived -- to the version immediately before the
    most recent transition into it, and returns that version's whole
    ``Lifecycle`` record, not just its ``state``, so a demotion's
    ``deprecation_reason`` and ``valid_until`` come back too.

    Refuses rather than guesses when history cannot answer the question:
    every version on record reads as archived, including the degenerate
    case of no history at all (an id purged mid-command) — either way,
    no pre-archival version exists to read.
    """
    history = graph.get_node_history(item_id)
    idx = 0
    total = len(history)
    while idx < total and _current_lifecycle_state(history[idx]) == ARCHIVED_STATE:
        idx += 1
    if idx >= total:
        msg = (
            f"retention.restore cannot determine the lifecycle state "
            f"{item_id} held before archival: its SCD-2 history has no "
            "version that is not itself archived"
        )
        raise ValidationError(
            msg, errors=[msg], code="retention_restore_history_unavailable"
        )
    record = history[idx]["properties"].get(LIFECYCLE_KEY)
    if isinstance(record, dict):
        return dict(record)
    # Absent/malformed on the pre-archival version itself fails open to
    # "current", matching _current_lifecycle_state's own convention.
    return Lifecycle(state=CURRENT_STATE).model_dump(mode="json")


def _validate_restore_args(command: Command) -> tuple[list[str], str]:
    """``item_ids`` and ``reason``, validated for ``retention.restore``.

    Split out of ``RetentionRestoreHandler.handle`` to keep that method's
    branch count under the linter's ceiling.
    """
    raw_ids = command.args["item_ids"]
    if not isinstance(raw_ids, list) or not raw_ids:
        msg = "retention.restore requires a non-empty item_ids list"
        raise ValidationError(msg, code="retention_restore_ids_required")
    item_ids = [str(i) for i in raw_ids]

    reason = str(command.args["reason"] or "").strip()
    if not reason:
        msg = "retention.restore requires a non-empty reason for the audit trail"
        raise ValidationError(msg, code="retention_reason_required")
    if len(reason) > MAX_RETENTION_REASON_CHARS:
        msg = f"retention.restore reason exceeds {MAX_RETENTION_REASON_CHARS} chars"
        raise ValidationError(msg, code="retention_reason_too_long")
    return item_ids, reason


def _raise_nothing_restored(refused: list[dict[str, str]], skipped: list[str]) -> None:
    """Escalate a wholly-unactioned ``retention.restore`` batch.

    "Skipped" alone is a legitimate success (a corrective batch may
    legitimately name items someone else already restored), but a batch
    that restored nothing *and* refused at least one id is not a no-op
    retry — it is reported to the caller as rejected, naming every
    refused id *and* every skipped one, not only the refused half, so an
    operator reading the rejection sees the whole batch rather than just
    the part that failed loudly. Split out of
    ``RetentionRestoreHandler.handle`` to keep that method's branch count
    under the linter's ceiling.
    """
    codes = {r["code"] for r in refused}
    code = (
        next(iter(codes)) if len(codes) == 1 else "retention_restore_nothing_restored"
    )
    detail = "; ".join(f"{r['item_id']} ({r['code']})" for r in refused)
    if skipped:
        detail += "; " + "; ".join(f"{item_id} (not archived)" for item_id in skipped)
    msg = f"retention.restore restored none of the requested items: {detail}"
    raise ValidationError(msg, errors=[r["message"] for r in refused], code=code)


#: RETENTION_ARCHIVED events read per restored document when gathering the
#: stamps its archival cleared. Far above the re-runs one archival sees.
_ARCHIVE_EVENTS_READ = 100


@dataclass
class _RestampLog:
    """What restoring documents did to the stamps their archival cleared.

    ``restamped`` and ``skipped`` hold one row per target, ``notes`` one row
    per restored document whose archival left nothing to rebuild from.
    """

    restamped: list[dict[str, str]] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)
    notes: list[dict[str, str]] = field(default_factory=list)
    #: Skips not named, per ``(successor, reason)``, for a caller below
    #: ``restricted`` (:data:`_COUNTED_BELOW_RESTRICTED`): each is decided
    #: without reading the target at the caller's clearance, so naming it
    #: would echo an id the caller may not be able to read.
    unnamed: Counter[tuple[str, str]] = field(default_factory=Counter)

    def skip(self, target_id: str, successor_id: str, reason: str) -> None:
        self.skipped.append(
            {"target_id": target_id, "successor_id": successor_id, "reason": reason}
        )

    def skipped_rows(self) -> list[dict[str, Any]]:
        """Every skip as the payload reports it, unnamed ones as counts."""
        rows: list[dict[str, Any]] = list(self.skipped)
        rows.extend(
            {"successor_id": successor_id, "reason": reason, "count": n}
            for (successor_id, reason), n in sorted(self.unnamed.items())
        )
        return rows

    def warnings(self) -> list[str]:
        """One warning per skip that needs an operator's attention.

        ``already_stamped`` is not one: the target is already withheld as
        the restore intended, so it stays in the payload only.
        """
        named = [
            f"retention.restore: did not re-stamp {r['target_id']} superseded by "
            f"{r['successor_id']} ({r['reason']})"
            for r in self.skipped
            if r["reason"] != _NOT_A_PROBLEM
        ]
        named.extend(
            f"retention.restore: {n} cleared stamp(s) naming {successor_id} were "
            f"not re-stamped: {_COUNTED_BELOW_RESTRICTED[reason]} ({reason})"
            for (successor_id, reason), n in sorted(self.unnamed.items())
        )
        return named


#: The one skip reason that is not a problem: the stamp is already there.
_NOT_A_PROBLEM = "already_stamped"

#: Skip reasons counted rather than named below ``restricted`` clearance, with
#: what each warning says. ``target_missing`` because a target above the
#: clearance reads as missing; ``successor_not_live`` and ``malformed_record``
#: because they are decided before the target is read at the caller's
#: clearance at all; ``restamp_failed`` because a store fault can raise it
#: before that read answers (#1383).
_COUNTED_BELOW_RESTRICTED = {
    "target_missing": "the target is missing or above your clearance",
    "successor_not_live": "the restored document did not read back as live",
    "malformed_record": "the archive record does not name it as successor",
    "restamp_failed": "the re-stamp failed",
}

#: What :class:`_HashHolders` keeps where the store's ``get_by_hash`` raised
#: ``TypeError`` (it predates ``exclude_ids``), so a later walk stops there too.
_NO_EXCLUDE_IDS = object()


class _HashHolders:
    """One restore batch's answers from ``get_by_hash``, per content hash (#1401).

    Every holder walk asks the same sequence of questions: the oldest row
    with the text, then the oldest not yet seen, and so on
    (:meth:`RetentionRestoreHandler._live_text_holders`). The answer at each
    step depends only on the rows the store holds, so a batch of copies of
    one text asks each question once instead of once per item: ``answer``
    replays what an earlier walk of the batch was told and asks the store
    only past it. Rows the caller may not read are kept like any other and
    judged by each walk, so a hidden holder costs one store call per batch
    rather than one per item.

    A replayed answer is only as fresh as the batch's own writes allow, so
    every write the batch makes to a document reaches this object: a
    restore re-reads its row (:meth:`refresh`) and a re-stamp, which writes
    through the governed executor, drops everything (:meth:`forget`).
    Dropping is always safe, since the next walk asks the store again. Built
    by :meth:`RetentionRestoreHandler.handle` for one command, never shared
    across commands or callers.
    """

    def __init__(self, registry: StoreRegistry) -> None:
        self._registry = registry
        self._answers: dict[str, list[object]] = {}
        # Where each returned row sits, so a refresh touches only its own
        # answers and a batch of distinct texts stays linear.
        self._places: dict[str, list[tuple[str, int]]] = {}

    def answer(self, digest: str, excluded: list[str]) -> dict[str, Any] | None:
        """``get_by_hash(digest, exclude_ids=excluded)``, asked once per batch.

        ``excluded`` is the walk's holders so far, in the order they were
        returned, which is what makes the answer at ``len(excluded)``
        replayable. ``exclude_ids`` is passed only when non-empty (#1378). A
        ``TypeError`` is replayed; any other exception is not kept, so the
        next walk asks again.
        """
        seen = self._answers.setdefault(digest, [])
        step = len(excluded)
        if step < len(seen):
            hit = seen[step]
            if hit is _NO_EXCLUDE_IDS:
                msg = "get_by_hash() takes no exclude_ids"
                raise TypeError(msg)
            return hit  # type: ignore[return-value]
        docs = self._registry.knowledge.document_store
        try:
            row = (
                docs.get_by_hash(digest, exclude_ids=excluded)
                if excluded
                else docs.get_by_hash(digest)
            )
        except TypeError:
            seen.append(_NO_EXCLUDE_IDS)
            raise
        if row is not None:
            self._places.setdefault(str(row["doc_id"]), []).append((digest, len(seen)))
        seen.append(row)
        return row

    def refresh(self, doc_id: str, before: dict[str, Any]) -> None:
        """Re-read ``doc_id`` after the batch wrote it.

        *before* is the row as read before the write. The row keeps its
        places while its hash and ``created_at`` (the store's order) are
        unchanged; otherwise every answer is dropped and asked again, since
        the row may now belong to another text's walk. The comparison runs
        whether or not an earlier answer returned the row: a write can move
        a row no walk has seen into a text whose answers are cached, and a
        cached "no more holders" would then hide it.
        """
        fresh = self._registry.knowledge.document_store.get(doc_id)
        if (
            fresh is None
            or fresh.get("content_hash") != before.get("content_hash")
            or fresh.get("created_at") != before.get("created_at")
        ):
            self.forget()
            return
        for digest, step in self._places.get(doc_id, ()):
            self._answers[digest][step] = fresh

    def forget(self) -> None:
        """Drop every answer, after a write this object cannot follow."""
        self._answers.clear()
        self._places.clear()


def _archived_since(record: dict[str, Any]) -> datetime | None:
    """When the archival a restore undoes was written, from its stamp.

    ``valid_until`` is set to the moment of archival by
    :func:`archived_lifecycle`. ``None`` when the record has no usable one;
    the restore then re-stamps nothing (``no_archive_time``), because with
    no bound it cannot tell this archival's events from an earlier,
    already-restored one's.
    """
    raw = record.get("valid_until")
    if not isinstance(raw, str):
        return None
    try:
        stamp = datetime.fromisoformat(raw)
    except ValueError:
        return None
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)


def _cleared_stamp_records(
    registry: StoreRegistry, doc_id: str, archived_at: datetime | None
) -> list[dict[str, Any]] | str:
    """The stamps the archival of ``doc_id`` being undone cleared, newest first.

    Every ``RETENTION_ARCHIVED`` event for ``doc_id`` since the archival was
    written counts, not only the latest: a re-run over an archived document
    reports ``already_archived`` and may clear a stamp the first run did not
    see. Each record is a copy carrying ``cleared_at``, its event's
    ``occurred_at``, so a target written after its stamp was cleared can be
    told apart (``target_rewritten``). Returns a note instead of a list when
    there is nothing to rebuild from: ``no_archive_time`` when the archived
    record has no usable ``valid_until``, ``no_archive_event``, or
    ``no_cleared_stamps_record`` when the latest event predates the
    ``cleared_stamps`` field.
    """
    if archived_at is None:
        return "no_archive_time"
    events = registry.operational.event_log.get_events(
        event_type=EventType.RETENTION_ARCHIVED,
        payload_filters={"doc_id": doc_id},
        since=archived_at,
        order="desc",
        limit=_ARCHIVE_EVENTS_READ,
    )
    if not events:
        return "no_archive_event"
    if "cleared_stamps" not in events[0].payload:
        return "no_cleared_stamps_record"
    records: list[dict[str, Any]] = []
    seen: set[str] = set()
    for event in events:
        for entry in event.payload.get("cleared_stamps") or []:
            target_id = entry.get("target_id") if isinstance(entry, dict) else None
            if isinstance(target_id, str) and target_id not in seen:
                seen.add(target_id)
                records.append(
                    {**entry, "cleared_at": _aware(event.occurred_at).isoformat()}
                )
    return records


def _aware(stamp: datetime) -> datetime:
    """``stamp`` with UTC assumed when it carries no zone."""
    return stamp if stamp.tzinfo is not None else stamp.replace(tzinfo=UTC)


def _as_time(raw: object) -> datetime | None:
    """A row or record timestamp as an aware datetime, ``None`` if unusable."""
    if isinstance(raw, datetime):
        return _aware(raw)
    if not isinstance(raw, str):
        return None
    try:
        return _aware(datetime.fromisoformat(raw))
    except ValueError:
        return None


def _rewritten_since(entry: dict[str, Any], target: dict[str, Any]) -> bool:
    """Whether ``target`` was written with new content after its stamp was cleared.

    The digest the archive recorded decides alone when the entry has one: the
    body is compared with it, and nothing else. A re-put of the same body
    through ``evidence.ingest`` with the default ``preserve_updated_at=False``
    moves ``updated_at`` without changing what the supersession judged, so the
    clock would only add false skips; and a re-put of new content with the
    clock kept is still caught. An entry from before the digest was recorded
    has none, and then the clock decides: the clear and the re-stamp both keep
    ``updated_at`` (``preserve_updated_at=True``), so a later one means some
    other write.
    """
    digest = entry.get("content_sha256")
    if isinstance(digest, str):
        return digest != content_digest(str(target.get("content") or ""))
    cleared_at = _as_time(entry.get("cleared_at"))
    updated_at = _as_time(target.get("updated_at"))
    return cleared_at is not None and updated_at is not None and updated_at > cleared_at


def _sibling_advice(kind: str, archive: str) -> str:
    """What clears ``retention_restore_sibling_successor_live``.

    ``kind`` is ``finished`` when the document is the successor its
    correction was applied with, else the correction's status.
    """
    if kind == "finished":
        return (
            f"The correction was applied with this one: archive {archive} first, "
            "then restore it"
        )
    if kind == "rejected":
        # The code restores a rejected correction's successor once no sibling
        # is live; it then supersedes nothing and is served beside the target.
        return (
            "The correction was rejected, so nothing marks this one as replacing "
            "the target: restored, it is served beside it. Restore refuses it "
            f"only while another successor is live; to serve it instead, archive "
            f"{archive} first, then restore it"
        )
    return (
        "Settle the correction instead: trellis curate corrections apply "
        "finishes it with a live successor, and reject leaves this one archived"
    )


def _held_phrase(live: list[str], *, truncated: bool, named: bool) -> str:
    """Who else holds a restored document's text, for a refusal or warning.

    Named lists stop at :data:`MAX_NAMED_HOLDERS` ids and count the rest.
    ``truncated`` means the walk stopped at :data:`MAX_HASH_HOLDERS` with
    more holders unchecked, so ``live`` is a lower bound.
    """
    if not named:
        if truncated:
            return (
                f"more than {MAX_HASH_HOLDERS} other documents hold the same "
                f"text, at least {len(live)} of them live"
            )
        return f"{len(live)} other live document(s) already hold the same text"
    shown = ", ".join(live[:MAX_NAMED_HOLDERS])
    rest = len(live) - MAX_NAMED_HOLDERS
    if rest > 0:
        shown += f" and {rest} more"
    phrase = f"live document(s) {shown} already hold the same text"
    if truncated:
        phrase += f", among more than {MAX_HASH_HOLDERS} other documents holding it"
    return phrase


def _finisher_advice(finisher: dict[str, Any] | None, *, named: bool) -> str:
    """What to do instead of restoring a successor the correction replaced.

    The finisher is read at any label, like every successor here. Archived,
    restoring it is the way back: restore puts back the stamp its archival
    cleared, and no third holder of the text is written.
    ``save_memory(supersedes=)`` is offered only once the finisher is gone:
    beside an archived finisher it writes a third holder, and the finisher's
    later restore is then refused (``retention_restore_successor_text_live``).
    A redaction's blank row counts as gone, not archived: its restore is
    refused (``retention_restore_redaction_tombstone``), so it is never the
    way back (#1397).
    """
    if finisher is None or is_redaction_tombstone(finisher):
        return (
            "The successor it was applied with no longer exists (or only its "
            "redaction's blank row is left); to serve the "
            "corrected text, save it as a new memory with save_memory("
            "content=<the text>, supersedes=<the document it replaces>)"
        )
    which = str(finisher["doc_id"]) if named else "the proposal's finishing successor"
    if is_archived(finisher.get("metadata")):
        hint = "" if named else " (an operator at restricted clearance sees which)"
        return (
            f"To serve the corrected text again, restore {which}{hint} instead, "
            "which also puts back a superseded stamp its archival cleared"
        )
    return f"Nothing needs restoring: {which} is live and serves the corrected text"


def _sibling_refusal_named(
    proposal_id: str, kind: str, item_id: str, live: list[str]
) -> str:
    """The sibling refusal at ``restricted``, naming every live successor."""
    ids = ", ".join(live)
    return (
        f"another successor of correction {proposal_id} is live ({ids}), so "
        f"{item_id} would be served beside it holding the corrected text. "
        + _sibling_advice(kind, ids)
    )


def _sibling_refusal_counted(kind: str, count: int) -> str:
    """The sibling refusal below ``restricted``: counted, never named."""
    return (
        f"{count} other successor(s) of the correction that wrote it are live, "
        "so it would be served beside them holding the corrected text. "
        + _sibling_advice(kind, "them")
        + "; an operator at restricted clearance sees which"
    )


class RetentionRestoreHandler:
    """Return archived items to ``Lifecycle.state="current"``.

    Wires :data:`Operation.RETENTION_RESTORE`. This is the half that makes
    :class:`RetentionPruneHandler`'s central claim true: phase one is
    archival rather than purge *because* "a wrong prune is walked back by
    re-stamping" — and re-stamping needs a governed path, or the claim is
    only rhetorical. Direct store writes are not an option
    (``AGENTS.md``: all mutations go through the governed pipeline), so
    without this verb an operator who over-pruned had no sanctioned remedy
    at all.

    **Explicit ids, not a predicate.** ``retention.prune`` resolves criteria
    because it selects a population nobody has enumerated. Restore is the
    opposite situation: the operator knows exactly which items were wrong,
    because their ids ride the ``RETENTION_PRUNED`` payload. Re-deriving
    them from criteria would re-run the selection that was wrong the first
    time.

    Restoring a document sets ``state="current"`` and clears the
    archival's ``valid_until`` / ``deprecation_reason`` rather than
    deleting the lifecycle record — the item is current again, and the
    ``RETENTION_PRUNED`` → ``RETENTION_RESTORED`` event pair is the
    history. A graph node is restored to whatever state it held
    immediately *before* that archival instead — read from SCD-2 history
    via :func:`_pre_archival_lifecycle` rather than assumed to be
    ``"current"`` — so a precedent that was demoted and then pruned comes
    back demoted, not reinstated: prune-then-restore is not a second,
    unaudited way to undo a demotion. Only a precedent outside the
    ``precedent://learning/`` namespace, or one archived before the
    exemption existed, can have been pruned: a promoted precedent in the
    namespace is never a prune candidate.

    A vector row's metadata is an embed-time snapshot, not a live read of
    the graph store, so a graph-node restore also re-stamps the node's
    vector row with the lifecycle it was just given — the same
    ``_sync_vector_lifecycle`` call :class:`PrecedentDemoteHandler` and
    :class:`PrecedentReinstateHandler` already make. Without it, a
    restored precedent's row kept reading ``archived`` and stayed withheld
    on the semantic path even though the graph node itself was current
    again — wrong, though it failed closed rather than open. The document
    branch needs no equivalent call: ``put_document`` already mirrors the
    lifecycle onto the vector row for every document write. A sync failure
    does not undo the restore (the graph write already happened); it is
    logged and appended to ``CommandResult.warnings``, exactly like a
    demote/reinstate sync failure.

    An id that is not archived is counted in ``skipped``, not raised: a
    corrective batch assembled from an audit payload will legitimately name
    items someone else already restored.

    A precedent whose history cannot answer what it held before archival
    (:func:`_pre_archival_lifecycle`) is counted in ``refused``, not raised
    out of the loop: the ids in the same batch after it are independent
    restores and the ones already restored before it stay restored. Each
    refusal's id and code land in the ``RETENTION_RESTORED`` payload's
    ``refused_items`` and in ``CommandResult.warnings`` (via
    ``command.metadata["handler_warnings"]``, see ``_handler_warnings`` in
    ``executor.py``), so a caller sees exactly which ids need
    ``precedent.reinstate`` or a different remedy instead of a blanket
    retry. The command is rejected only when *nothing* in the batch was
    restored — some skipped and some refused, with nothing restored, still
    rejects, since "skipped" alone cannot turn a wholly-unactioned batch
    into a reported success. The rejection message names every skipped id
    alongside every refused one, not only the refused half, so an operator
    reading the rejection sees the whole batch rather than just the part
    that failed loudly. A genuinely unexpected exception (not a refusal)
    still aborts the remainder of the batch, as before.

    Two more refusals cover a document row that holds nothing servable
    (:meth:`_refuse_unrestorable_row`): a promoted precedent's row archived
    while its node no longer exists
    (``retention_restore_precedent_node_missing``), and the blank row a
    redaction leaves, including one whose purge failed so its node is still
    live (``retention_restore_redaction_tombstone``). They ride the same
    path, so each is named in ``refused_items`` and the warnings, and neither
    can be un-archived into a ``current`` row with no content or no node
    (#957).

    Three more cover a correction successor (#1380,
    :meth:`_refuse_superseded_successor`), none with an override flag:
    ``retention_restore_superseded_successor`` for a successor of an applied
    proposal other than the one apply finished with, always;
    ``retention_restore_sibling_successor_live`` for any other successor
    while another successor of the same proposal is live; and
    ``retention_restore_successor_text_live`` for any successor while another
    live document the caller may read holds its text. A document that is no
    correction successor is never refused for that: it restores, and a
    warning names the live holders the caller may read at ``restricted`` and
    counts them below it (#1392).

    **A restored document gets back the superseded stamps its archival
    cleared** (``retention.archive``, #1372). The stamps are read from the
    ``cleared_stamps`` of every ``RETENTION_ARCHIVED`` event for the document
    since the archival being undone was written (its ``valid_until``), and
    each is written again through the same governed ``evidence.ingest`` write
    supersession uses, at this handler's ``clearance``. A stamp is put back
    only while the restored document is live and the target still exists, is
    not archived, carries no lifecycle record, and has not been rewritten
    since the stamp was cleared; anything else is skipped with a reason
    (:meth:`_restamp_skip_reason`). Each re-stamp lands in the payload's
    ``restamped`` and each skip in ``restamp_skipped``; every skip but
    ``already_stamped`` is also a warning. Below ``restricted`` clearance a
    ``target_missing``, ``successor_not_live``, ``malformed_record`` or
    ``restamp_failed`` skip is counted per successor and reason instead of
    named: a target above the clearance reads as missing, the next two are
    decided without reading the target at the caller's clearance, and a store
    fault can fail the re-stamp before that read answers (#1383). A restored
    document with no archival time, no archive event, or an event that
    predates ``cleared_stamps`` lands in ``restamp_notes``. A skipped or
    failed re-stamp never fails the restore.

    ``RETENTION_RESTORED`` is emitted unconditionally, including for a
    batch that restored nothing at all (all refused, all skipped, or a
    mix of the two) — the same audit-completeness posture as
    ``RETENTION_PRUNED``, which is emitted in both dry-run and apply mode
    even over zero candidates. Nothing in this codebase branches on the
    event's ``restored`` count, so there is no consumer to protect by
    suppressing it, and an audit trail with a gap for "requested but
    nothing happened" is a worse trail than one that records the attempt.
    """

    def __init__(
        self, registry: StoreRegistry, *, clearance: Sensitivity = "restricted"
    ) -> None:
        self._registry = registry
        self._clearance: Sensitivity = clearance

    def handle(self, command: Command) -> tuple[str | None, str]:
        item_ids, reason = _validate_restore_args(command)
        restamps = _RestampLog()
        restored, skipped, refused, unfinished = self._restore_batch(
            item_ids, command, restamps, _HashHolders(self._registry)
        )

        payload: dict[str, Any] = {
            "reason": reason,
            "command_id": command.command_id,
            "requested_by": command.requested_by,
            "restored": len(restored),
            "skipped": len(skipped),
            "refused": len(refused),
            "restored_ids": restored,
            "skipped_ids": skipped,
            "refused_ids": [r["item_id"] for r in refused],
            "refused_items": refused,
            "restamped": restamps.restamped,
            "restamp_skipped": restamps.skipped_rows(),
            "restamp_notes": restamps.notes,
        }
        message = f"retention.restore: restored {len(restored)} item(s)"
        if skipped:
            message += f", {len(skipped)} not archived (skipped)"
        if refused:
            codes = ", ".join(sorted({r["code"] for r in refused}))
            message += f", {len(refused)} refused ({codes})"
            command.metadata.setdefault("handler_warnings", []).extend(
                f"retention.restore: {r['item_id']} refused ({r['code']}): "
                f"{r['message']}"
                for r in refused
            )
        message += _restamp_message(restamps)
        command.metadata.setdefault("handler_warnings", []).extend(restamps.warnings())
        try:
            self._registry.operational.event_log.emit(
                EventType.RETENTION_RESTORED,
                source="mutation_executor",
                entity_id=command.command_id,
                entity_type="retention_restore",
                payload=payload,
            )
        except Exception:
            logger.warning(
                "retention_restore_audit_emit_failed",
                command_id=command.command_id,
                restore_payload=payload,
                exc_info=True,
            )
            message += " (WARNING: RETENTION_RESTORED audit emit failed)"
        if unfinished is not None:
            raise unfinished
        if not restored and refused:
            _raise_nothing_restored(refused, skipped)
        return command.command_id, message

    def _restore_batch(
        self,
        item_ids: list[str],
        command: Command,
        restamps: _RestampLog,
        holders: _HashHolders,
    ) -> tuple[list[str], list[str], list[dict[str, str]], Exception | None]:
        """Restore every id, collecting outcomes rather than aborting on a
        per-item history refusal (see ``_pre_archival_lifecycle``).
        Anything other than that specific, expected refusal still escapes
        to the outer ``except`` and aborts the remainder via the returned
        exception — what was restored before it stays restored. Split out
        of ``handle`` to keep that method's branch count under the
        linter's ceiling.
        """
        restored: list[str] = []
        skipped: list[str] = []
        refused: list[dict[str, str]] = []
        unfinished: Exception | None = None
        try:
            for item_id in item_ids:
                try:
                    if self._restore(item_id, command, restamps, holders):
                        restored.append(item_id)
                    else:
                        skipped.append(item_id)
                except ValidationError as exc:
                    refused.append(
                        {"item_id": item_id, "code": exc.code, "message": str(exc)}
                    )
        except Exception as exc:
            unfinished = exc
        return restored, skipped, refused, unfinished

    def _refuse_unrestorable_row(self, item_id: str, doc: dict[str, Any]) -> None:
        """Refuse to un-archive a row that holds nothing servable (#957).

        Two refusals, each through the ordinary ``refused`` path. Refused
        rather than skipped: the row *is* archived, and reporting it "not
        archived" would tell the operator the wrong thing.

        * ``retention_restore_precedent_node_missing``: a promoted
          precedent's row whose graph node no longer exists. Only a row in the
          ``precedent://learning/`` namespace is paired with a node.
        * ``retention_restore_redaction_tombstone``: the blank row a
          redaction leaves, whatever the state of its node. It covers a
          redaction whose purge failed after the row was blanked
          (:func:`_tombstone_redacted_documents` runs first), where the node
          is still live and a restore would serve empty text as ``current``,
          and it covers a document outside the namespace.

        The node check runs first, so a redacted precedent reports the
        missing node.
        """
        if (
            is_promoted_precedent_document(item_id)
            and self._registry.knowledge.graph_store.get_node(item_id) is None
        ):
            msg = (
                f"retention.restore will not un-archive {item_id}: it is a "
                "promoted precedent's document row and its graph node no "
                "longer exists, so a current row would have no node behind it"
            )
            raise ValidationError(
                msg, errors=[msg], code="retention_restore_precedent_node_missing"
            )
        if is_redaction_tombstone(doc):
            msg = (
                f"retention.restore will not un-archive {item_id}: it is the "
                "blank row a redaction left, so there is no content to "
                "restore. If its graph node still exists the redaction did "
                "not finish; re-run redaction.apply on it"
            )
            raise ValidationError(
                msg, errors=[msg], code="retention_restore_redaction_tombstone"
            )

    def _refuse_superseded_successor(
        self,
        item_id: str,
        doc: dict[str, Any],
        command: Command,
        holders: _HashHolders,
    ) -> bool:
        """Refuse to restore a correction successor beside another (#1380).

        Two rules read from the correction's own events
        (:func:`~trellis.feedback.corrections.successor_roles`, the ownership
        record ``apply`` decides by, so they hold whether or not an
        interrupted apply ever stamped the target):

        * ``retention_restore_superseded_successor``: a successor of an
          applied proposal other than the one apply finished with is always
          refused, live replacement or not. Restoring it serves a second copy
          of the corrected text, or, once the finishing one is archived too,
          serves it beside a target nothing re-stamps.
        * ``retention_restore_sibling_successor_live``: any other successor
          (the finishing one, or one of a proposal still pending or rejected)
          is refused while another successor of the same proposal is live.
          Liveness is read now, so an earlier item of the same batch counts
          and batch order cannot matter.

        A third, judged once the document is known to be a successor:

        * ``retention_restore_successor_text_live``: any successor is refused
          while another live document the caller may read, of whatever
          origin, holds the same text (:meth:`_refuse_successor_text_live`).
          Only a correction successor is refused; a plain document beside a
          live copy of its text restores with a warning (#1392).

        Returns whether the document is a correction successor, so the
        caller knows whether the plain-document warning applies.

        Successors are read at any label, since a duplicate served to anyone
        is the defect. Below ``restricted`` the refusal names neither the
        proposal nor another successor, which the caller may not be able to
        read; it counts them (the #1383 rule :data:`_COUNTED_BELOW_RESTRICTED`
        applies to re-stamps). There is no override flag.
        """
        from trellis.feedback.corrections import successor_roles  # noqa: PLC0415

        named = self._clearance == "restricted"
        docs = self._registry.knowledge.document_store
        roles = successor_roles(self._registry.operational.event_log, item_id)
        for role in roles:
            pid = role.proposal_id
            if role.finished_id is not None and role.finished_id != item_id:
                which = (
                    f"correction {pid} was applied with {role.finished_id}"
                    if named
                    else "the correction that wrote it was applied with another "
                    "successor"
                )
                msg = (
                    f"retention.restore will not un-archive {item_id}: {which}, "
                    "not with it, and a successor a correction did not finish "
                    "with is never restored, since it would serve a second copy "
                    "of the corrected text. "
                    + _finisher_advice(docs.get(role.finished_id), named=named)
                )
                raise ValidationError(
                    msg, errors=[msg], code="retention_restore_superseded_successor"
                )
            live = [
                sid
                for sid in role.sibling_ids
                if (row := docs.get(sid)) is not None
                and not is_archived(row.get("metadata"))
            ]
            if not live:
                continue
            kind = "finished" if role.finished_id == item_id else role.status
            msg = f"retention.restore will not un-archive {item_id}: " + (
                _sibling_refusal_named(pid, kind, item_id, live)
                if named
                else _sibling_refusal_counted(kind, len(live))
            )
            raise ValidationError(
                msg, errors=[msg], code="retention_restore_sibling_successor_live"
            )
        if roles:
            self._refuse_successor_text_live(
                item_id, doc, named=named, command=command, holders=holders
            )
        return bool(roles)

    def _live_text_holders(
        self,
        item_id: str,
        doc: dict[str, Any],
        holders: _HashHolders,
        *,
        bounded: bool,
    ) -> tuple[list[str], bool, bool]:
        """Other live documents holding ``doc``'s text that the caller may read.

        Holders are walked with ``get_by_hash``'s ``exclude_ids`` (passed
        only when non-empty, the #1378 convention), each answer asked once
        per batch through ``holders`` (#1401). ``item_id`` never counts.
        A holder the caller may not read (:meth:`_row_hidden`, the predicate
        the restore itself is judged by) is ignored outright, as
        ``save_memory`` dedup treats one above the caller's clearance as
        absent (#1397), so neither a refusal nor a warning reveals it; it is
        skipped before the bound is counted, so the bound cannot reveal it
        either. ``bounded`` stops after :data:`MAX_HASH_HOLDERS` readable
        holders, archived ones included.

        Returns ``(live, cut_short, truncated)``. ``cut_short``: a store whose
        ``get_by_hash`` predates ``exclude_ids`` raised ``TypeError`` once the
        walk needed it. ``truncated``: a bounded walk reached the bound and
        the store holds at least one more readable row with the text. Either
        way the holders seen so far are all that is judged.
        """
        digest = content_hash(str(doc.get("content") or ""))
        excluded: list[str] = []
        live: list[str] = []
        others = 0
        while True:
            try:
                row = holders.answer(digest, excluded)
            except TypeError:
                logger.warning(
                    "restore_successor_text_walk_unsupported",
                    holders_seen=others,
                )
                return live, True, False
            if row is None:
                return live, False, False
            row_id = str(row["doc_id"])
            if row_id in excluded:
                logger.warning(
                    "restore_successor_text_exclude_ids_ignored",
                    holders_seen=others,
                )
                return live, False, False
            excluded.append(row_id)
            if row_id == item_id or self._row_hidden(row_id, row):
                continue
            if bounded and others == MAX_HASH_HOLDERS:
                return live, False, True
            others += 1
            if not is_archived(row.get("metadata")):
                live.append(row_id)

    def _refuse_successor_text_live(
        self,
        item_id: str,
        doc: dict[str, Any],
        *,
        named: bool,
        command: Command,
        holders: _HashHolders,
    ) -> None:
        """Refuse a successor whose text another live document holds (#1380).

        Exact-text dedup now skips archived rows (#1389), so following the
        old ``save_memory(supersedes=)`` advice for an archived successor
        writes a new live holder; restoring the archived one beside it would
        serve the corrected text twice. Holders come from
        :meth:`_live_text_holders`, so one above the caller's clearance is
        ignored and the restore goes through (#1397). When that walk stopped
        early on an old-signature store the restore fails open, since
        failing closed would refuse every legitimate finisher restore, and
        says so in the result's warnings as well as the log.
        """
        live, cut_short, _ = self._live_text_holders(
            item_id, doc, holders, bounded=False
        )
        if not live:
            if cut_short:
                command.metadata.setdefault("handler_warnings", []).append(
                    f"retention.restore: {item_id} is a correction successor and "
                    "the document store could not list past the first holder of "
                    "its text (its get_by_hash takes no exclude_ids), so another "
                    "live document holding the same text may exist unchecked"
                )
            return
        held = _held_phrase(live, truncated=False, named=named)
        msg = (
            f"retention.restore will not un-archive {item_id}: it is a "
            f"correction successor, and {held}, so restoring it would serve the "
            "corrected text twice. Leave it archived"
            + (
                ""
                if named
                else "; an operator at restricted clearance sees which documents"
            )
        )
        raise ValidationError(
            msg, errors=[msg], code="retention_restore_successor_text_live"
        )

    def _advise_duplicate_text(
        self,
        item_id: str,
        doc: dict[str, Any],
        command: Command,
        holders: _HashHolders,
    ) -> None:
        """Run :meth:`_warn_duplicate_text`, which must never fail a restore.

        It runs after the row is written, so an exception escaping it would
        mark the batch failed with this item already live, skip its stamp
        rebuild and abort the items after it. The step is advisory, so it is
        wrapped whole rather than guarded by a list of exception types; the
        log keeps the exception's type only, never row text.
        """
        try:
            self._warn_duplicate_text(item_id, doc, command, holders)
        except Exception as exc:
            logger.warning(
                "restore_duplicate_text_check_failed",
                item_id=item_id,
                error_type=type(exc).__name__,
            )
            command.metadata.setdefault("handler_warnings", []).append(
                f"retention.restore: {item_id} was restored, but the "
                f"duplicate-text check could not run ({type(exc).__name__}), so "
                "another live document may hold the same text unchecked"
            )

    def _warn_duplicate_text(
        self,
        item_id: str,
        doc: dict[str, Any],
        command: Command,
        holders: _HashHolders,
    ) -> None:
        """Warn that a restored plain document's text is already live (#1392).

        Not a refusal: identical text legitimately lives in two documents
        (the same boilerplate at two corpus paths), restore has no override
        flag, and pack-level ``semantic_dedup`` already serves one copy per
        pack. Holders the caller may not read are ignored entirely, as in
        :meth:`_live_text_holders`; readable ones are named at ``restricted``
        and counted below it. A walk that reaches the bound with none of them
        live says so, since a live copy may lie past it; the bound counts
        readable rows only, so that note reveals nothing hidden.
        """
        live, _, truncated = self._live_text_holders(
            item_id, doc, holders, bounded=True
        )
        if not live:
            if truncated:
                command.metadata.setdefault("handler_warnings", []).append(
                    f"retention.restore: {item_id} was restored, but more than "
                    f"{MAX_HASH_HOLDERS} other documents you can read hold the "
                    f"same text and none of the {MAX_HASH_HOLDERS} checked is "
                    "live, so a live copy past them may exist unchecked"
                )
            return
        named = self._clearance == "restricted"
        held = _held_phrase(live, truncated=truncated, named=named) + (
            "" if named else " (an operator at restricted clearance sees which)"
        )
        command.metadata.setdefault("handler_warnings", []).append(
            f"retention.restore: {item_id} was restored, but {held}, so more "
            "than one live document now holds the text; pack-level "
            "semantic_dedup withholds all but one copy from each pack"
        )

    def _restore(
        self,
        item_id: str,
        command: Command,
        restamps: _RestampLog,
        holders: _HashHolders,
    ) -> bool:
        """Un-archive one item. Returns False if it was not archived.

        A document above the caller's ``clearance`` reads as missing
        (:func:`~trellis.mutate.sensitivity_floor.visible_row`, the check
        ``retention.archive`` and ``classification.set`` make): it is skipped
        exactly as an id that names nothing is, so the result does not reveal
        that it exists. It does not fall through to the graph branch, so a
        promoted precedent's node is not restored behind a row the caller
        cannot read. ``retention.restore`` is therefore not a Stage-2 target
        (:func:`~trellis.mutate.sensitivity_floor.targeted_document_ids`),
        whose refusal would name the document as above clearance.

        A graph node the caller may not read reads as missing the same way
        (:func:`~trellis.mutate.sensitivity_floor.visible_node`, the rule
        ``get_graph`` applies), before anything about it is checked or
        written (#1383). So does a promoted precedent's document row whose
        node the caller may not read.
        """
        current = Lifecycle(state="current").model_dump(mode="json")

        doc_store = self._registry.knowledge.document_store
        graph = self._registry.knowledge.graph_store
        doc = doc_store.get(item_id)
        if doc is not None:
            if self._row_hidden(item_id, doc):
                return False
            metadata = dict(doc.get("metadata") or {})
            record = metadata.get(LIFECYCLE_KEY)
            if not isinstance(record, dict) or record.get("state") != ARCHIVED_STATE:
                return False
            self._refuse_unrestorable_row(item_id, doc)
            successor = self._refuse_superseded_successor(
                item_id, doc, command, holders
            )
            metadata[LIFECYCLE_KEY] = current
            # Metadata-only, and unmasked (#406). Restore exists to make the
            # item servable again, so unlike the archive it undoes there is
            # no downstream filter left to render a bumped ``updated_at``
            # moot: without the flag, un-archiving a two-year-old note hands
            # it back to ``KeywordSearch`` as the freshest document in the
            # corpus. An operator walking back a bad prune from the
            # ``RETENTION_PRUNED`` payload would thereby *promote* exactly
            # the items they meant only to restore.
            #
            # Scoped to the document branch, and that scoping is now
            # *correct* rather than merely pending. The entity branch below
            # re-opens an SCD-2 version whose ``updated_at`` is now — but
            # SCD-2 carries ``created_at`` forward, ``GraphStore.query`` is
            # ``ORDER BY created_at DESC LIMIT n`` on every shipped backend,
            # and since #420 ``GraphSearch`` decays off that same column
            # (``retrieve.strategies.GRAPH_RECENCY_CLOCK_FIELD``). So a
            # restored node neither re-enters the graph axis's candidate
            # window nor gains rank inside it, and the rewrite needs no
            # ``preserve_updated_at`` equivalent. Fixed reader-side because
            # the writers that actually move a node's ``updated_at`` are the
            # ordinary ones (``entity.update``, extraction upserts), which no
            # kwarg here would ever have been passed on.
            put_document(
                doc_store,
                resolve_vector_store(self._registry),
                item_id,
                doc["content"],
                metadata,
                preserve_updated_at=True,
            )
            try:
                holders.refresh(item_id, doc)
            except Exception as exc:
                # The row is written; a failed re-read only costs the cache.
                holders.forget()
                logger.warning(
                    "restore_holder_cache_refresh_failed",
                    error_type=type(exc).__name__,
                )
            if not successor:
                self._advise_duplicate_text(item_id, doc, command, holders)
            self._rebuild_cleared_stamps(item_id, record, command, restamps, holders)
            return True

        def restore(node: dict[str, Any]) -> dict[str, Any] | None:
            if visible_node(doc_store, graph, node, clearance=self._clearance) is None:
                return None
            props = dict(node["properties"])
            record = props.get(LIFECYCLE_KEY)
            if not isinstance(record, dict) or record.get("state") != ARCHIVED_STATE:
                return None
            if node["node_type"] == "precedent":
                # Not ``current`` unconditionally: read the state the node
                # held just before this archival (SCD-2 history), so a
                # precedent that was demoted and then pruned comes back
                # demoted, not silently reinstated (see
                # _pre_archival_lifecycle). Scoped to precedents: every
                # other node type has no "demoted" concept to launder, and
                # requiring pre-archival history from them would refuse a
                # restore for a node that was simply minted archived.
                props[LIFECYCLE_KEY] = _pre_archival_lifecycle(graph, item_id)
            else:
                props[LIFECYCLE_KEY] = current
            return {"properties": props}

        written = _rewrite_current_node(graph, item_id, restore)
        if written is None:
            return False
        # A graph node has no document write to piggyback a vector mirror
        # onto (unlike the document branch above, which gets one for
        # free from put_document), so re-stamp the vector row directly --
        # the same gap PrecedentDemoteHandler/PrecedentReinstateHandler
        # close with this call. Without it, a restored precedent's row
        # kept reading archived and stayed withheld on the semantic path.
        _sync_vector_lifecycle(
            self._registry,
            item_id,
            written["properties"][LIFECYCLE_KEY],
            command=command,
            log_event="retention_restore_vector_lifecycle_sync_failed",
        )
        return True

    def _row_hidden(self, item_id: str, doc: dict[str, Any]) -> bool:
        """Whether the caller may not read the document row ``doc``.

        The row's own label (:func:`visible_row`), and for a promoted
        precedent's row also its graph node (:func:`visible_node`): a node
        labelled above the caller is withheld from every read, so its row
        is not restored behind it. A row whose node is gone is left to
        :meth:`_refuse_unrestorable_row`.
        """
        doc_store = self._registry.knowledge.document_store
        if visible_row(doc_store, doc, clearance=self._clearance) is None:
            return True
        if self._clearance == "restricted" or not is_promoted_precedent_document(
            item_id
        ):
            return False
        graph = self._registry.knowledge.graph_store
        node = graph.get_node(item_id)
        return (
            node is not None
            and visible_node(doc_store, graph, node, clearance=self._clearance) is None
        )

    def _rebuild_cleared_stamps(
        self,
        doc_id: str,
        archived_record: dict[str, Any],
        command: Command,
        restamps: _RestampLog,
        holders: _HashHolders,
    ) -> None:
        """Put back the superseded stamps the archival of ``doc_id`` cleared.

        Runs after ``doc_id`` is current again, and only while it still reads
        live and unarchived (else every target is ``successor_not_live``).
        Each stamp is rebuilt only while nothing has moved since the archive
        cleared it (:meth:`_restamp_skip_reason`); otherwise the target is
        named in ``restamps.skipped`` with a reason. Nothing here can fail the
        restore, because the un-archive is already written: a failed read of
        the archive events or of the successor is a ``restamp_check_failed``
        note, and a failed re-stamp is a ``restamp_failed`` skip.
        """
        try:
            records = _cleared_stamp_records(
                self._registry, doc_id, _archived_since(archived_record)
            )
            live = isinstance(records, str) or self._successor_live(doc_id)
        except Exception:
            logger.warning(
                "retention_restore_archive_event_read_failed",
                doc_id=doc_id,
                exc_info=True,
            )
            restamps.notes.append({"doc_id": doc_id, "note": "restamp_check_failed"})
            return
        if isinstance(records, str):
            restamps.notes.append({"doc_id": doc_id, "note": records})
            return
        for entry in records:
            target_id = str(entry["target_id"])
            try:
                reason = (
                    self._restamp_one(doc_id, entry, command)
                    if live
                    else "successor_not_live"
                )
            except Exception:
                logger.warning(
                    "retention_restore_restamp_failed",
                    doc_id=doc_id,
                    target_id=target_id,
                    exc_info=True,
                )
                reason = "restamp_failed"
            if reason is None:
                restamps.restamped.append(
                    {"target_id": target_id, "successor_id": doc_id}
                )
            elif (
                reason in _COUNTED_BELOW_RESTRICTED and self._clearance != "restricted"
            ):
                restamps.unnamed[(doc_id, reason)] += 1
            else:
                restamps.skip(target_id, doc_id, reason)
        if live and records:
            # A re-stamp is an ``evidence.ingest`` through the executor, whose
            # writes the holder answers cannot follow row by row.
            holders.forget()

    def _restamp_one(
        self, doc_id: str, entry: dict[str, Any], command: Command
    ) -> str | None:
        """Re-stamp one cleared target. Returns ``None``, or why it was skipped.

        The write is the one supersession makes (``mcp.supersession``): a
        metadata-only ``evidence.ingest`` through the governed executor at
        the caller's clearance, content unchanged, write clock kept, nothing
        re-embedded.
        """
        from trellis.mutate import build_curate_executor  # noqa: PLC0415
        from trellis.mutate.commands import CommandStatus  # noqa: PLC0415
        from trellis.mutate.evidence_ingest import (  # noqa: PLC0415
            build_evidence_ingest_command,
        )

        stamp = entry.get("lifecycle")
        if not isinstance(stamp, dict) or (
            declared_successor({LIFECYCLE_KEY: stamp}) != doc_id
        ):
            return "malformed_record"
        store = self._registry.knowledge.document_store
        target_id = str(entry["target_id"])
        target = visible_document(store, target_id, clearance=self._clearance)
        reason = self._restamp_skip_reason(doc_id, target_id, target, entry)
        if reason is not None or target is None:
            return reason
        metadata = dict(target.get("metadata") or {})
        metadata[LIFECYCLE_KEY] = Lifecycle.model_validate(stamp).model_dump(
            mode="json"
        )
        raw_uri = metadata.get("uri")
        restamp = build_evidence_ingest_command(
            doc_id=target_id,
            content=target["content"],
            metadata=metadata,
            uri=raw_uri if isinstance(raw_uri, str) and raw_uri.strip() else None,
            requested_by=command.requested_by,
            embed_mode="none",
            preserve_updated_at=True,
            derive_idempotency=False,
        )
        result = build_curate_executor(
            self._registry, evidence_embed="none", clearance=self._clearance
        ).execute(restamp)
        if result.status != CommandStatus.SUCCESS:
            logger.warning(
                "retention_restore_restamp_not_written",
                doc_id=doc_id,
                target_id=target_id,
                status=result.status.value,
            )
            return "restamp_failed"
        return None

    def _restamp_skip_reason(
        self,
        doc_id: str,
        target_id: str,
        target: dict[str, Any] | None,
        entry: dict[str, Any],
    ) -> str | None:
        """Why a cleared stamp on ``target_id`` must not be put back, if it must not.

        The target is gone or above the caller's clearance, which read alike
        (``target_missing``); it is a promoted precedent's row
        (``target_protected``) or a redaction's blank row
        (``target_redacted``); it is archived (``target_archived``); it already
        carries this stamp (``already_stamped``, nothing written); it carries a
        stamp naming another successor (``stamped_by_other``); or it carries
        any other lifecycle record, written since the archive cleared the
        stamp (``lifecycle_changed``), such as an explicit ``current``; or it
        was rewritten since the stamp was cleared (``target_rewritten``, see
        :func:`_rewritten_since`), so the stamp would withhold content the
        supersession never judged.
        """
        if target is None:
            return "target_missing"
        metadata = target.get("metadata") or {}
        holder = declared_successor(metadata)
        checks = (
            (is_promoted_precedent_document(target_id), "target_protected"),
            (is_redaction_tombstone(target), "target_redacted"),
            (is_archived(metadata), "target_archived"),
            (holder == doc_id, "already_stamped"),
            (holder is not None, "stamped_by_other"),
            (metadata.get(LIFECYCLE_KEY) is not None, "lifecycle_changed"),
            (_rewritten_since(entry, target), "target_rewritten"),
        )
        return next((reason for hit, reason in checks if hit), None)

    def _successor_live(self, doc_id: str) -> bool:
        """Whether ``doc_id`` reads as a live, unarchived row after its restore."""
        store = self._registry.knowledge.document_store
        row = visible_document(store, doc_id, clearance=self._clearance)
        return row is not None and not is_archived(row.get("metadata"))


def _restamp_message(restamps: _RestampLog) -> str:
    """The restore message's account of the stamps it rebuilt or did not."""
    message = ""
    if restamps.restamped:
        named = ", ".join(r["target_id"] for r in restamps.restamped)
        message += f"; re-stamped {named} superseded again, so withheld again"
    problems = [r for r in restamps.skipped if r["reason"] != _NOT_A_PROBLEM]
    unnamed = sum(restamps.unnamed.values())
    if problems or unnamed:
        reasons = sorted(
            {r["reason"] for r in problems} | {reason for _, reason in restamps.unnamed}
        )
        message += (
            f"; {len(problems) + unnamed} cleared stamp(s) not re-stamped "
            f"({', '.join(reasons)})"
        )
    by_note = Counter(row["note"] for row in restamps.notes)
    for note, count in sorted(by_note.items()):
        message += f"; {count} restored document(s) had no stamps to re-stamp ({note})"
    return message


#: Rows read per ``list_documents`` page by the stamp scan.
_STAMP_SCAN_PAGE = 500

#: Fixed, count-free warning for a caller below ``restricted`` clearance.
_ABOVE_CLEARANCE_UNCHECKED = (
    "retention.archive: stamps on documents above your clearance were not checked"
)


@dataclass
class _ScanProgress:
    """How far one stamp scan got, kept current row by row."""

    scanned: int = 0
    truncated: bool = False


def _validate_archive_args(command: Command) -> tuple[str, str]:
    """``doc_id`` and ``reason``, validated for ``retention.archive``."""
    doc_id = str(command.args["doc_id"] or "").strip()
    if not doc_id:
        msg = "retention.archive requires a non-empty doc_id"
        raise ValidationError(msg, code="retention_archive_id_required")
    reason = str(command.args["reason"] or "").strip()
    if not reason:
        msg = "retention.archive requires a non-empty reason for the audit trail"
        raise ValidationError(msg, code="retention_reason_required")
    if len(reason) > MAX_RETENTION_REASON_CHARS:
        msg = f"retention.archive reason exceeds {MAX_RETENTION_REASON_CHARS} chars"
        raise ValidationError(msg, code="retention_reason_too_long")
    return doc_id, reason


class RetentionArchiveHandler:
    """Archive one named document, and withdraw it as anyone's successor.

    Wires :data:`Operation.RETENTION_ARCHIVE` (``trellis curate archive``).
    ``retention.prune`` archives a population a predicate selects; this
    archives the one row an operator names, with the same stamp
    (:func:`archived_lifecycle`, written by :func:`write_document_lifecycle`),
    so ``retention.restore`` un-archives it exactly as it un-archives a prune.

    **A withdrawn successor un-supersedes what it replaced.** A document
    stamped ``state="superseded"`` with ``superseded_by`` naming this one is
    withheld only while its successor is a candidate
    (``retrieve.lifecycle.partition_superseded``), but the stamp itself also
    refuses a new correction of that document as ``target_superseded``. An
    archived successor is never a candidate, so leaving the stamp would keep
    the old document served while blocking the correction that should replace
    it. The same command therefore clears every stamp that names *this exact
    id* as successor, by removing the lifecycle record rather than writing
    ``current`` (which ``retention.prune`` reads as an explicit "keep"), and
    reports each cleared id. A stamp naming any other successor is left alone.

    **Restore puts a cleared stamp back.** Each removed record is in the
    event's ``cleared_stamps`` (``target_id``, the ``lifecycle`` dict and
    the ``content_sha256`` of the body it was cleared from).
    ``retention.restore`` of the archived successor reads them and re-stamps
    each target that has not moved since (see
    :class:`RetentionRestoreHandler`), so the target is withheld again.

    The scan pages the document corpus up to
    :data:`~trellis.mutate.retention.MAX_DOCUMENTS_SCANNED` rows, like prune's
    resolver, and says so in the message, the warnings and the payload when it
    stops short. Chunk rows are not scanned, because no supersession writer
    stamps a chunk row: ``mcp.supersession.supersede_document`` (behind
    ``save_memory``/``save_knowledge`` ``supersedes=`` and ``curate
    corrections apply``) refuses a chunked target, and
    ``mcp.reconcile.mark_document_superseded`` (behind reconcile-on-write, the
    session-capture reconcile pass and the re-judge sweep) is never offered a
    chunk row as a candidate: the MinHash index holds none, and the capture
    pass drops chunk ids. Ids are collected before any write, and each row is
    re-read and re-checked before its stamp is cleared.
    Graph-node stamps are not scanned: supersession of a node is out of this
    command's scope.

    **Idempotent.** A document that is already archived is not rewritten; the
    command succeeds, reports ``already_archived``, and still clears any stamp
    that names it, so a re-run repairs a stamp an earlier direct archival left
    behind. When nothing at all was written the result's ``outcome`` is
    :data:`~trellis.mutate.commands.OUTCOME_LEFT_ALONE`.

    Refusals: a missing document, or one above the caller's ``clearance``
    (indistinguishable, so the refusal is not an oracle), is
    ``retention_archive_not_found``; a promoted precedent's document row is
    ``retention_archive_precedent`` (its lifecycle belongs to the precedent
    handlers); a ``null`` event log is ``retention_requires_event_log``,
    because ``RETENTION_ARCHIVED`` is the only record that the archival
    happened. Stamped rows above ``clearance`` are skipped; a caller below
    ``restricted`` gets a fixed warning that they were not checked, with no
    count, so the warning says nothing about what exists above it.

    ``RETENTION_ARCHIVED`` is emitted for every command that passes those
    checks, including a no-op, with the discipline ``RETENTION_PRUNED`` uses:
    an emit failure after the write is logged and appended to the message
    rather than reported as a failed command. A failure part-way still emits
    the event before re-raising: ``outcome`` stays ``not_written`` unless the
    archive write itself succeeded, and ``error`` names the exception class
    (never its message, which may quote document text).
    """

    def __init__(
        self, registry: StoreRegistry, *, clearance: Sensitivity = "restricted"
    ) -> None:
        self._registry = registry
        self._clearance: Sensitivity = clearance

    def handle(self, command: Command) -> tuple[str | None, str]:
        doc_id, reason = _validate_archive_args(command)
        event_log = self._registry.operational.event_log
        if isinstance(event_log, NullEventLog):
            msg = (
                "retention.archive requires a persisting event log: the "
                "RETENTION_ARCHIVED event is the only record that the archival "
                "happened, and this deployment's event_log backend is 'null'"
            )
            raise ValidationError(msg, code="retention_requires_event_log")

        store = self._registry.knowledge.document_store
        doc = visible_document(store, doc_id, clearance=self._clearance)
        if doc is None:
            msg = f"retention.archive: no document {doc_id}"
            raise ValidationError(msg, code="retention_archive_not_found")
        if is_promoted_precedent_document(doc_id):
            msg = (
                f"retention.archive will not archive {doc_id}: it is a promoted "
                "precedent's document row, whose lifecycle the precedent "
                "handlers write; use precedent.demote"
            )
            raise ValidationError(msg, code="retention_archive_precedent")

        already = is_archived(doc.get("metadata"))
        outcome = "already_archived" if already else "not_written"
        cleared: list[str] = []
        cleared_stamps: list[dict[str, Any]] = []
        scan = _ScanProgress()
        unfinished: Exception | None = None
        try:
            if not already:
                write_document_lifecycle(
                    self._registry, doc_id, doc, archived_lifecycle(reason)
                )
                outcome = "archived"
            target_ids = self._stamped_targets(doc_id, scan)
            # A loop, not ``extend``: a failure part-way must leave the ids
            # already cleared in ``cleared`` for the audit event.
            for target_id in target_ids:
                removed = self._unsupersede(target_id, doc_id)
                if removed is not None:
                    cleared.append(target_id)
                    cleared_stamps.append({"target_id": target_id, **removed})
        except Exception as exc:
            # Re-raised after the event: what was written stays written.
            unfinished = exc

        payload: dict[str, Any] = {
            "doc_id": doc_id,
            "reason": reason,
            "command_id": command.command_id,
            "requested_by": command.requested_by,
            "outcome": outcome,
            "unsuperseded_target_ids": cleared,
            "cleared_stamps": cleared_stamps,
            "documents_scanned": scan.scanned,
            "scan_truncated": scan.truncated,
        }
        if unfinished is not None:
            payload["error"] = type(unfinished).__name__
        message = _archive_message(doc_id, already=already, cleared=cleared)
        for warning in self._scan_warnings(doc_id, truncated=scan.truncated):
            message += f" (WARNING: {warning})"
            command.metadata.setdefault("handler_warnings", []).append(warning)
        try:
            event_log.emit(
                EventType.RETENTION_ARCHIVED,
                source="mutation_executor",
                entity_id=command.command_id,
                entity_type="retention_archive",
                payload=payload,
            )
        except Exception:
            logger.warning(
                "retention_archive_audit_emit_failed",
                command_id=command.command_id,
                archive_payload=payload,
                exc_info=True,
            )
            message += " (WARNING: RETENTION_ARCHIVED audit emit failed)"
        if unfinished is not None:
            raise unfinished
        if already and not cleared:
            command.metadata[HANDLER_OUTCOME_KEY] = OUTCOME_LEFT_ALONE
        return doc_id, message

    def _scan_warnings(self, doc_id: str, *, truncated: bool) -> list[str]:
        """What the stamp scan could not vouch for, as handler warnings."""
        warnings: list[str] = []
        if truncated:
            warnings.append(
                f"retention.archive: the superseded-stamp scan stopped at "
                f"{MAX_DOCUMENTS_SCANNED} documents, so a later document stamped "
                f"superseded by {doc_id} may still be withheld"
            )
        if self._clearance != "restricted":
            warnings.append(_ABOVE_CLEARANCE_UNCHECKED)
        return warnings

    def _stamped_targets(self, successor_id: str, scan: _ScanProgress) -> list[str]:
        """Ids of visible rows stamped superseded by exactly ``successor_id``.

        Collected in full before any write, so clearing a stamp cannot move a
        row across a page boundary of the walk that found it. ``scan`` counts
        each row as it is read, so a failure part-way still reports the rows
        read before it rather than zero.
        """
        store = self._registry.knowledge.document_store
        found: list[str] = []
        offset = 0
        while scan.scanned < MAX_DOCUMENTS_SCANNED:
            page = store.list_documents(
                limit=_STAMP_SCAN_PAGE, offset=offset, include_chunks=False
            )
            if not page:
                return found
            offset += len(page)
            for row in page:
                scan.scanned += 1
                row_id = row.get("doc_id") or row.get("id")
                if (
                    row_id
                    and row_id != successor_id
                    and not is_promoted_precedent_document(row_id)
                    and declared_successor(row.get("metadata")) == successor_id
                    and visible_row(store, row, clearance=self._clearance) is not None
                ):
                    found.append(row_id)
            if len(page) < _STAMP_SCAN_PAGE:
                return found
        scan.truncated = True
        return found

    def _unsupersede(self, target_id: str, successor_id: str) -> dict[str, Any] | None:
        """Clear ``target_id``'s stamp if it still names ``successor_id``.

        Returns what the event records of the clear, ``lifecycle`` (the
        removed record) and ``content_sha256`` (the body it was removed
        from, which a restore compares before putting the stamp back), or
        ``None`` when nothing was cleared.
        """
        store = self._registry.knowledge.document_store
        row = visible_document(store, target_id, clearance=self._clearance)
        if row is None or declared_successor(row.get("metadata")) != successor_id:
            return None
        removed = dict((row.get("metadata") or {})[LIFECYCLE_KEY])
        write_document_lifecycle(self._registry, target_id, row, None)
        return {
            "lifecycle": removed,
            "content_sha256": content_digest(str(row["content"] or "")),
        }


def _archive_message(doc_id: str, *, already: bool, cleared: list[str]) -> str:
    """The human summary of one ``retention.archive``."""
    if already:
        message = f"retention.archive: {doc_id} was already archived"
    else:
        message = f"retention.archive: archived {doc_id}"
    if cleared:
        named = ", ".join(cleared)
        message += (
            f"; cleared the superseded stamp naming it on {named}, "
            "which is served again"
        )
    elif already:
        message += "; nothing changed"
    return message
