"""``trellis curate corrections``: review the corrections agents proposed.

MCP ``propose_correction`` records a proposal and changes nothing served
(:mod:`trellis.feedback.corrections`). This group is where a person decides:

* ``list`` and ``show`` read the ``CORRECTION_PROPOSED`` events.
* ``apply`` re-runs every check the tool ran, stores the corrected text as a
  new memory through the governed ``evidence.ingest`` path, stamps the target
  superseded by it with :func:`trellis.mcp.supersession.supersede_document`
  (the path ``save_memory(supersedes=...)`` uses), then emits
  ``CORRECTION_APPLIED``. Before the write it records
  ``CORRECTION_APPLY_STARTED`` naming the fresh id it writes under, and that
  event alone makes a document this proposal's own successor (with the
  approved text, under a label not below the target's); document metadata
  never decides it. A document already holding the corrected text is reused
  only when it is the own successor; any other is a refusal naming it. An
  ``apply`` that stamped the target but did not record the verdict is resumed
  by re-running it, after the same checks a first apply runs (less the
  superseded stamp it left), unless that successor was archived since. The
  target is then withheld only by the pairwise supersession rule: while its
  successor is a candidate in the same pack. One ``apply`` of a proposal runs
  at a time: it holds an exclusive lock file under the stores directory for
  its whole run, and a second process that cannot take it is refused
  (``apply_in_progress``) before reading anything. The lock decides only who
  may run now, never which document is the successor. The successor carries
  the target's ``title``, ``uri`` and ``domain`` (the top-level key and
  ``content_tags.domain``) beside its label; its other ``content_tags`` are
  derived from the corrected text by the classify-on-write call a new
  ``save_memory`` gets, never copied from the target (#1318). A proposal's
  ``evidence_uri`` is recorded as ``correction_evidence_uri``.
  An apply that a re-run check refuses after an earlier, interrupted apply
  (a resume, or one whose successor was never stamped or lost its stamp)
  names the target, since the earlier run's writes stay, every successor an
  earlier apply left that is not archived (``live_successor_ids``), and the
  own successor finishing would stamp (``successor_id``). That is ``null``
  when no successor is own, and finishing writes a new one unless a successor
  still holds the corrected text under a label below the target's, or when
  the target is missing, so ownership cannot be judged until it is restored. A
  finishing apply lists the live successors too and warns about any it left
  served.
  A successor an earlier apply wrote that still holds the corrected text but
  whose label is now below the target's (lowered, or the target relabelled
  higher) is not own. With no own successor, apply refuses
  (``successor_label_mismatch``) while any such successor is live, naming
  each with its label and the target's, rather than raising its label, which
  would be an access-policy write. Archiving it with ``trellis curate
  archive`` and re-running apply finishes the correction with a new
  successor: an archived label-mismatched successor is ignored when apply
  asks whether another document holds the corrected text
  (``content_exists``), which still refuses for any other document, archived
  or not (#1380), and names every document holding it, a live one first: its
  advice is to reject the proposal, and to supersede the target with a live
  holder if it should be the replacement (with several live, archiving the
  others first; with none live, restoring exactly one archived holder first).
  Once apply has finished, ``trellis curate restore`` never restores a
  successor other than the finishing one
  (``retention_restore_superseded_successor``), restores no successor
  while another of the same proposal is live
  (``retention_restore_sibling_successor_live``), and restores no successor
  while another live document holds its text
  (``retention_restore_successor_text_live``), so every advice here that
  restores a successor archives the live ones first.
* ``reject`` emits ``CORRECTION_REJECTED`` and writes nothing else. When an
  earlier ``apply`` left a successor that is not archived, it names it in a
  warning (``live_successor_ids``): rejecting does not withdraw it, and the
  warning names ``trellis curate archive``, which does. A store
  error while reading those successors is a ``successor_read_failed``
  refusal (``EXIT_STORE``, or the code a ``TrellisError`` maps to) and the
  proposal stays pending; only an ``EXIT_STORE`` one is advised to re-run
  once the store answers (unless the wrapped driver error says retrying
  cannot help: ``retryable`` false), and an ``EXIT_INTERNAL`` one is reported
  as a bug. ``apply`` reads the same successors just before its verdict and
  refuses the same way, naming the ``successor_id`` it wrote; re-running
  apply reuses it.

The operator CLI reads at ``restricted`` clearance. Exit codes do not depend on
``--format``.
"""

from __future__ import annotations

import hashlib
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import structlog
import typer
from rich.markup import escape

from trellis.core.hashing import content_hash
from trellis.core.ids import generate_ulid
from trellis.errors import StoreDriverError, TrellisError
from trellis.feedback.corrections import (
    CORRECTION_STATUSES,
    CORRECTIONS_CLI_SURFACE,
    NOTHING_WRITTEN_SUFFIX,
    CorrectionProposal,
    CorrectionRefusal,
    CorrectionStatus,
    apply_started_successor_ids,
    correction_refusal,
    find_proposal,
    list_proposals,
)
from trellis.mutate import (
    Command,
    CommandResult,
    CommandStatus,
    Operation,
    build_correction_executor,
    build_curate_executor,
    build_evidence_ingest_command,
)
from trellis.mutate.sensitivity_floor import visible_document
from trellis.retrieve.lifecycle import (
    declared_successor,
    is_archived,
    live_document_by_hash,
)
from trellis.schemas.classification import (
    DATA_CLASSIFICATION_KEY,
    Sensitivity,
    sensitivity_of,
    sensitivity_rank,
)
from trellis.stores.registry import StoreRegistry
from trellis_cli.config import get_data_dir
from trellis_cli.exit_codes import (
    EXIT_IDEMPOTENCY,
    EXIT_INTERNAL,
    EXIT_OK,
    EXIT_POLICY,
    EXIT_STORE,
    EXIT_VALIDATION,
    exit_code_for,
)
from trellis_cli.output import build_console, emit_json
from trellis_cli.stores import _get_registry

console = build_console()
logger = structlog.get_logger(__name__)

corrections_app = typer.Typer(
    no_args_is_help=True,
    help="Review corrections agents proposed with propose_correction.",
)

#: The operator CLI is trusted to read every label.
_CLI_CLEARANCE: Sensitivity = "restricted"

_EXIT_BY_STATUS: dict[CommandStatus, int] = {
    CommandStatus.REJECTED: EXIT_POLICY,
    CommandStatus.DUPLICATE: EXIT_IDEMPOTENCY,
    CommandStatus.FAILED: EXIT_STORE,
}


class _RefusedError(Exception):
    """A review command that cannot proceed; nothing more is written."""

    def __init__(self, message: str, code: int, **extra: Any) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.extra = extra


def _finish(
    output_format: str,
    *,
    code: int,
    payload: dict[str, Any],
    text: list[str],
) -> None:
    """Print in the asked format, then exit with ``code`` whichever it was."""
    if output_format == "json":
        emit_json({"status": "ok" if code == EXIT_OK else "error", **payload})
    else:
        for line in text:
            console.print(line, soft_wrap=True)
    # Below the format branch: both formats exit alike
    # (tests/unit/test_format_exit_parity_rule.py).
    if code != EXIT_OK:
        raise typer.Exit(code=code)


def _refused_output(output_format: str, exc: _RefusedError) -> None:
    _finish(
        output_format,
        code=exc.code,
        payload={"message": exc.message, **exc.extra},
        text=[f"[red]{escape(exc.message)}[/red]"],
    )


def _require_proposal(registry: StoreRegistry, proposal_id: str) -> CorrectionProposal:
    proposal = find_proposal(registry.operational.event_log, proposal_id)
    if proposal is None:
        msg = f"no correction proposal {proposal_id}"
        raise _RefusedError(msg, EXIT_VALIDATION)
    return proposal


def _require_pending(proposal: CorrectionProposal) -> None:
    if proposal.status != "pending":
        msg = f"correction {proposal.proposal_id} is already {proposal.status}"
        raise _RefusedError(msg, EXIT_IDEMPOTENCY, proposal_status=proposal.status)


def _resolve(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    *,
    decision: str,
    reason: str,
    successor_id: str | None = None,
) -> CommandResult:
    args: dict[str, Any] = {"decision": decision, "reason": reason}
    if successor_id is not None:
        args["successor_id"] = successor_id
    command = Command(
        operation=Operation.CORRECTION_RESOLVE,
        target_id=proposal.proposal_id,
        target_type="correction",
        args=args,
        requested_by=CORRECTIONS_CLI_SURFACE,
    )
    return build_correction_executor(registry, clearance=_CLI_CLEARANCE).execute(
        command
    )


def _require_success(
    result: CommandResult, what: str, *, note: str = "", **extra: Any
) -> None:
    if result.status is not CommandStatus.SUCCESS:
        msg = f"{what} was not recorded ({result.status.value}): {result.message}{note}"
        raise _RefusedError(
            msg, _EXIT_BY_STATUS.get(result.status, EXIT_STORE), **extra
        )


def _owns(
    doc: dict[str, Any] | None,
    proposal: CorrectionProposal,
    *,
    target: dict[str, Any],
) -> bool:
    """Whether ``doc``, read at an id an ``apply`` declared, is the reviewed text.

    The caller has already established the id half of the rule: ``doc`` sits at
    an id a ``CORRECTION_APPLY_STARTED`` event for this proposal names. This
    adds the rest: its content is the text the reviewer approved (the
    proposal's ``content_digest``), and its label is not below the target's, so
    a correction never publishes the target's subject under a lower label.
    Document metadata is not consulted.
    """
    if doc is None:
        return False
    return _holds_reviewed_text(doc, proposal) and _label_covers(doc, target)


def _holds_reviewed_text(doc: dict[str, Any], proposal: CorrectionProposal) -> bool:
    """Whether ``doc``'s content is the text the reviewer approved."""
    return content_hash(str(doc.get("content") or "")) == proposal.content_digest


def _label_covers(doc: dict[str, Any], target: dict[str, Any]) -> bool:
    """Whether ``doc``'s label is not below ``target``'s."""
    return sensitivity_rank(sensitivity_of(doc.get("metadata"))) >= sensitivity_rank(
        sensitivity_of(target.get("metadata"))
    )


def _label_mismatched(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    *,
    target: dict[str, Any],
    started_ids: list[str],
) -> list[tuple[str, dict[str, Any]]]:
    """Successors this proposal wrote that fail :func:`_owns` only on the label.

    Each sits at an id a ``CORRECTION_APPLY_STARTED`` event for this proposal
    declared and holds the reviewed text, but its label is below the
    target's: it was lowered, or the target was relabelled higher, after the
    apply wrote it. Archived ones are included; oldest first.
    """
    document_store = registry.knowledge.document_store
    found: list[tuple[str, dict[str, Any]]] = []
    for candidate in started_ids:
        doc = visible_document(document_store, candidate, clearance=_CLI_CLEARANCE)
        if (
            doc is not None
            and _holds_reviewed_text(doc, proposal)
            and not _label_covers(doc, target)
        ):
            found.append((candidate, doc))
    return found


def _refuse_label_mismatch(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    *,
    target: dict[str, Any],
    started_ids: list[str],
) -> list[str]:
    """Refuse while a live successor holds the text under a label below the target's.

    Such a successor is not own (:func:`_owns`), so apply will not finish
    with it, and it still holds the corrected text, so writing a new one
    beside it would serve the text twice. Raising its label would be an
    access-policy write that hides it from lower-clearance readers, which
    apply does not make implicitly. The way out is to archive it (which also
    clears a superseded stamp naming it) and re-run apply, or to reject.

    Returns the archived label-mismatched successors, which apply then
    ignores when asking whether another document holds the corrected text:
    the operator archived them to follow this advice.
    """
    mismatched = _label_mismatched(
        registry, proposal, target=target, started_ids=started_ids
    )
    live_mismatched = [
        (sid, doc) for sid, doc in mismatched if not is_archived(doc.get("metadata"))
    ]
    if not live_mismatched:
        return [sid for sid, _ in mismatched]
    target_label = sensitivity_of(target.get("metadata"))
    labels = {sid: sensitivity_of(doc.get("metadata")) for sid, doc in live_mismatched}
    ids = list(labels)
    live = [sid for sid, gone in _started_successors(registry, started_ids) if not gone]
    # With an own successor beside them (possible when the stamp names a
    # mismatched one), the re-run finishes with that one, not a new one.
    # An archived own one must be restored first, or the re-run refuses it
    # as successor_archived.
    own = _own_successor(registry, proposal, target=target, started_ids=started_ids)
    if own is None:
        finish = (
            f"{_archive_advice(ids)} and re-run apply, which then writes a new "
            f"successor under {proposal.target_id}'s label"
        )
    elif is_archived(own[1].get("metadata")):
        finish = (
            f"{_restore_and_rerun(own[0], [sid for sid in live if sid != own[0]])}"
            " to finish the correction"
        )
    else:
        finish = f"{_archive_advice(ids)} and re-run apply to finish the correction"
    held = ", ".join(f"{sid} ({label})" for sid, label in labels.items())
    verb = "holds" if len(ids) == 1 else "each hold"
    msg = (
        f"cannot apply {proposal.proposal_id}: {held} {verb} the corrected text "
        f"under a label below {proposal.target_id} ({target_label}), so apply "
        "does not finish with "
        f"{'it' if len(ids) == 1 else 'them'} and will not write the text again "
        f"beside {'it' if len(ids) == 1 else 'them'}. "
        f"{_written_and_served(registry, proposal, live)}. The proposal stays "
        f"pending: {finish}, or reject the "
        f"proposal and {_archive_advice(live)} to withdraw it"
    )
    raise _RefusedError(
        msg,
        EXIT_VALIDATION,
        refusal="successor_label_mismatch",
        target_id=proposal.target_id,
        target_classification=target_label,
        successor_id=None,
        mismatched_successor_ids=ids,
        successor_classifications=labels,
        live_successor_ids=live,
    )


def _own_successor(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    *,
    target: dict[str, Any],
    started_ids: list[str],
    successor_id: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """This proposal's own successor: ``successor_id`` if given, else the newest.

    A candidate is own only if a ``CORRECTION_APPLY_STARTED`` event for this
    proposal names its id and :func:`_owns` holds. ``started_ids`` comes from
    the event log, which no agent-facing door writes for corrections.
    """
    document_store = registry.knowledge.document_store
    candidates = (
        [successor_id] if successor_id is not None else list(reversed(started_ids))
    )
    for candidate in candidates:
        if candidate not in started_ids:
            continue
        doc = visible_document(document_store, candidate, clearance=_CLI_CLEARANCE)
        if doc is not None and _owns(doc, proposal, target=target):
            return candidate, doc
    return None


def _refuse_archived(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    started_ids: list[str],
    successor_id: str,
    doc: dict[str, Any],
) -> None:
    """Refuse when ``successor_id``, the one apply would finish, is archived.

    Another earlier apply may have left a successor that is still served, so
    the refusal names every live one (``live_successor_ids``) and says to
    archive them on either route.
    """
    if not is_archived(doc.get("metadata")):
        return
    live = [sid for sid, gone in _started_successors(registry, started_ids) if not gone]
    state = (
        f"cannot apply {proposal.proposal_id}: its successor {successor_id} has "
        "been archived since an earlier apply wrote it"
    )
    withdraw = "reject it to withdraw the correction"
    if live:
        state += f", and {_served_state(registry, proposal, live)}"
        withdraw += f" and {_archive_advice(live)}"
    msg = (
        f"{state}. The proposal stays pending: {withdraw}, or "
        f"{_restore_and_rerun(successor_id, live)} to finish it"
    )
    raise _RefusedError(
        msg,
        EXIT_VALIDATION,
        refusal="successor_archived",
        target_id=proposal.target_id,
        successor_id=successor_id,
        live_successor_ids=live,
    )


#: Target metadata keys the successor carries over. The label is copied
#: separately (``DATA_CLASSIFICATION_KEY``), and lifecycle, shadow tags and
#: importance scores are not copied at all.
_CARRIED_KEYS = ("title", "uri", "domain")

#: Successor metadata key holding the proposal's ``evidence_uri``, when it has
#: one. ``uri`` stays the target's: it cites the source, this cites what shows
#: the correction is right.
CORRECTION_EVIDENCE_URI_KEY = "correction_evidence_uri"

#: Directory under the stores directory holding ``apply`` lock files.
_LOCK_DIRNAME = "locks"

#: The governed command that archives one document by id (#1358).
ARCHIVE_COMMAND = "trellis curate archive"

#: What archiving a successor does to the target it superseded.
ARCHIVE_CLEARS_STAMP = (
    "Archiving a successor also clears a superseded stamp that names it, so "
    "the document it replaced is served again"
)


def _target_tag_domain(target_metadata: dict[str, Any]) -> list[str]:
    """The target's ``content_tags.domain``, or empty when it has none."""
    tags = target_metadata.get("content_tags")
    domain = tags.get("domain") if isinstance(tags, dict) else None
    if not isinstance(domain, list):
        return []
    return [d for d in domain if isinstance(d, str)]


def _successor_metadata(
    registry: StoreRegistry,
    target_metadata: dict[str, Any],
    proposal: CorrectionProposal,
    successor_id: str,
) -> dict[str, Any]:
    """The successor's title, uri, domain and tags, beside its correction notes.

    ``title``, ``uri`` and ``domain`` are the target's. The ``content_tags``
    facets are derived from the corrected text by the classify-on-write call a
    new ``save_memory`` gets (:func:`classify_metadata_on_write`, under the
    same flag), so a correction that changes what the item is about is not
    left wearing the old text's tags, its ``classified_*`` stamps or its
    importance. Only ``content_tags.domain`` is the target's: a domain names a
    project or system, not a property of the text, and classify-on-write never
    derives one. The ingest handler's own classify-on-write then finds
    ``content_tags`` present and leaves them.
    """
    from trellis.classify.ingest import classify_metadata_on_write  # noqa: PLC0415

    carried = {k: target_metadata[k] for k in _CARRIED_KEYS if k in target_metadata}
    metadata = classify_metadata_on_write(
        carried,
        proposal.corrected_content,
        doc_id=successor_id,
        registry=registry,
    )
    domain = _target_tag_domain(target_metadata)
    if domain:
        tags = metadata.get("content_tags")
        derived = dict(tags) if isinstance(tags, dict) else {}
        metadata = {**metadata, "content_tags": {**derived, "domain": domain}}
    metadata["correction_of"] = proposal.target_id
    metadata["correction_proposal_id"] = proposal.proposal_id
    if proposal.evidence_uri:
        metadata[CORRECTION_EVIDENCE_URI_KEY] = proposal.evidence_uri
    return metadata


def _lock_path(registry: StoreRegistry, proposal_id: str) -> Path:
    stores_dir = registry.stores_dir or (get_data_dir() / "stores")
    digest = hashlib.sha256(proposal_id.encode()).hexdigest()[:32]
    return stores_dir / _LOCK_DIRNAME / f"correction-apply-{digest}.lock"


@contextmanager
def _apply_lock(registry: StoreRegistry, proposal_id: str) -> Iterator[None]:
    """Hold the one ``apply`` lock for ``proposal_id``, or refuse at once.

    An exclusive, non-blocking ``flock`` on a file under the stores directory,
    so it holds across processes that share those stores, and the kernel drops
    it when its holder exits, crash included: no stale lease to expire. It is
    not a lock between hosts that share only a remote operational database.
    The file is left in place; unlinking it would let a third process lock a
    fresh inode while the second still holds the old one.
    """
    try:
        import fcntl  # noqa: PLC0415  (POSIX only)
    except ImportError as exc:  # pragma: no cover - non-POSIX hosts
        msg = "correction apply needs POSIX file locking, unavailable here"
        raise _RefusedError(msg, EXIT_STORE, refusal="lock_unavailable") from exc
    path = _lock_path(registry, proposal_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = path.open("a")
    except OSError as exc:
        msg = f"cannot open the lock file for {proposal_id}: {exc.strerror or exc}"
        raise _RefusedError(msg, EXIT_STORE, refusal="lock_unavailable") from exc
    with handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            msg = (
                f"another apply or reject of {proposal_id} is running; nothing was "
                "written. "
                "Re-run after it finishes"
            )
            raise _RefusedError(
                msg, EXIT_IDEMPOTENCY, refusal="apply_in_progress"
            ) from None
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _check(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    *,
    resuming_successor: str | None = None,
) -> tuple[CorrectionRefusal | None, dict[str, Any] | None]:
    """Every check ``propose_correction`` ran, against the stores as they are."""
    return correction_refusal(
        registry,
        item_id=proposal.target_id,
        corrected_content=proposal.corrected_content,
        reason=proposal.reason,
        clearance=_CLI_CLEARANCE,
        pack_id=proposal.pack_id,
        evidence_uri=proposal.evidence_uri,
        resuming_successor=resuming_successor,
    )


def _require_applicable(
    registry: StoreRegistry, proposal: CorrectionProposal, started_ids: list[str]
) -> dict[str, Any]:
    """Re-run every check on an apply not resuming a stamp; return the target.

    An earlier apply of this proposal may have written a successor without
    stamping the target, or the target may have lost that stamp since (an
    archive replaces it). Then the refusal cannot say nothing was written: it
    names every live successor (``live_successor_ids``) and says what is
    served. ``successor_id`` is the own successor a finishing apply would
    stamp (:func:`_own_successor`), or ``None`` for one of two causes. There
    is no own successor: finishing then writes a new one, unless an earlier
    live successor still holds the corrected text, which with no own
    successor means under a label below the target's
    (``successor_label_mismatch``): the finish route then says to archive
    each such successor before the re-run, not after it. Or the
    target is missing, so ownership, which compares labels with the
    target's, cannot be judged: the advice then says only to restore the
    target and re-run apply, which names any successor left served. A
    successor whose text or label was changed since is not own, so finishing
    leaves it served; the advice names every live successor but a non-null
    ``successor_id`` to archive after finishing, and says to restore a
    successor only when it is the own one.
    """
    refusal, target = _check(registry, proposal)
    if refusal is None and target is not None:
        return target
    reason = refusal.reason if refusal is not None else "target_missing"
    check = refusal.message if refusal is not None else "target missing"
    earlier = _started_successors(registry, started_ids)
    if not earlier:
        msg = f"cannot apply {proposal.proposal_id}: {check}"
        raise _RefusedError(msg, EXIT_VALIDATION, refusal=reason)
    live = [sid for sid, archived in earlier if not archived]
    stored_target = visible_document(
        registry.knowledge.document_store, proposal.target_id, clearance=_CLI_CLEARANCE
    )
    own = (
        _own_successor(
            registry, proposal, target=stored_target, started_ids=started_ids
        )
        if stored_target is not None
        else None
    )
    # The own successor finishing would stamp (restored first if archived), or
    # None: no own successor, or no target to judge ownership against.
    successor_id = own[0] if own is not None else None
    check = check.removesuffix(NOTHING_WRITTEN_SUFFIX)
    note = ""
    # Live successors the re-run would refuse as label-mismatched (none while
    # a successor is own, which finishing uses instead).
    mismatched = (
        [
            sid
            for sid, doc in _label_mismatched(
                registry, proposal, target=stored_target, started_ids=started_ids
            )
            if not is_archived(doc.get("metadata"))
        ]
        if stored_target is not None and successor_id is None
        else []
    )
    if stored_target is None:
        # Which successor finishing reuses depends on the restored target's
        # label, so the finish route claims nothing and archives nothing.
        finish = f"restore {proposal.target_id} and re-run apply"
        note = (
            " (which successor finishing uses can be told only once the target "
            "is back, and apply will name any others to archive then)"
        )
    elif mismatched:
        # A live successor holding the text under a label below the target's
        # makes the re-run refuse (successor_label_mismatch), so it is
        # archived before finishing, not left served after it.
        finish = f"remove the cause, {_archive_advice(mismatched)} and re-run apply"
        note = " (it then writes a new successor)"
    elif successor_id is None:
        # No live successor is label-mismatched (that is the branch above),
        # and an archived one that is not own never blocks the new one.
        finish = "remove the cause and re-run apply"
        note = " (it writes a new successor)"
    elif successor_id in live:
        finish = "remove the cause and re-run apply"
    else:
        # Restore refuses a successor while another of this proposal is live
        # (#1380), so those are archived before it, not after finishing.
        finish = f"remove the cause, {_restore_and_rerun(successor_id, live)}"
    if live:
        # Every live successor but the one finishing stamps stays served
        # unless archived too; with no target, apply names them once it is back.
        others = (
            [sid for sid in live if sid != successor_id and sid not in mismatched]
            if stored_target is not None
            and (successor_id is None or successor_id in live)
            else []
        )
        state = (
            f"{_written_and_served(registry, proposal, live)}. The proposal "
            f"stays pending: {finish} to finish the correction{note}"
            f"{_leftover_advice(proposal, others)}, or reject the "
            f"proposal and {_archive_advice(live)} to withdraw it"
        )
    else:
        archived_ids = [sid for sid, _ in earlier]
        wrote = (
            f"An earlier apply wrote {archived_ids[0]}, archived since, so it is "
            "not served"
            if len(archived_ids) == 1
            else (
                f"Earlier applies wrote {', '.join(archived_ids)}, each archived "
                "since, so none is served"
            )
        )
        state = (
            f"{wrote}. The proposal stays pending: reject it to withdraw the "
            f"correction, or {finish} to finish it{note}"
        )
    msg = f"cannot apply {proposal.proposal_id}: {check}. {state}"
    raise _RefusedError(
        msg,
        EXIT_VALIDATION,
        refusal=reason,
        target_id=proposal.target_id,
        successor_id=successor_id,
        successor_archived=successor_id is not None and successor_id not in live,
        live_successor_ids=live,
    )


def _require_resumable(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    started_ids: list[str],
    successor_id: str,
    successor: dict[str, Any],
) -> None:
    """Re-run the first apply's checks before finishing an earlier apply.

    The same checks refuse a resume as a first apply, less the superseded
    stamp this proposal's own earlier run left. Unlike a first apply's
    refusal, this one cannot say nothing was written: the earlier run wrote
    ``successor_id`` and stamped the target, so the refusal names both, every
    live successor an earlier apply left (``live_successor_ids``), and what
    is served now. A failed check is reported before an archived successor,
    so the advice is never to restore a successor the next apply would
    refuse.
    """
    refusal, target = _check(registry, proposal, resuming_successor=successor_id)
    if refusal is None and target is not None:
        return
    check = (
        refusal.message.removesuffix(NOTHING_WRITTEN_SUFFIX)
        if refusal is not None
        else "target missing"
    )
    target_id = proposal.target_id
    archived = is_archived(successor.get("metadata"))
    live = [sid for sid, gone in _started_successors(registry, started_ids) if not gone]
    if archived:
        state = (
            f"Its successor {successor_id}, written by an earlier apply, has been "
            f"archived since, so {target_id} is served again while its superseded "
            f"stamp still names {successor_id}"
        )
        withdraw = "reject it to withdraw the correction"
        if live:
            # Other earlier applies left successors that are still served.
            state += f", and {_served_state(registry, proposal, live)}"
            withdraw += f" and {_archive_advice(live)}"
        state += (
            f". The proposal stays pending: {withdraw}, or remove the cause, "
            f"{_restore_and_rerun(successor_id, live)} to finish it"
        )
    else:
        others = [sid for sid in live if sid != successor_id]
        state = (
            f"{_written_and_served(registry, proposal, live)}. The proposal "
            "stays pending: remove the cause and re-run apply to finish the "
            f"correction{_leftover_advice(proposal, others)}, or reject the "
            f"proposal and {_archive_advice(live)} to withdraw it"
        )
    msg = f"cannot finish {proposal.proposal_id}: {check}. {state}"
    raise _RefusedError(
        msg,
        EXIT_VALIDATION,
        refusal=refusal.reason if refusal is not None else "target_missing",
        target_id=target_id,
        successor_id=successor_id,
        successor_archived=archived,
        live_successor_ids=live,
    )


def _record_apply_started(
    registry: StoreRegistry, proposal: CorrectionProposal, successor_id: str
) -> None:
    """Record, before the write, the id the corrected text will be stored under."""
    command = Command(
        operation=Operation.CORRECTION_APPLY_START,
        target_id=proposal.proposal_id,
        target_type="correction",
        args={"successor_id": successor_id},
        requested_by=CORRECTIONS_CLI_SURFACE,
    )
    _require_success(
        build_correction_executor(registry, clearance=_CLI_CLEARANCE).execute(command),
        "the apply intent",
    )


def _record_applied(
    registry: StoreRegistry,
    proposal: CorrectionProposal,
    started_ids: list[str],
    *,
    reason: str,
    successor_id: str,
) -> dict[str, Any]:
    """Record the verdict; name any other live successor finishing left served.

    Read before the verdict, so a failed read leaves the proposal pending and
    is a ``successor_read_failed`` refusal rather than a traceback; re-running
    apply reuses the successor it wrote and records the verdict.
    """
    # A fresh write declared its id after ``started_ids`` was read.
    ids = started_ids if successor_id in started_ids else [*started_ids, successor_id]
    try:
        live = [sid for sid, gone in _started_successors(registry, ids) if not gone]
    except _STORE_READ_ERRORS as exc:
        raise _successor_read_refusal(
            exc, proposal.proposal_id, "apply", successor_id=successor_id
        ) from exc
    others = [sid for sid in live if sid != successor_id]
    _require_success(
        _resolve(
            registry,
            proposal,
            decision="applied",
            reason=reason,
            successor_id=successor_id,
        ),
        "the applied verdict",
        note=(
            f"; {successor_id} was written and {proposal.target_id} stamped "
            "superseded by it, and re-running apply completes the correction"
        ),
        successor_id=successor_id,
    )
    written: dict[str, Any] = {
        "proposal_id": proposal.proposal_id,
        "target_id": proposal.target_id,
        "successor_id": successor_id,
        "proposal_status": "applied",
        "live_successor_ids": live,
    }
    if others:
        verb = "is" if len(others) == 1 else "are"
        written["warning"] = (
            f"earlier applies also left {', '.join(others)}, which {verb} served "
            f"beside the superseded {proposal.target_id}: "
            f"{_archive_advice(others)}"
        )
    return written


def apply_correction(
    registry: StoreRegistry, proposal_id: str, *, reason: str
) -> dict[str, Any]:
    """Apply a pending proposal; return what was written. Raises ``_RefusedError``.

    The whole run, from the first read of the proposal, holds
    :func:`_apply_lock`, so a concurrent ``apply`` neither applies the same
    proposal nor writes a second successor.
    """
    with _apply_lock(registry, proposal_id):
        return _apply_locked(registry, proposal_id, reason=reason)


def _apply_locked(
    registry: StoreRegistry, proposal_id: str, *, reason: str
) -> dict[str, Any]:
    proposal = _require_proposal(registry, proposal_id)
    _require_pending(proposal)
    document_store = registry.knowledge.document_store
    started_ids = apply_started_successor_ids(
        registry.operational.event_log, proposal_id
    )
    stored_target = visible_document(
        document_store, proposal.target_id, clearance=_CLI_CLEARANCE
    )
    if stored_target is not None:
        # An earlier apply wrote and stamped but did not record the verdict:
        # the target now reads as superseded, and only its own successor lets
        # a retry finish instead of refusing forever.
        declared = declared_successor(stored_target.get("metadata") or {})
        resumed = (
            _own_successor(
                registry,
                proposal,
                target=stored_target,
                started_ids=started_ids,
                successor_id=declared,
            )
            if declared is not None
            else None
        )
        if resumed is not None:
            # The same checks a first apply runs, less the superseded stamp
            # this proposal's own earlier run left; a failed check before an
            # archived successor.
            _require_resumable(registry, proposal, started_ids, *resumed)
            _refuse_archived(registry, proposal, started_ids, *resumed)
            return _record_applied(
                registry, proposal, started_ids, reason=reason, successor_id=resumed[0]
            )
        if (
            declared is not None
            and declared in started_ids
            and _label_mismatched(
                registry, proposal, target=stored_target, started_ids=[declared]
            )
        ):
            # The stamp names a successor this proposal wrote that is no longer
            # own only because of its label. Only archiving it clears that
            # stamp, so every other check would refuse the target as
            # superseded until then: name the label mismatch first.
            _refuse_label_mismatch(
                registry, proposal, target=stored_target, started_ids=started_ids
            )
    target = _require_applicable(registry, proposal, started_ids)

    own = _own_successor(registry, proposal, target=target, started_ids=started_ids)
    if own is not None:
        # An earlier apply wrote it but did not stamp the target.
        _refuse_archived(registry, proposal, started_ids, *own)
        successor_id = own[0]
    else:
        # A failed check is named first, as for an archived successor.
        archived_mismatched = _refuse_label_mismatch(
            registry, proposal, target=target, started_ids=started_ids
        )
        # An archived label-mismatched successor is one the operator archived
        # to follow that refusal's advice: it does not block a new successor.
        # ``exclude_ids`` is passed only when there is something to exclude,
        # so a plugin store whose ``get_by_hash`` predates it keeps working
        # until the label-mismatch path needs it.
        existing = (
            document_store.get_by_hash(
                proposal.content_digest, exclude_ids=archived_mismatched
            )
            if archived_mismatched
            else document_store.get_by_hash(proposal.content_digest)
        )
        if existing is not None:
            # Any other document with the same text could be one the target
            # superseded (a revert, closing a cycle), an archived, chunk or
            # trace-summary row, or a row under a lower label, whatever its
            # metadata claims. An archived one refuses too (#1380): a new
            # successor beside it would leave two rows with one hash, and
            # restoring the archived one later would serve the text twice.
            raise _content_exists_refusal(
                proposal,
                _live_first(
                    document_store,
                    proposal,
                    _hash_holders(document_store, existing, proposal),
                ),
            )
        successor_id = generate_ulid()
        _record_apply_started(registry, proposal, successor_id)
        # The metadata keys are a note for people; ownership is the event
        # just recorded, never these keys.
        target_metadata = target.get("metadata") or {}
        metadata = _successor_metadata(
            registry, target_metadata, proposal, successor_id
        )
        label = target_metadata.get(DATA_CLASSIFICATION_KEY)
        if label is not None:
            metadata[DATA_CLASSIFICATION_KEY] = label
        command = build_evidence_ingest_command(
            content=proposal.corrected_content,
            metadata=metadata,
            doc_id=successor_id,
            requested_by=CORRECTIONS_CLI_SURFACE,
            # A content write: new text under a new id, so its clock starts now.
            preserve_updated_at=False,
            derive_idempotency=False,
        )
        result = build_curate_executor(registry, clearance=_CLI_CLEARANCE).execute(
            command
        )
        _require_success(result, "the corrected memory")
        if result.created_id != successor_id:
            msg = (
                f"the corrected memory was stored as {result.created_id}, not the "
                f"declared {successor_id}"
            )
            raise _RefusedError(msg, EXIT_STORE)

    from trellis.mcp.supersession import supersede_document  # noqa: PLC0415

    error = supersede_document(
        registry,
        doc_id=proposal.target_id,
        successor=successor_id,
        requested_by=CORRECTIONS_CLI_SURFACE,
        clearance=_CLI_CLEARANCE,
    )
    if error is not None:
        msg = (
            f"stored {successor_id} but could not mark {proposal.target_id} "
            f"superseded: {error}; the proposal stays pending"
        )
        raise _RefusedError(msg, EXIT_STORE, successor_id=successor_id)
    return _record_applied(
        registry, proposal, started_ids, reason=reason, successor_id=successor_id
    )


#: Most rows a ``content_exists`` refusal enumerates as holders of the text.
MAX_HASH_HOLDERS = 50


def _hash_holders(
    document_store: Any, first: dict[str, Any], proposal: CorrectionProposal
) -> tuple[list[dict[str, Any]], bool]:
    """Every row holding the corrected text, and whether the list may be short.

    ``get_by_hash`` answers with one row, so it is asked again with
    ``exclude_ids`` growing by each row found, up to :data:`MAX_HASH_HOLDERS`.
    Rows this proposal's own archived successors hold are counted too: they
    do not block apply, but restoring one would serve the text twice.

    ``exclude_ids`` is never empty here (``first`` is in it), so a plugin
    store whose ``get_by_hash`` predates the keyword raises ``TypeError`` on
    the second ask. The walk then stops with what it has and reports the
    list as possibly incomplete, rather than failing the refusal.
    """
    rows = [first]
    found = {str(first["doc_id"])}
    try:
        while len(rows) < MAX_HASH_HOLDERS:
            row = document_store.get_by_hash(proposal.content_digest, exclude_ids=found)
            if row is None or str(row["doc_id"]) in found:
                return rows, False
            rows.append(row)
            found.add(str(row["doc_id"]))
        more = document_store.get_by_hash(proposal.content_digest, exclude_ids=found)
    except TypeError:
        logger.warning("content_exists_holder_walk_unsupported", holders=len(rows))
        return rows, True
    return rows, more is not None


def _live_first(
    document_store: Any,
    proposal: CorrectionProposal,
    holders_found: tuple[list[dict[str, Any]], bool],
) -> tuple[list[dict[str, Any]], bool]:
    """The holders with every live one ahead of the archived ones (#1380).

    Exact-text dedup prefers a live holder (#1389,
    :func:`~trellis.retrieve.lifecycle.live_document_by_hash`), so the
    refusal names one first. When the walk was cut short before finding a
    live holder, the unbounded live lookup is asked for one past the cut; a
    store whose ``get_by_hash`` predates ``exclude_ids`` cannot answer, and
    the list stays as found.
    """
    rows, truncated = holders_found
    live = [row for row in rows if not is_archived(row.get("metadata"))]
    if not live and truncated:
        try:
            beyond = live_document_by_hash(document_store, proposal.content_digest)
        except TypeError:
            beyond = None
        if beyond is not None:
            live = [beyond]
            rows = [row for row in rows if row["doc_id"] != beyond["doc_id"]]
    return live + [row for row in rows if is_archived(row.get("metadata"))], truncated


def _content_exists_refusal(
    proposal: CorrectionProposal,
    holders_found: tuple[list[dict[str, Any]], bool],
) -> _RefusedError:
    """The ``content_exists`` refusal, with advice that actually clears it.

    Archiving the other document does not: an archived row still holds the
    text, so apply refuses it as before. Only the proposal's verdict resolves
    the refusal, so the advice is to reject it, and to make a holder the
    target's replacement through the existing supersede path if that is what
    was wanted. ``save_memory``'s exact-text dedup takes the first live
    holder and skips archived ones (#1389), so the route reuses a live
    holder when exactly one is live, and never restores an archived holder
    while a live one exists, which would serve the text twice. ``existing_id``
    names a live holder whenever one was found.
    """
    rows, truncated = holders_found
    holders = [
        {"doc_id": str(row["doc_id"]), "archived": is_archived(row.get("metadata"))}
        for row in rows
    ]
    existing_id = holders[0]["doc_id"]
    archived = holders[0]["archived"]
    live = [str(h["doc_id"]) for h in holders if not h["archived"]]
    stale = [str(h["doc_id"]) for h in holders if h["archived"]]
    target = proposal.target_id
    route = (
        f"stamp {target} superseded with save_memory(content=<the corrected "
        f"text>, supersedes={target}), which reuses the live holder as the "
        "successor (exact-text dedup skips archived holders)"
    )
    if len(holders) == 1 and not truncated:
        held = (
            f"document {existing_id} already holds the corrected text "
            f"({'archived' if archived else 'live'})"
        )
    else:
        listed = ", ".join(
            f"{h['doc_id']} ({'archived' if h['archived'] else 'live'})"
            for h in holders
        )
        count = f"more than {len(holders)}" if truncated else str(len(holders))
        held = f"{count} documents already hold the corrected text: {listed}"
    if len(live) == 1:
        advice = f"if {live[0]} should replace {target}, {route}"
        if stale:
            advice += "; leave the archived holders archived"
    elif live:
        advice = (
            f"if one of the live holders should replace {target}, archive the "
            f"others of {', '.join(live)} first, then {route}"
        )
    else:
        pick = (
            f"restore {stale[0]} with trellis curate restore"
            if len(stale) == 1 and not truncated
            else "restore exactly one of them with trellis curate restore"
        )
        advice = f"if an archived holder should replace {target}, {pick}, then {route}"
    msg = (
        f"cannot apply {proposal.proposal_id}: {held}, and only a successor this "
        "proposal wrote is reused. Archiving a holder does not clear this: an "
        "archived document still holds the text, and restoring it later would "
        f"serve a second copy. Reject the proposal; {advice}"
    )
    return _RefusedError(
        msg,
        EXIT_VALIDATION,
        refusal="content_exists",
        existing_id=existing_id,
        existing_archived=archived,
        holders=holders,
        holders_truncated=truncated,
    )


def reject_correction(
    registry: StoreRegistry, proposal_id: str, *, reason: str
) -> dict[str, Any]:
    """Reject a pending proposal; nothing but the verdict event is written.

    Takes the same lock as ``apply``, so a reject cannot land between an
    apply's pending check and its writes.
    """
    with _apply_lock(registry, proposal_id):
        return _reject_locked(registry, proposal_id, reason=reason)


def _reject_locked(
    registry: StoreRegistry, proposal_id: str, *, reason: str
) -> dict[str, Any]:
    proposal = _require_proposal(registry, proposal_id)
    _require_pending(proposal)
    if not reason.strip():
        msg = "--reason must not be blank"
        raise _RefusedError(msg, EXIT_VALIDATION)
    # Read before the verdict is written, so a store error here leaves the
    # proposal pending and is a refusal rather than a traceback.
    try:
        live = [
            sid
            for sid, archived in _started_successors(
                registry,
                apply_started_successor_ids(
                    registry.operational.event_log, proposal.proposal_id
                ),
            )
            if not archived
        ]
        warning = _live_successor_warning(registry, proposal, live) if live else None
    except _STORE_READ_ERRORS as exc:
        raise _successor_read_refusal(exc, proposal_id, "reject") from exc
    _require_success(
        _resolve(registry, proposal, decision="rejected", reason=reason),
        "the rejected verdict",
    )
    written: dict[str, Any] = {
        "proposal_id": proposal_id,
        "target_id": proposal.target_id,
        "proposal_status": "rejected",
        "live_successor_ids": live,
    }
    if warning is not None:
        written["warning"] = warning
    return written


def _started_successors(
    registry: StoreRegistry, started_ids: list[str]
) -> list[tuple[str, bool]]:
    """``(id, archived)`` for each of ``started_ids`` holding a visible document.

    ``started_ids`` are the ids the proposal's apply-started events declared,
    oldest first, and the result keeps that order.

    A reject writes nothing but its verdict and a refused apply nothing at all,
    so such a document stays as it is after either; both name it rather than
    report that nothing was written.
    """
    document_store = registry.knowledge.document_store
    found: list[tuple[str, bool]] = []
    for successor_id in started_ids:
        doc = visible_document(document_store, successor_id, clearance=_CLI_CLEARANCE)
        if doc is not None:
            found.append((successor_id, is_archived(doc.get("metadata"))))
    return found


def _served_state(
    registry: StoreRegistry, proposal: CorrectionProposal, live: list[str]
) -> str:
    """What is served now, given the live successors ``live`` and the target."""
    target_id = proposal.target_id
    stored_target = visible_document(
        registry.knowledge.document_store, target_id, clearance=_CLI_CLEARANCE
    )
    names = ", ".join(live)
    verb = "is" if len(live) == 1 else "are"
    if stored_target is None:
        return f"{target_id} is not stored, and {names} {verb} served"
    target_metadata = stored_target.get("metadata") or {}
    if is_archived(target_metadata):
        return (
            f"{target_id} is archived, so {names} {verb} served with nothing "
            "superseded by it"
        )
    stamped_by = declared_successor(target_metadata)
    if stamped_by in live:
        state = (
            f"{target_id} is stamped superseded by {stamped_by}, which is served "
            "in its place"
        )
        others = [sid for sid in live if sid != stamped_by]
        if others:
            other_verb = "is" if len(others) == 1 else "are"
            state += f", and {', '.join(others)} {other_verb} served beside it"
        return state
    return f"{names} {verb} served beside {target_id}"


def _written_and_served(
    registry: StoreRegistry, proposal: CorrectionProposal, live: list[str]
) -> str:
    """That earlier applies left the live successors ``live``, and what is served.

    :func:`_served_state` names every id in ``live`` once, so this does not.
    """
    who = "An earlier apply" if len(live) == 1 else "Earlier applies"
    return f"{who} {_left_live(live)}, and {_served_state(registry, proposal, live)}"


def _left_live(live: list[str]) -> str:
    """``left a live successor`` or ``left N live successors``."""
    if len(live) == 1:
        return "left a live successor"
    return f"left {len(live)} live successors"


def _archive_advice(live: list[str]) -> str:
    """How to archive every live successor, naming the governed command."""
    if len(live) == 1:
        return f"archive {live[0]} with `{ARCHIVE_COMMAND} {live[0]} --reason ...`"
    return (
        f"archive each of {', '.join(live)} with "
        f"`{ARCHIVE_COMMAND} <id> --reason ...`, once per id"
    )


def _restore_and_rerun(successor_id: str, live: list[str]) -> str:
    """Restore ``successor_id`` and re-run apply, archiving ``live`` first.

    ``trellis curate restore`` refuses a correction successor while another
    successor of the same proposal is live
    (``retention_restore_sibling_successor_live``, #1380), so every live one
    is archived before the restore rather than after finishing.
    """
    others = [sid for sid in live if sid != successor_id]
    if not others:
        return f"restore {successor_id} and re-run apply"
    return f"{_archive_advice(others)}, then restore {successor_id} and re-run apply"


def _leftover_advice(proposal: CorrectionProposal, others: list[str]) -> str:
    """The archive a finished apply still needs: ``others`` stay served beside it.

    Finishing stamps the target superseded by one successor; any other live
    successor an earlier apply left is served beside that superseded target.
    """
    if not others:
        return ""
    return (
        f", then {_archive_advice(others)}, which finishing leaves served "
        f"beside the superseded {proposal.target_id}"
    )


#: What a failed read of the stores raises: ``TrellisError`` from the registry
#: or a store that maps its driver's errors (a ``StoreError``, including the
#: ``StoreDriverError`` the Postgres stores raise for a psycopg error, #1364,
#: or a ``ConfigError``), and ``sqlite3.Error`` from the default SQLite stores,
#: which still raise it unmapped.
_STORE_READ_ERRORS: tuple[type[BaseException], ...] = (TrellisError, sqlite3.Error)


def _successor_read_refusal(
    exc: BaseException,
    proposal_id: str,
    verb: str,
    *,
    successor_id: str | None = None,
) -> _RefusedError:
    """The ``successor_read_failed`` refusal for a failed read before a verdict.

    A typed error keeps the exit the CLI boundary gives it; a driver's error
    is a store failure. Whether to re-run follows ``retryable`` when the error
    carries it, else the exit: only a store failure clears by waiting, a
    refused read needs its cause fixed first, and an untyped ``TrellisError``
    is a bug.
    """
    code = exit_code_for(exc) if isinstance(exc, TrellisError) else EXIT_STORE
    retryable = getattr(exc, "retryable", None)
    if retryable is False:
        retry = f"Retrying will not help: fix the cause and re-run {verb}"
    elif code == EXIT_STORE:
        retry = f"Re-run {verb} once the store answers"
    elif code == EXIT_INTERNAL:
        retry = "That error is unexpected: file a bug naming its class"
    else:
        retry = f"The read was refused: fix the cause and re-run {verb}"
    if successor_id is None:
        read = "reading the successors an earlier apply may have written"
        written = "nothing was written"
    else:
        # ``apply`` has written its successor and stamped the target; the
        # read checks whether any other successor of the proposal is left
        # served, and the verdict waits on it.
        read = "reading this proposal's successors before recording the verdict"
        written = (
            f"{successor_id} was written and the target stamped superseded by "
            "it, but no verdict was recorded"
        )
        if code != EXIT_INTERNAL:
            retry += f"; it resumes with {successor_id} and records the verdict"
    msg = (
        f"cannot {verb} {proposal_id}: {read} failed "
        f"({_describe_store_error(exc)}); {written} and the proposal stays "
        f"pending. {retry}"
    )
    extra: dict[str, Any] = {"refusal": "successor_read_failed"}
    if successor_id is not None:
        extra["successor_id"] = successor_id
    if isinstance(exc, StoreDriverError):
        extra["error_class"] = exc.error_class
        extra["retryable"] = exc.retryable
    return _RefusedError(msg, code, **extra)


def _describe_store_error(exc: BaseException) -> str:
    """The error's class, plus its text where that cannot quote a DSN or a row.

    A ``StoreDriverError``'s message is type-only by construction.
    """
    if isinstance(exc, (TrellisError, sqlite3.Error)):
        return f"{type(exc).__name__}: {exc}"
    return type(exc).__name__


def _live_successor_warning(
    registry: StoreRegistry, proposal: CorrectionProposal, live: list[str]
) -> str:
    who = "an earlier apply" if len(live) == 1 else "earlier applies"
    return (
        f"{who} of {proposal.proposal_id} {_left_live(live)}, and "
        f"{_served_state(registry, proposal, live)}. The reject does not withdraw "
        f"that: {_archive_advice(live)}. {ARCHIVE_CLEARS_STAMP}"
    )


@corrections_app.command("list")
def list_command(
    status: str | None = typer.Option(
        None,
        "--status",
        help="Only proposals with this status: pending|applied|rejected.",
    ),
    limit: int = typer.Option(1000, "--limit", min=1, help="Most proposals read."),
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """List correction proposals, newest first, without their proposed text."""
    if status is not None and status not in CORRECTION_STATUSES:
        _refused_output(
            output_format,
            _RefusedError(
                f"--status must be one of {', '.join(CORRECTION_STATUSES)}",
                EXIT_VALIDATION,
            ),
        )
        return
    wanted: CorrectionStatus | None = status  # type: ignore[assignment]
    rows = list_proposals(
        _get_registry().operational.event_log, status=wanted, limit=limit
    )
    text = [
        f"{escape(p.proposal_id)}  {p.status:<8}  target {escape(p.target_id)}  "
        f"{p.content_length} chars  {escape(p.reason)}"
        for p in rows
    ] or ["No correction proposals."]
    _finish(
        output_format,
        code=EXIT_OK,
        payload={"count": len(rows), "proposals": [p.summary() for p in rows]},
        text=text,
    )


@corrections_app.command("show")
def show_command(
    proposal_id: str = typer.Argument(..., help="The proposal id."),
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """Show one proposal, its proposed text and any verdict."""
    registry = _get_registry()
    try:
        proposal = _require_proposal(registry, proposal_id)
    except _RefusedError as exc:
        _refused_output(output_format, exc)
        return
    detail = {
        **proposal.detail(),
        # Ids an apply declared before writing; the status still reads
        # pending until a verdict is recorded.
        "apply_started_successor_ids": apply_started_successor_ids(
            registry.operational.event_log, proposal_id
        ),
    }
    text = [
        f"{key}: {escape(str(value))}"
        for key, value in detail.items()
        if key != "corrected_content"
    ]
    text += ["", "corrected_content:", escape(proposal.corrected_content)]
    _finish(output_format, code=EXIT_OK, payload={"proposal": detail}, text=text)


@corrections_app.command("apply")
def apply_command(
    proposal_id: str = typer.Argument(..., help="The proposal id."),
    reason: str = typer.Option(
        "applied by reviewer", "--reason", help="Recorded on the verdict event."
    ),
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """Store the corrected text as a new memory superseding the target."""
    try:
        written = apply_correction(_get_registry(), proposal_id, reason=reason)
    except _RefusedError as exc:
        _refused_output(output_format, exc)
        return
    text = [
        (
            f"Applied {escape(proposal_id)}: {escape(written['successor_id'])} "
            f"supersedes {escape(written['target_id'])}."
        )
    ]
    warning = written.get("warning")
    if warning:
        text.append(f"[yellow]Warning: {escape(warning)}.[/yellow]")
    _finish(output_format, code=EXIT_OK, payload=written, text=text)


@corrections_app.command("reject")
def reject_command(
    proposal_id: str = typer.Argument(..., help="The proposal id."),
    reason: str = typer.Option(..., "--reason", help="Why the proposal is rejected."),
    output_format: str = typer.Option("text", "--format", help="Output format"),
) -> None:
    """Reject a proposal; nothing served changes."""
    try:
        written = reject_correction(_get_registry(), proposal_id, reason=reason)
    except _RefusedError as exc:
        _refused_output(output_format, exc)
        return
    warning = written.get("warning")
    text = (
        [
            f"Rejected {escape(proposal_id)}.",
            f"[yellow]Warning: {escape(warning)}.[/yellow]",
        ]
        if warning
        else [f"Rejected {escape(proposal_id)}; nothing served changed."]
    )
    _finish(output_format, code=EXIT_OK, payload=written, text=text)


def register(curate_app: typer.Typer) -> None:
    """Mount ``corrections`` onto the ``curate`` Typer app."""
    curate_app.add_typer(corrections_app, name="corrections")


__all__ = [
    "apply_correction",
    "corrections_app",
    "register",
    "reject_correction",
]
