"""Flag-gated reconcile interplay for captured memories (#263 reuse).

Auto-capture writes memories that are near-duplicates of each other and of
hand-written memories; without adjudication, "day-one captures duplicate"
(the #255 guide's ordering rationale for landing after #263). This module
routes each distilled candidate through the **existing** reconcile-on-write
machinery — it imports :mod:`trellis.mcp.reconcile` wholesale and adds no new
verdict logic, so there is no core change and no second reconcile
implementation to drift.

Behaviour, per candidate, only when ``TRELLIS_ENABLE_RECONCILE_ON_WRITE`` is
set (off by default — the same flag #263 gates ``save_memory`` with):

* **Exact duplicate** already stored under this source's prefix, with every
  chunk row it should have → dropped (deterministic NOOP; no model call, no
  event). One whose chunks are not all stored is not a duplicate yet; when it
  is this candidate's own parent row, the candidate keeps the verdict that row
  was stored with and is written again, without a second judge call.
* **Near duplicate** → the local model judges ADD / UPDATE / SUPERSEDE / NOOP
  exactly as ``save_memory`` does; NOOP drops the candidate, SUPERSEDE stamps
  a successor marker, UPDATE stamps an addendum marker. Each non-fallback
  verdict emits the leak-safe ``MEMORY_OP_JUDGED`` event.
* **No near duplicate** → plain ADD.

Fallback (model down) resolves to ADD marked ``skipped`` — reconcile is
fail-open, so a judge outage never loses an already-distilled memory.

**Adjudication decides; it does not write** (#407, #408). :func:`adjudicate`
stamps markers on candidates and emits verdict events; the one store side
effect a SUPERSEDE verdict has — SCD-2 stale-marking the prior doc, never a
delete — is applied by :func:`apply_supersessions` *after* the sweep's write
seam has run. Two things forced that ordering, and neither is a race:

* ``adjudicate`` adds each surviving candidate to its own ``index`` and
  ``existing`` snapshot inside the candidate loop, but nothing is persisted
  until ``capture._write_records`` runs afterwards. So a second candidate of
  one session superseding the first asked ``mark_document_superseded`` for a
  row that did not exist yet — ordinary operation of a multi-candidate
  session, silently discarded, leaving the earlier doc written with no
  lifecycle marker while the later one claimed to have superseded it (#407).
* Even against an already-stored target, stale-marking during adjudication
  set ``superseded_by`` to a successor that had not been written — and under
  ``--dry-run`` never would be, which is how a sweep that promised to write
  nothing mutated the lifecycle state of pre-existing documents (#408).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import structlog

from trellis.classify.dedup.minhash import MinHashIndex
from trellis.core.document_write import is_redaction_tombstone, put_document
from trellis.core.hashing import content_hash
from trellis.core.precedent_document import is_promoted_precedent_document
from trellis.core.vector_metadata import resolve_vector_store
from trellis.core.write_config import reconcile_completion_tokens
from trellis.ingest_corpus.models import is_chunk_doc_id
from trellis.ingest_corpus.sync import record_landed
from trellis.llm.egress import EgressGate
from trellis.llm.routing import LLMConsumer
from trellis.mcp.reconcile import (
    MARKER_SKIPPED,
    RECONCILIATION_KEY,
    SUPERSEDES_DOC_KEY,
    UPDATES_DOC_KEY,
    ReconcileCandidate,
    ReconcileDecision,
    ReconcileFallbackReason,
    configured_model_id,
    emit_reconcile_verdict,
    judge_reconcile,
    mark_document_superseded,
    marker_for_fallback,
    reconcile_timeout_seconds,
)
from trellis.retrieve.lifecycle import declared_successor
from trellis.schemas.classification import lifecycle_state_of
from trellis_workers.session_capture.models import DeclinedClaim

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from trellis.llm import LLMClient
    from trellis.stores.base.document import DocumentStore
    from trellis.stores.base.vector import VectorStore
    from trellis.stores.registry import StoreRegistry
    from trellis_workers.session_capture.models import CandidateMemory, CaptureReport

logger = structlog.get_logger(__name__)

_LIST_PAGE_SIZE = 500

#: A MinHash match at/above this Jaccard is effectively identical; the exact
#: content-hash check already covers true identity, so this only guards the
#: (rare) hash-collision-free near-identical case from being called "near".
_NEAR_CEILING = 0.999


def _load_existing(
    registry: StoreRegistry,
    id_prefix: str,
    hidden_doc_ids: AbstractSet[str] = frozenset(),
    egress: EgressGate | None = None,
    swept_superseded: AbstractSet[str] = frozenset(),
) -> tuple[dict[str, str], set[str]]:
    """Return ``({doc_id: content}, withheld)`` for stored captures under *id_prefix*.

    A doc id in *hidden_doc_ids* is left out; see :func:`adjudicate`. So is
    every capture whose lifecycle is not ``current``
    (:func:`lifecycle_state_of`), which is the set ``save_memory``'s reconcile
    tier passes over (``current_only``, #1409):

    * an archived capture is not served, so a NOOP verdict against it would
      drop a candidate whose only near-duplicate nobody can retrieve (#1402);
    * a superseded (or deprecated) capture already has its verdict: a
      SUPERSEDE against it would re-point its ``superseded_by`` away from the
      successor that holds it (#1411), and a NOOP would drop a candidate for a
      row that a pack withholds whenever its successor is served.

    The exception is a capture whose supersession this sweep applied at an
    earlier checkpoint, an id in *swept_superseded*: it stays in, so a sweep
    that checkpoints judges the captures a single pass would have, and a
    second claim on it is refused at
    :func:`apply_supersessions` instead. *hidden_doc_ids* cannot answer that
    question: it holds the ids this sweep created, and says nothing about who
    stamped a row's lifecycle.

    This snapshot is read only to choose what the judge is shown, so nothing
    is lost by leaving these rows out of it. A deleted capture is not listed
    at all. The exact-duplicate check in :func:`adjudicate` does not read this
    snapshot and still sees every stored row, because a capture's id is
    derived from its text and re-putting it would un-archive the row.
    ``withheld`` is the subset of the returned ids that *egress* refuses to
    send to the judge (:mod:`trellis.llm.egress`): they are still loaded, so
    a near-duplicate of one is recognised as a match, but the judge is never
    shown their content. Omitted, *egress* is the gate for a route that is
    not declared local.
    """
    doc_store = registry.knowledge.document_store
    gate = egress if egress is not None else EgressGate(doc_store, local=False)
    existing: dict[str, str] = {}
    withheld: set[str] = set()
    offset = 0
    while True:
        page = doc_store.list_documents(limit=_LIST_PAGE_SIZE, offset=offset)
        if not page:
            break
        offset += len(page)
        for doc in page:
            doc_id = doc.get("doc_id", "")
            if (
                doc_id.startswith(id_prefix)
                and not is_chunk_doc_id(doc_id)
                and doc_id not in hidden_doc_ids
                and _judged_as_of_sweep_start(
                    doc_id, doc.get("metadata"), swept_superseded
                )
            ):
                existing[doc_id] = doc.get("content", "")
                if not gate.permits(doc_id, doc.get("metadata")):
                    withheld.add(doc_id)
        if len(page) < _LIST_PAGE_SIZE:
            break
    return existing, withheld


def _judged_as_of_sweep_start(
    doc_id: str,
    metadata: dict[str, Any] | None,
    swept_superseded: AbstractSet[str],
) -> bool:
    """Whether a stored capture read as current when the sweep began.

    Current now, or superseded by a stamp this sweep applied (and still
    superseded: a row archived since is out like any other).
    """
    state = lifecycle_state_of(metadata)
    if state == "current":
        return True
    return state == "superseded" and doc_id in swept_superseded


def adjudicate(
    registry: StoreRegistry,
    candidates: list[CandidateMemory],
    *,
    client: LLMClient | None,
    id_prefix: str,
    report: CaptureReport,
    dry_run: bool,
    hidden_doc_ids: AbstractSet[str] = frozenset(),
    swept_superseded: AbstractSet[str] = frozenset(),
    reput_doc_ids: AbstractSet[str] = frozenset(),
    withdrawn_claims: Mapping[str, str] | None = None,
) -> list[CandidateMemory]:
    """Reconcile candidates against stored captures; return the survivors.

    Mutates each surviving candidate's ``reconciliation`` marker (and
    ``updates_doc_id`` / ``supersedes_doc_id`` where applicable) so the writer
    can stamp it into document metadata. Reads the document store; its only
    write is the supersession repair of an exact duplicate, below.

    ``dry_run`` withholds the one remaining side effect — the
    ``MEMORY_OP_JUDGED`` emit. The model is still called and the verdicts are
    still computed, reported and returned: a dry run that stopped adjudicating
    would preview a *different* sweep from the one it is previewing.

    ``hidden_doc_ids`` are documents this sweep created at an earlier
    checkpoint. A sweep that writes once, at its end, never shows its own
    candidates to a later session's adjudication, and one that checkpoints must
    not start to: the ids are left out of the stored captures compared against
    and out of the exact-duplicate check, so a candidate is reconciled against
    what was stored before the sweep began and nothing else.
    ``reput_doc_ids`` are the other half of what an earlier checkpoint wrote:
    captures stored before the sweep that it only put again, a parent whose
    chunks had not landed. They were there when the sweep began, so they stay
    in the compared set (#1417), and the exact-duplicate check reads one as
    still unlanded, which is what a single pass would have found.
    ``swept_superseded`` serves the same end for the stamps: the captures this
    sweep stale-marked at an earlier checkpoint, still judged as the current
    rows they were when it began (:func:`_load_existing`).
    ``withdrawn_claims`` maps a row whose stored claim an earlier checkpoint
    declined and withdrew to the target it named: a later re-put of the row
    reads that claim back, as from the row it was stored as, so withdrawing a
    claim changes what is counted and never what a later checkpoint stamps.

    **A stored capture labelled above ``internal`` is never shown to the judge**
    unless the ``session_capture`` route is declared local
    (:mod:`trellis.llm.egress`). A candidate whose nearest match is such a
    capture is not judged: it is a plain ADD and is counted in
    ``report.candidates_skipped_egress_withheld``.

    **An exact duplicate counts only once it has landed.** The writer puts a
    document's parent row before its chunks, so a stored parent with this
    content may be one a run died in the middle of. :func:`record_landed` reads
    its chunk rows; when one is missing or different the candidate is not a
    duplicate of anything, skips the exact-duplicate branch, and goes through the
    near-duplicate judge like any other, whose verdicts are unchanged. The writer
    then rewrites the parent and its chunks.

    **An unlanded exact duplicate of this very candidate is not judged again.**
    Its stored parent already records what an earlier judge decided, so the
    candidate takes that verdict, its marker and the ids it names, and goes
    straight to the writer, which completes the chunk rows; the stale-mark is
    then applied by :func:`apply_supersessions` like any other survivor's,
    but only to a target that still reads as current when the candidate is
    adjudicated (:func:`_decline_stale_stored_claim`). A claim on any other
    target (archived, deprecated, superseded by another capture before the
    sweep or in a run killed before this one, deleted, or tombstoned) is
    never stamped, even if the same batch re-creates the target, and is
    still recorded: refused on ``supersessions_refused`` and withdrawn under
    ``stale_recheck``, or for a protected target failed on
    ``supersessions_failed`` under ``target_protected``. A target this sweep
    stamped at an earlier checkpoint is judged as the current row it was when
    the sweep began (``swept_superseded``), so the candidate keeps its claim
    and :func:`apply_supersessions` refuses it, as a single pass does (#1437).
    A claim is never dropped unrecorded (#1457).
    Judging it again would be a second verdict on a record that already has one:
    a NOOP would drop it with its chunks still missing, and a run with no judge
    would stamp ``add`` over a stored ``supersede`` and never mark the target.
    It adds nothing to the report's verdict counts, which the sweep that judged
    it already made.

    **An exact duplicate also repairs the supersession it names.** A document
    that claims ``supersedes_doc_id`` was written by an earlier sweep whose
    stale-mark may never have happened (the process died, or the store refused,
    between the write and :func:`apply_supersessions`). That sweep's session is
    left un-watermarked and judged again, its candidate lands here as an exact
    duplicate, and without this the retry would report clean while the target
    stays servable and unmarked. See :func:`_repair_supersession`.
    """
    doc_store = registry.knowledge.document_store
    event_log = registry.operational.event_log
    model_id = configured_model_id(registry)
    timeout = reconcile_timeout_seconds(registry)
    max_tokens = reconcile_completion_tokens(registry)

    egress = EgressGate.for_route(registry, LLMConsumer.SESSION_CAPTURE, doc_store)
    existing, withheld = _load_existing(
        registry, id_prefix, hidden_doc_ids, egress, swept_superseded
    )
    index = MinHashIndex()
    for doc_id, content in existing.items():
        index.add(doc_id, content)

    survivors: list[CandidateMemory] = []
    for candidate in candidates:
        chash = content_hash(candidate.content)
        exact = doc_store.get_by_hash(chash)
        exact_id = str(exact.get("doc_id", "")) if exact is not None else ""
        if (
            exact is not None
            and exact_id.startswith(id_prefix)
            and exact_id not in hidden_doc_ids
        ):
            # A row this sweep re-put has landed since, but had not when the
            # sweep began; a single pass would have found it unlanded.
            if exact_id not in reput_doc_ids and record_landed(
                doc_store, exact_id, candidate.content
            ):
                candidate.reconciliation = ReconcileDecision.NOOP.value
                report.candidates_reconciled_noop += 1
                if not dry_run:
                    _repair_supersession(registry, exact, report)
                continue
            if exact_id == candidate.doc_id:
                # Already in ``existing`` and ``index`` when it reads as
                # current, which loaded it; a non-current one is not judged.
                _take_stored_verdict(candidate, exact)
                _settle_stored_claim(
                    doc_store,
                    candidate,
                    (withdrawn_claims or {}).get(exact_id),
                    swept_superseded,
                )
                survivors.append(candidate)
                continue

        matches = [
            (mid, sim)
            for mid, sim in index.query(candidate.content)
            if sim < _NEAR_CEILING and mid in existing
        ]
        if matches and client is not None and matches[0][0] in withheld:
            # The nearest stored capture is labelled above ``internal`` and the
            # judge's route is not declared local: its content is not sent, so
            # there is no verdict and the candidate is a plain ADD.
            report.candidates_skipped_egress_withheld += 1
            candidate.reconciliation = ReconcileDecision.ADD.value
        elif matches and client is not None:
            match_id, similarity = matches[0]
            outcome = judge_reconcile(
                client,
                new_content=candidate.content,
                candidate=ReconcileCandidate(
                    doc_id=match_id,
                    content=existing[match_id],
                    similarity=similarity,
                ),
                timeout=timeout,
                model_id=model_id,
                max_tokens=max_tokens,
            )
            if not outcome.fallback and not dry_run:
                emit_reconcile_verdict(
                    event_log,
                    outcome=outcome,
                    new_content=candidate.content,
                    candidate=ReconcileCandidate(
                        doc_id=match_id,
                        content=existing[match_id],
                        similarity=similarity,
                    ),
                    subject_ref_type="document",
                    subject_ref_id=candidate.doc_id,
                )
            _apply_verdict(
                candidate,
                outcome_decision=outcome.decision,
                is_fallback=outcome.fallback,
                match_id=match_id,
                report=report,
            )
            if candidate.reconciliation == ReconcileDecision.NOOP.value:
                continue
        else:
            candidate.reconciliation = ReconcileDecision.ADD.value

        index.add(candidate.doc_id, candidate.content)
        existing[candidate.doc_id] = candidate.content
        survivors.append(candidate)
    return survivors


def _decline_stale_stored_claim(
    doc_store: DocumentStore,
    candidate: CandidateMemory,
    swept_superseded: AbstractSet[str],
) -> None:
    """Take a stored claim off *candidate* when its target is not one to stamp.

    Decided here, against the target as it reads when the candidate is
    adjudicated, and never again after the write: a target that is gone now
    but re-created by this same batch (its id is derived from its text) must
    not be stamped just because it exists by the time
    :func:`apply_supersessions` runs. The stamp rewrites the target's
    lifecycle record, so it goes only to one that still reads as current, as
    in :func:`_repair_supersession`. Kept on the candidate:

    * a claim on a current target;
    * one on a target already stamped with this very row as its successor:
      an earlier checkpoint applied it for a twin, and re-applying the same
      link is what a single pass does (#1417);
    * one on a target this sweep stamped for another capture: it was current
      when the sweep began, so a single pass would carry the claim to
      :func:`apply_supersessions` and refuse it there (#1437).

    Any other claim is taken off and recorded as :attr:`~trellis_workers.
    session_capture.models.CandidateMemory.declined_claim`, which
    :func:`apply_supersessions` counts and withdraws from the written row, so
    it is never dropped unrecorded (#1457).
    """
    target_id = candidate.supersedes_doc_id
    if not target_id:
        return
    target = doc_store.get(target_id)
    if target is None:
        candidate.supersedes_doc_id = None
        candidate.declined_claim = DeclinedClaim(target_id=target_id, state="deleted")
        return
    metadata = target.get("metadata")
    holder = declared_successor(metadata)
    if holder == candidate.doc_id or _judged_as_of_sweep_start(
        target_id, metadata, swept_superseded
    ):
        return
    candidate.supersedes_doc_id = None
    candidate.declined_claim = DeclinedClaim(
        target_id=target_id,
        state=lifecycle_state_of(metadata),
        holder=holder,
        protected=is_redaction_tombstone(target)
        or is_promoted_precedent_document(target_id),
    )


def _settle_stored_claim(
    doc_store: DocumentStore,
    candidate: CandidateMemory,
    withdrawn: str | None,
    swept_superseded: AbstractSet[str],
) -> None:
    """Keep or decline the claim a re-put candidate took from its stored row.

    *withdrawn* is the target an earlier checkpoint withdrew from that row,
    if any (:func:`_reread_withdrawn_claim`); otherwise the stored claim is
    judged by :func:`_decline_stale_stored_claim`.
    """
    if withdrawn and not candidate.supersedes_doc_id:
        _reread_withdrawn_claim(doc_store, candidate, withdrawn, swept_superseded)
    else:
        _decline_stale_stored_claim(doc_store, candidate, swept_superseded)


def _reread_withdrawn_claim(
    doc_store: DocumentStore,
    candidate: CandidateMemory,
    target_id: str,
    swept_superseded: AbstractSet[str],
) -> None:
    """Judge a claim an earlier checkpoint withdrew as if the row still held it.

    The row was stored claiming *target_id*; this sweep declined that claim,
    counted it and withdrew it. Without the withdrawal a later re-put would
    read the claim off the row and :func:`_decline_stale_stored_claim` would
    judge it against the target as it reads now, which may be current again
    (a deleted capture re-created by an earlier checkpoint, its id derived
    from its text). So the same decision is made here. A claim kept goes back
    on the candidate under the ``supersede`` marker it was stored with; one
    declined again was already counted and stays withdrawn, uncounted.
    """
    candidate.supersedes_doc_id = target_id
    _decline_stale_stored_claim(doc_store, candidate, swept_superseded)
    if candidate.supersedes_doc_id:
        candidate.reconciliation = ReconcileDecision.SUPERSEDE.value
    candidate.declined_claim = None


def _take_stored_verdict(candidate: CandidateMemory, stored: dict[str, Any]) -> None:
    """Copy the markers of *stored*, this candidate's own parent row, onto it.

    The writer merges stored metadata under the fresh, so a marker left off the
    candidate would overwrite the stored one with a different verdict. A row
    with no marker, written before markers existed, is an ADD.
    """
    metadata = stored.get("metadata") or {}
    marker = metadata.get(RECONCILIATION_KEY)
    candidate.reconciliation = (
        marker if isinstance(marker, str) and marker else ReconcileDecision.ADD.value
    )
    supersedes = metadata.get(SUPERSEDES_DOC_KEY)
    if isinstance(supersedes, str) and supersedes:
        candidate.supersedes_doc_id = supersedes
    updates = metadata.get(UPDATES_DOC_KEY)
    if isinstance(updates, str) and updates:
        candidate.updates_doc_id = updates


def _apply_verdict(
    candidate: CandidateMemory,
    *,
    outcome_decision: ReconcileDecision,
    is_fallback: bool,
    match_id: str,
    report: CaptureReport,
) -> None:
    """Translate a verdict into candidate markers. No store side effects."""
    if is_fallback:
        candidate.reconciliation = MARKER_SKIPPED
        return
    if outcome_decision == ReconcileDecision.NOOP:
        candidate.reconciliation = ReconcileDecision.NOOP.value
        report.candidates_reconciled_noop += 1
        return
    if outcome_decision == ReconcileDecision.SUPERSEDE:
        # The marker only; the SCD-2 stale-mark it implies is applied by
        # apply_supersessions once both documents exist.
        candidate.reconciliation = ReconcileDecision.SUPERSEDE.value
        candidate.supersedes_doc_id = match_id
        report.candidates_reconciled_supersede += 1
        return
    if outcome_decision == ReconcileDecision.UPDATE:
        candidate.reconciliation = ReconcileDecision.UPDATE.value
        candidate.updates_doc_id = match_id
        return
    candidate.reconciliation = ReconcileDecision.ADD.value


def apply_supersessions(
    doc_store: DocumentStore,
    written: list[CandidateMemory],
    report: CaptureReport,
    *,
    vector_store: VectorStore | None,
    stamped: set[str] | None = None,
    withdrawn: dict[str, str] | None = None,
) -> None:
    """Stale-mark every superseded doc, after the successors are persisted.

    The id of each target stamped is added to *stamped* as it lands, so one
    applied before a later raise is still recorded: the sweep keeps judging
    these as the current rows they were when it began
    (:func:`_load_existing`'s ``swept_superseded``). Each declined stored
    claim withdrawn is added to *withdrawn* (successor id to target id), which
    :func:`adjudicate` reads back as ``withdrawn_claims``.

    ``vector_store`` is required rather than defaulted to ``None`` for the
    same reason :func:`~trellis.mcp.reconcile.mark_document_superseded` makes
    it required: both writes below stamp a lifecycle marker, and a lifecycle
    stamp the vector row never sees is #337 exactly. A default would let a
    caller forget it and still typecheck.

    Call this only from the live write path, once ``_write_records`` has run.
    A supersession is a claim about two documents, so both have to exist for
    it to be true: the successor is checked here (a candidate the write seam
    dropped supersedes nothing) and the target's existence is
    ``mark_document_superseded``'s return, which is *read*, counted on
    ``CaptureReport.supersessions_failed`` and warned about rather than
    discarded (#407). The warning's ``kind`` follows the reason returned: a
    vanished target is ``supersede_target_missing``, and a promoted
    precedent's row or a redaction tombstone, which the seam refuses to
    stamp, is ``supersede_target_protected`` (#994, #1039). The sweep's own
    candidates come
    from :func:`_load_existing`, which reads only the capture id prefix, so
    the second is not reachable from a sweep today; it is mapped here so a
    wider loader cannot report a protected target as missing.

    **A target that is no longer current is never stamped; it is refused**
    and counted on ``CaptureReport.supersessions_refused``, not
    ``supersessions_failed``: the store did what it was asked, and the verdict
    was overtaken. Two cases:

    * The target already names a different successor (#1411). Stamping it
      would overwrite ``superseded_by``, losing the link to the successor
      that holds it, and with supersession pairwise
      (:func:`~trellis.retrieve.lifecycle.partition_superseded`) that
      successor and this one would both read as current. The common reach is
      two candidates of one sweep that claim the same stored capture: both
      are judged against it as it was when the sweep began, and the first
      claim applied holds it, whether the second comes in the same call or
      at a later checkpoint. Warned as ``supersede_target_already_superseded``
      with ``existing_successor_id``.
    * The target is archived or deprecated (or superseded with no readable
      successor). The stamp rewrites the lifecycle record, so it would
      un-archive the row and return it to packs; :func:`_repair_supersession`
      and the stored-verdict path in :func:`adjudicate` decline the same
      targets. Warned as ``supersede_target_not_current`` with
      ``target_state``.

    A stored claim :func:`adjudicate` already declined
    (``candidate.declined_claim``) is not tried at all: it is counted the
    same way, with ``target_state: "deleted"`` for a target that was gone,
    and withdrawn (:func:`_record_declined_claim`). A claim is counted once
    per call however many twin re-puts of one capture carry it.

    Either way the successor's claim is withdrawn under ``stale_recheck``,
    which records that it was judged against a capture that is not the
    current one now; nothing re-judges it automatically (the re-judge sweep
    reads only the skipped marker). A target that already names *this*
    successor is the same link applied again: it is left as it is, and is
    neither a failure nor a refusal.

    A protected target (a redaction tombstone, whose state reads
    ``archived``, or a promoted precedent's row) is checked first and goes
    to :func:`mark_document_superseded`, which declines it: that stays a
    ``supersede_target_protected`` failure under ``target_protected`` (#994),
    not a refusal.
    """
    #: ``(successor, target)`` pairs already handled in this call. Twin
    #: re-puts of one capture in one batch carry the same claim, and it is
    #: one claim: counted once, whatever the batch size (#1457).
    handled: set[tuple[str, str]] = set()
    for candidate in written:
        declined = candidate.declined_claim
        if declined is not None and not candidate.supersedes_doc_id:
            key = (candidate.doc_id, declined.target_id)
            if key not in handled:
                handled.add(key)
                _record_declined_claim(
                    doc_store,
                    candidate.doc_id,
                    declined,
                    report,
                    vector_store,
                    withdrawn,
                )
            continue
        match_id = candidate.supersedes_doc_id
        if not match_id:
            continue
        if (candidate.doc_id, match_id) in handled:
            continue
        handled.add((candidate.doc_id, match_id))
        successor = doc_store.get(candidate.doc_id)
        if successor is None:
            # The successor never landed. Stale-marking now would point
            # ``superseded_by`` at nothing — the same defect aimed the other
            # way. There is no stored claim to withdraw either.
            _record_supersede_failure(
                report, "supersede_successor_missing", match_id, candidate.doc_id
            )
            continue
        target = doc_store.get(match_id)
        if target is not None:
            metadata = target.get("metadata")
            state = lifecycle_state_of(metadata)
            holder = declared_successor(metadata)
            if holder == candidate.doc_id:
                continue
            protected = is_redaction_tombstone(
                target
            ) or is_promoted_precedent_document(match_id)
            if not protected and state != "current":
                _refuse_supersession(
                    doc_store,
                    report,
                    match_id,
                    candidate.doc_id,
                    successor,
                    state=state,
                    holder=holder,
                    vector_store=vector_store,
                )
                continue
        if not _stamp_or_withdraw(
            doc_store,
            candidate.doc_id,
            successor,
            match_id,
            report,
            vector_store=vector_store,
        ):
            continue
        if stamped is not None:
            stamped.add(match_id)
        if (successor.get("metadata") or {}).get(SUPERSEDES_DOC_KEY) != match_id:
            # A claim an earlier checkpoint withdrew, read back and applied
            # (_reread_withdrawn_claim): a re-put whose row is unchanged is not
            # rewritten, so the successor gets its claim back here.
            _restore_supersede_claim(
                doc_store, candidate.doc_id, successor, match_id, vector_store
            )


def _record_declined_claim(
    doc_store: DocumentStore,
    successor_id: str,
    declined: DeclinedClaim,
    report: CaptureReport,
    vector_store: VectorStore | None,
    withdrawn: dict[str, str] | None,
) -> None:
    """Count and withdraw a stored claim :func:`adjudicate` declined.

    Each claim withdrawn is added to *withdrawn*, successor id to target id.

    Nothing is stamped: the decision was made against the target as it read
    then. A protected target is a ``supersede_target_protected`` failure
    withdrawn under ``target_protected``, as :func:`_stamp_or_withdraw`
    records one; any other, a deleted one included, is a refusal withdrawn
    under ``stale_recheck`` (:func:`_refuse_supersession`). A successor that
    never landed, or whose row no longer carries the claim, has nothing to
    withdraw and is not counted.
    """
    successor = doc_store.get(successor_id)
    if successor is None:
        return
    metadata = successor.get("metadata") or {}
    if metadata.get(SUPERSEDES_DOC_KEY) != declined.target_id:
        return
    if withdrawn is not None:
        withdrawn[successor_id] = declined.target_id
    if declined.protected:
        _record_supersede_failure(
            report, "supersede_target_protected", declined.target_id, successor_id
        )
        _withdraw_supersede_claim(
            doc_store,
            successor_id,
            successor,
            reason=ReconcileFallbackReason.TARGET_PROTECTED,
            vector_store=vector_store,
        )
        return
    _refuse_supersession(
        doc_store,
        report,
        declined.target_id,
        successor_id,
        successor,
        state=declined.state,
        holder=declined.holder,
        vector_store=vector_store,
    )


def _refuse_supersession(
    doc_store: DocumentStore,
    report: CaptureReport,
    old_doc_id: str,
    new_doc_id: str,
    successor: dict[str, Any],
    *,
    state: str,
    holder: str | None,
    vector_store: VectorStore | None,
) -> None:
    """Count, warn about and withdraw a claim on a target no longer current.

    Ids and the lifecycle state only, never text.
    """
    warning: dict[str, Any]
    if holder is not None:
        warning = {
            "kind": "supersede_target_already_superseded",
            "old_doc_id": old_doc_id,
            "new_doc_id": new_doc_id,
            "existing_successor_id": holder,
        }
    else:
        warning = {
            "kind": "supersede_target_not_current",
            "old_doc_id": old_doc_id,
            "new_doc_id": new_doc_id,
            "target_state": state,
        }
    logger.warning(warning["kind"], **{k: v for k, v in warning.items() if k != "kind"})
    report.supersessions_refused += 1
    report.warnings.append(warning)
    _withdraw_supersede_claim(
        doc_store,
        new_doc_id,
        successor,
        reason=ReconcileFallbackReason.STALE_RECHECK,
        vector_store=vector_store,
    )


def _stamp_or_withdraw(
    doc_store: DocumentStore,
    successor_id: str,
    successor: dict[str, Any],
    match_id: str,
    report: CaptureReport,
    *,
    vector_store: VectorStore | None,
) -> bool:
    """Stale-mark *match_id* as superseded by a stored *successor*, or give up.

    A refusal is counted and warned about, and the successor stops claiming a
    supersession that did not happen. Returns whether the stamp was applied.
    """
    refusal = mark_document_superseded(
        doc_store,
        old_doc_id=match_id,
        new_doc_id=successor_id,
        vector_store=vector_store,
    )
    if refusal is None:
        return True
    # mark_document_superseded logs the refusal; the report is what an
    # operator reading the sweep sees, and the successor must stop
    # claiming a supersession that did not happen.
    kind = (
        "supersede_target_protected"
        if refusal is ReconcileFallbackReason.TARGET_PROTECTED
        else "supersede_target_missing"
    )
    _record_supersede_failure(report, kind, match_id, successor_id)
    _withdraw_supersede_claim(
        doc_store,
        successor_id,
        successor,
        reason=refusal,
        vector_store=vector_store,
    )
    return False


def _repair_supersession(
    registry: StoreRegistry, stored: dict[str, Any], report: CaptureReport
) -> None:
    """Apply the supersession a stored capture names but its target lacks.

    ``stored`` is a document an exact-duplicate check just matched. When its
    metadata names ``supersedes_doc_id`` and that target carries no superseded
    marker, the stale-mark is applied now, through the same seam
    :func:`apply_supersessions` uses (so a vanished or protected target is
    counted and the claim withdrawn the same way). Idempotent: a target that
    already declares a successor, this document or another, is left alone, and
    a withdrawn claim leaves no key to act on a second time. Live runs only;
    the caller skips a dry run.

    Stamps only a target that reads as current. One that is archived or
    superseded is left as it is, because the stamp rewrites the lifecycle record
    and would return an archived document to packs. One that is gone is never
    stamped either, and its claim is a counted refusal, withdrawn under
    ``stale_recheck``, exactly as for an unlanded claimant whose stored claim
    :func:`adjudicate` declines: ``supersessions_refused`` with
    ``supersede_target_not_current`` and ``target_state: "deleted"``, not a
    failure. A target an
    operator restored (``state == "current"``) reads the same as one never
    stamped, so a re-sweep supersedes it again; the store cannot tell the two
    apart and this does not try to.
    """
    metadata = stored.get("metadata") or {}
    match_id = metadata.get(SUPERSEDES_DOC_KEY)
    if not isinstance(match_id, str) or not match_id:
        return
    doc_store = registry.knowledge.document_store
    target = doc_store.get(match_id)
    if target is None:
        _refuse_supersession(
            doc_store,
            report,
            match_id,
            str(stored.get("doc_id", "")),
            stored,
            state="deleted",
            holder=None,
            vector_store=resolve_vector_store(registry),
        )
        return
    if lifecycle_state_of(target.get("metadata")) != "current":
        return
    _stamp_or_withdraw(
        doc_store,
        str(stored.get("doc_id", "")),
        stored,
        match_id,
        report,
        vector_store=resolve_vector_store(registry),
    )


def _record_supersede_failure(
    report: CaptureReport, kind: str, old_doc_id: str, new_doc_id: str
) -> None:
    """Count and describe one supersession that could not be applied."""
    report.supersessions_failed += 1
    report.warnings.append(
        {"kind": kind, "old_doc_id": old_doc_id, "new_doc_id": new_doc_id}
    )


def _restore_supersede_claim(
    doc_store: DocumentStore,
    doc_id: str,
    stored: dict[str, Any],
    target_id: str,
    vector_store: VectorStore | None,
) -> None:
    """Put a stamped supersession's claim back on its successor, metadata-only."""
    metadata = dict(stored.get("metadata") or {})
    metadata[SUPERSEDES_DOC_KEY] = target_id
    metadata[RECONCILIATION_KEY] = ReconcileDecision.SUPERSEDE.value
    put_document(
        doc_store,
        vector_store,
        doc_id,
        stored["content"],
        metadata,
        preserve_updated_at=True,
    )


def _withdraw_supersede_claim(
    doc_store: DocumentStore,
    doc_id: str,
    stored: dict[str, Any],
    *,
    reason: ReconcileFallbackReason,
    vector_store: VectorStore | None,
) -> None:
    """Strip an unapplied ``supersedes_doc_id`` off a written successor.

    The marker is rewritten to the one *reason* maps to — ``stale_recheck`` for
    a vanished target or one no longer current, ``target_protected`` for a
    precedent's row or a redaction tombstone — through the same
    :func:`~trellis.mcp.reconcile.marker_for_fallback` ``mcp.server`` uses for
    a verdict it declined to apply. The two stay distinct so a reader can
    tell a target that changed under the verdict from one that may never be
    stamped; neither is re-judged automatically, since the re-judge sweep
    reads only the skipped marker. Metadata-only, so
    ``preserve_updated_at`` (#397): withdrawing a claim is not a modification
    of the memory and must not reset its recency clock.
    """
    metadata = {
        k: v
        for k, v in (stored.get("metadata") or {}).items()
        if k != SUPERSEDES_DOC_KEY
    }
    metadata[RECONCILIATION_KEY] = marker_for_fallback(reason)
    put_document(
        doc_store,
        vector_store,
        doc_id,
        stored["content"],
        metadata,
        preserve_updated_at=True,
    )
