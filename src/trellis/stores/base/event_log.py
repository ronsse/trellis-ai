"""EventLog — abstract interface, Event model, and EventType enum.

Also home to :func:`scan_events`, the capped-read helper every analyzer
should use instead of calling :meth:`EventLog.get_events` with a bare
``limit``. See its docstring for why (#374).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any, Literal, TypeVar

import structlog
from pydantic import Field

from trellis.core.base import TrellisModel, VersionedModel, utc_now
from trellis.core.ids import generate_ulid
from trellis.core.text_safety import scrub_jsonb_unsafe

logger = structlog.get_logger(__name__)

#: Sort order for ``EventLog.get_events``. ``"asc"`` returns the oldest
#: events first (chronological), ``"desc"`` returns the most recent
#: events first. The default is ``"asc"`` so existing analytics callers
#: that consume events in chronological order keep working without a
#: change. Callers that short-circuit on the first match (duplicate
#: checks, "find latest" lookups) should pass ``order="desc"`` so the
#: ``limit`` cap doesn't truncate the recent end of the log.
EventOrder = Literal["asc", "desc"]


class EventType(StrEnum):
    """Event types for the experience graph domain."""

    # Trace lifecycle
    TRACE_INGESTED = "trace.ingested"
    TRACE_UPDATED = "trace.updated"
    TRACE_OUTCOME_RECORDED = "trace.outcome_recorded"

    # Entity lifecycle
    ENTITY_CREATED = "entity.created"
    ENTITY_UPDATED = "entity.updated"
    ENTITY_MERGED = "entity.merged"
    ENTITY_DELETED = "entity.deleted"

    # Evidence lifecycle
    EVIDENCE_INGESTED = "evidence.ingested"
    EVIDENCE_ATTACHED = "evidence.attached"
    #: Emitted by the ``evidence.ingest`` handler beside ``MUTATION_EXECUTED``
    #: when the write replaced an existing document row and changed its
    #: content or a metadata value (#1319; see
    #: :mod:`trellis.mutate.overwrite_record`). A re-put that changes nothing
    #: emits none. ``entity_id`` is the document id. Payload: ``{doc_id,
    #: command_id, operation, requested_by, diff_state,
    #: replaced_redaction_tombstone, content_changed, old_content_sha256,
    #: new_content_sha256, metadata_keys_{added,removed,changed},
    #: metadata_keys_{added,removed,changed}_truncated}`` plus
    #: ``requested_by_claim`` where the surface overrode one. Digests and key
    #: names only, never text or values; each list is capped at 32 names and a
    #: name over 64 characters is its ``sha256:`` digest. An ``unresolved``
    #: record carries no diff keys. Writes that bypass the handler and call
    #: ``put_document`` directly emit none.
    DOCUMENT_OVERWRITTEN = "document.overwritten"

    # Precedent lifecycle
    PRECEDENT_PROMOTED = "precedent.promoted"
    PRECEDENT_DEMOTED = "precedent.demoted"
    PRECEDENT_REINSTATED = "precedent.reinstated"
    #: Emitted by :class:`~trellis_workers.learning.miner.PrecedentMiner` for
    #: a precedent it mined from traces. A mined *candidate*, not a promoted
    #: precedent: it is ungoverned (written straight to the event log, past
    #: ``MutationExecutor``), carries no human approval, and is never served
    #: by ``list_precedents`` / ``get_lessons`` / ``GET /precedents``, which
    #: read :attr:`PRECEDENT_PROMOTED` only. Before this type existed the
    #: miner emitted :attr:`PRECEDENT_PROMOTED` with
    #: ``source="precedent_miner"``; those historical rows are still in
    #: existing logs, and :func:`~trellis.retrieve.precedents.is_miner_candidate_event`
    #: tells readers to skip them. Payload: ``{action, title, confidence}``
    #: for an LLM-mined candidate, ``{action, trace_id, outcome_status}`` for
    #: a deterministic one; ``entity_id`` is the candidate's precedent id.
    #: The governed ``precedent.candidate`` operation also writes this type,
    #: under the executor's source, with ``{action, candidate_id, record}``
    #: (a ``PrecedentRecord``). Candidates live only here and are never served.
    PRECEDENT_CANDIDATE_MINED = "precedent.candidate_mined"

    # Corrections (``trellis.feedback.corrections``)
    #: An agent proposed corrected text for a stored item through MCP
    #: ``propose_correction``. ``entity_id`` is the proposal id. Payload:
    #: ``{proposal_id, target_id, reason, proposed_by, content_digest,
    #: content_length, sensitivity, corrected_content}`` plus ``pack_id`` and
    #: ``evidence_uri`` when given. The proposed text lives only here, in the
    #: Operational Plane, so it is never served; nothing about the target
    #: changes until a reviewer applies it.
    CORRECTION_PROPOSED = "correction.proposed"
    #: ``trellis curate corrections apply`` chose the id it is about to write
    #: the corrected text under, before writing it. Payload: ``{proposal_id,
    #: target_id, successor_id}``. A document is a proposal's own successor
    #: only if one of these events names its id; no document metadata decides
    #: that. An event with no document behind it (an apply that stopped before
    #: the write) is inert.
    CORRECTION_APPLY_STARTED = "correction.apply_started"
    #: A reviewer applied a proposal: the corrected text was stored as a new
    #: memory superseding the target. Payload: ``{proposal_id, target_id,
    #: decision, reason, successor_id}``.
    CORRECTION_APPLIED = "correction.applied"
    #: A reviewer rejected a proposal; nothing served changed. Payload:
    #: ``{proposal_id, target_id, decision, reason}``.
    CORRECTION_REJECTED = "correction.rejected"

    # Policy
    POLICY_CREATED = "policy.created"
    POLICY_VIOLATED = "policy.violated"

    # Pack
    PACK_ASSEMBLED = "pack.assembled"
    #: Optional assembly-time quality score emitted by
    #: :class:`~trellis.retrieve.pack_builder.PackBuilder` when an evaluator
    #: hook returns a :class:`~trellis.retrieve.evaluate.QualityReport`. Joins
    #: to :attr:`FEEDBACK_RECORDED` via ``pack_id`` so downstream analysis can
    #: correlate per-dimension scores with task success. Never fires when no
    #: evaluator is configured — zero noise for consumers who don't opt in.
    PACK_QUALITY_SCORED = "pack.quality_scored"
    #: Emitted by the MCP ``get_items`` batch fetch-by-id tool (#305) so a
    #: full-body fetch stays attributable to the pack whose index served
    #: the ids. Payload schema: ``{pack_id, requested_item_ids,
    #: served_item_ids, not_found_item_ids, withheld_item_ids,
    #: omitted_item_ids, response_tokens, budget_tokens}``.
    #: ``withheld_item_ids`` is the subset of ``not_found_item_ids`` that
    #: resolved to a row the caller may not read (the caller is answered
    #: not-found for both). On this event it means clearance or precedent
    #: refusals only, unlike ``PACK_ASSEMBLED``'s ``withholding`` block, which
    #: also counts serving gates such as noise and supersession. Rows written before
    #: it existed lack the key; a public-only caller's graph and trace ids are
    #: never looked up, and for that caller a stored document row that fails to
    #: parse reads as absent, so neither is counted in it (#1264).
    #: ``pack_id`` is ``None`` for a fetch with no originating pack;
    #: ``omitted_item_ids`` are ids that resolved but did not fit the token
    #: budget (re-fetchable);
    #: ``entity_id`` carries the pack_id when present, so the event joins
    #: to ``PACK_ASSEMBLED`` / ``FEEDBACK_RECORDED`` the same way
    #: ``PACK_QUALITY_SCORED`` does.
    PACK_ITEMS_FETCHED = "pack.items_fetched"
    #: A pack served to a public-only caller (an ``external`` API key). It is
    #: deliberately not ``PACK_ASSEMBLED``: that event feeds the pack-effect
    #: holdout, session dedup, attribution and promotion, and a caller that
    #: reads only ``public`` documents (and is refused feedback) must move
    #: none of them. The payload is ``{pack_id, served_item_ids, count,
    #: key_id}`` -- what the key read, answerable after the fact -- and
    #: ``entity_id`` carries the pack_id.
    PUBLIC_PACK_SERVED = "pack.public_served"

    #: One authenticated read by an API key, on REST or MCP: what the key was
    #: served. Recorded at the transport boundary
    #: (:mod:`trellis.core.access_log`), never by retrieval, and deliberately
    #: not ``PACK_ASSEMBLED``: no holdout, dedup, attribution or promotion
    #: reader may take it for a served pack. The payload is ``{key_id,
    #: surface, route, item_count, item_ids, item_ids_truncated}``;
    #: ``item_ids`` is capped at ``MAX_LOGGED_ITEM_IDS`` and ``item_count`` is
    #: the count of ids the boundary could name (REST: the items in the
    #: answer's body; MCP: the pack ids the answer printed), or ``None`` when
    #: the route or tool names none, so a cut is visible. No document text, no query or
    #: intent text, no secret. ``entity_id`` carries the key id. A call with
    #: no key (local or anonymous) records nothing.
    KEY_READ = "access.key_read"

    #: The access-log step failed (``trellis.core.access_log``). The step is
    #: advisory and wrapped whole, so a failure never fails the read; this row
    #: is how an operator learns reads went unrecorded. At most one per
    #: minute per process. Payload: ``{surface, error_type, dropped_reads,
    #: failed_reads}``: the exception class name only (a message can carry a
    #: DSN), and how many reads the writer's queue refused and how many emits
    #: raised since the last signal that was written.
    ACCESS_LOG_FAILED = "access.log_failed"

    # Graph
    LINK_CREATED = "link.created"
    LINK_REMOVED = "link.removed"
    LABEL_ADDED = "label.added"
    LABEL_REMOVED = "label.removed"
    #: Emitted by :meth:`GraphStore.compact_versions` — records the cutoff,
    #: per-table drop counts, and the ``valid_to`` range of the compacted
    #: rows. Closes Gap 4.2 by giving operators an audit trail for SCD2
    #: retention runs without preserving the rows themselves.
    GRAPH_VERSIONS_COMPACTED = "graph.versions_compacted"
    #: Emitted by :meth:`BlobStore.sweep_expired` — records the cutoff
    #: and per-bucket counts of deleted / skipped / errored blobs.
    #: Closes Gap 4.4 by giving operators an audit trail for blob TTL
    #: retention runs. Dry runs emit the event with ``dry_run=True``.
    BLOB_GC_SWEPT = "blob.gc_swept"
    #: Emitted by ``RedactionApplyHandler`` (``redaction.apply``) after a
    #: graph entity is hard-purged: all SCD-2 version rows, every edge
    #: version touching the node (cascade), its alias rows, and its
    #: vector-store entry. The payload carries the audit justification,
    #: counts, and id pointers only — never the purged name/properties —
    #: so the append-only log records *that* a redaction happened and its
    #: shape without re-containing what was removed. Payload schema:
    #: ``{target_id, target_kind, reason, command_id, requested_by,
    #: node_versions_purged, edges_purged, aliases_purged, vector_deleted,
    #: document_ids, linked_observation_ids, linked_measurement_ids}``
    #: (the entity type rides the event's ``entity_type`` column).
    #: ``node_versions_purged`` is exact (history length); ``edges_purged``
    #: / ``aliases_purged`` count rows current at redaction time while the
    #: cascade removes all versions. ``document_ids`` is the union of the
    #: purged node's document links across all versions so a future
    #: document-level redaction can locate them;
    #: ``linked_observation_ids`` / ``linked_measurement_ids`` point at the
    #: surviving Observation/Measurement nodes about the subject (not
    #: cascaded — redact individually). ``command_id`` joins this semantic
    #: event to the executor's ``MUTATION_EXECUTED`` audit event. When the
    #: target is a document (or chunk) that promoted precedents copied an
    #: excerpt from, ``scrubbed_precedent_ids`` / ``scrubbed_precedent_count``
    #: name the precedents scrubbed (ids and count only); both keys are
    #: absent when none were. ``documents_tombstoned`` names the document
    #: rows blanked (the target's own and its ``#chunk-N`` fragments) and
    #: ``precedent_vectors_to_reembed`` the scrubbed precedents whose vector
    #: row was deleted and not re-embedded; each is absent when empty.
    REDACTION_APPLIED = "redaction.applied"

    #: Emitted by :class:`~trellis.mutate.handlers.RetentionPruneHandler`
    #: for every ``retention.prune`` run, dry or not. Phase one is
    #: *archival*: the payload carries the resolved ``criteria``, per-kind
    #: counts, the operator's ``reason``, and a **capped** sample of item
    #: ids (``item_ids``, the ``_LINKED_SIGNAL_LIMIT`` convention — a
    #: follow-up pointer, not an exhaustive index; ``archived`` is the
    #: authoritative count). ``dry_run=True`` means nothing was written and
    #: the ids are a preview of what a real run would take.
    #: ``scan_truncated=True`` means the candidate set is a prefix of the
    #: real population because the scan cap bit first. ``command_id`` joins
    #: this semantic event to the executor's ``MUTATION_EXECUTED``.
    RETENTION_PRUNED = "retention.pruned"

    #: Emitted by :class:`~trellis.mutate.handlers.RetentionRestoreHandler`
    #: when archived items are returned to ``Lifecycle.state="current"``.
    #: A distinct verb from ``RETENTION_PRUNED`` so "what did we walk back,
    #: and why" is a single query rather than a filter over prune events.
    #: Payload carries the operator's ``reason``, ``restored`` / ``skipped``
    #: counts and the item ids — restore is corrective, so the ids are the
    #: point and are not sampled.
    RETENTION_RESTORED = "retention.restored"

    #: Emitted by :class:`~trellis.mutate.handlers.RetentionArchiveHandler`
    #: when one named document is archived (``trellis curate archive``). A
    #: distinct verb from ``RETENTION_PRUNED``, whose payload describes a
    #: criteria run. Payload carries the operator's ``reason``, the
    #: ``command_id`` and ``requested_by``, the ``doc_id``, its ``outcome``
    #: (``archived`` / ``already_archived``, or ``not_written`` when the
    #: archive write failed) and ``unsuperseded_target_ids``: every
    #: document whose superseded stamp named this one and was cleared by the
    #: same command. ``cleared_stamps``
    #: holds one entry per cleared stamp, ``{target_id, lifecycle,
    #: content_sha256}``: the removed ``Lifecycle`` record and the SHA-256 of
    #: the body it was removed from, which ``retention.restore`` compares
    #: before putting the stamp back. A restore reading the event adds
    #: ``cleared_at`` (the event's ``occurred_at``) to each entry; it is not
    #: stored. ``documents_scanned`` counts the rows the stamp scan read, and
    #: ``scan_truncated`` says it stopped at its cap. Digests only, never
    #: text: the body is never in the payload. A command that fails part-way
    #: adds ``error`` (the exception class name).
    RETENTION_ARCHIVED = "retention.archived"

    #: Emitted by
    #: :class:`~trellis.mutate.handlers.content_tags.ContentTagsLiftNoiseHandler`
    #: when an operator lifts one document's noise demotion (``trellis curate
    #: lift-noise``, #1456). Payload carries ``doc_id``, the operator's
    #: ``reason``, ``command_id``, ``requested_by``,
    #: ``previous_signal_quality`` (always ``noise``), ``signal_quality`` (the
    #: value written), ``lifted_chunk_ids`` (the parent's chunk rows lifted
    #: with it), ``vector_mirror`` (the document's vector-row outcome) and
    #: ``vector_mirror_failed_ids``.
    CONTENT_TAGS_NOISE_LIFTED = "content_tags.noise_lifted"

    # Feedback
    FEEDBACK_RECORDED = "feedback.recorded"

    # Advisory lifecycle (soft-suppression + restore — see Gap 2.1)
    ADVISORY_SUPPRESSED = "advisory.suppressed"
    ADVISORY_RESTORED = "advisory.restored"
    # Advisory fitness drift — regime shift vs. gradual update (Gap 2.4).
    # Smoothed confidence updates mask fast shifts; this event surfaces
    # them so operators can review before the smoothing absorbs them.
    ADVISORY_DRIFT_DETECTED = "advisory.drift_detected"

    #: One per ``run_curation_cycle`` call (the nightly ``worker curate``
    #: cron and every ``--interval`` tick), carrying the same counters
    #: ``--format json`` reports. Before this, the cycle's only durable
    #: record was a structlog line a cron wrapper piped to a host-only
    #: log file the API container cannot read — invisible to
    #: ``GET /api/v1/loops`` and to any operator not tailing that file
    #: Emitted fail-soft: a broken EventLog must never fail the
    #: cycle whose health it is reporting.
    CURATE_CYCLE_COMPLETED = "curate.cycle_completed"

    #: One per ``worker tune`` invocation (live runs only — see
    #: :data:`CURATE_CYCLE_COMPLETED`'s dry-run rule, which this mirrors),
    #: carrying the same :func:`report_to_dict` counters ``--format json``
    #: reports. A pass that promotes nothing already emits zero
    #: proposal-level events, so without this ``GET /api/v1/loops`` cannot
    #: tell "the tuner ran and found nothing to do" from "the tuner has
    #: never run".
    TUNE_CYCLE_COMPLETED = "tune.cycle_completed"

    # Classification refresh (stale-tag reclassification — see Gap 1.1)
    TAGS_REFRESHED = "tags.refreshed"
    #: Emitted by a classifier when its upstream signal source fails and
    #: the classifier degrades to a sentinel result (rather than raising)
    #: so callers can keep flowing through the pipeline. First user:
    #: :class:`~trellis.classify.classifiers.llm.LLMFacetClassifier`,
    #: which emits this event when
    #: :class:`~trellis_workers.enrichment.service.EnrichmentService`
    #: returns ``result.success=False`` and the classifier returns
    #: ``ClassificationResult(needs_llm_review=True, tags={}, confidence=0.0)``.
    #: Payload schema (all keys required when ``event_log`` is wired):
    #: ``{classifier_id, upstream_failure_kind, subject_entity_id,
    #: degraded_to}``. ``classifier_id`` is the classifier's stable
    #: ``name`` property (e.g. ``"llm_facet"``). ``upstream_failure_kind``
    #: is a short slug describing why the upstream signal was unusable
    #: (e.g. ``"enrichment_failure"`` when the only signal is
    #: ``EnrichmentResult.success=False`` with no further structure).
    #: ``subject_entity_id`` identifies the item being classified — falls
    #: back to ``None`` when the caller did not supply one.
    #: ``degraded_to`` names the sentinel outcome the classifier chose
    #: (today: ``"needs_llm_review"``); analyzers can join on this value
    #: to count degradation modes per classifier. Joins to
    #: :attr:`EXTRACTION_FAILED` via ``subject_entity_id`` + timestamp
    #: when the upstream emitted its own failure event.
    CLASSIFICATION_DEGRADED = "classification.degraded"

    # Memory (save_memory MCP tool / unstructured observation ingestion)
    MEMORY_STORED = "memory.stored"

    #: Emitted once per ``trellis ingest corpus`` run
    #: (:func:`trellis.ingest_corpus.sync_corpus`) with the run counts —
    #: ingested / updated / moved / skipped / pruned / prune_withheld /
    #: chunks_written / warnings. Dry runs emit it too, flagged
    #: ``dry_run=True`` (same convention as :attr:`BLOB_GC_SWEPT`).
    #: Per-document signals ride the existing :attr:`MEMORY_STORED` event;
    #: this is the run-level audit record. See
    #: ``docs/design/adr-corpus-ingestion.md`` §4.
    CORPUS_SYNCED = "corpus.synced"

    #: Emitted once per session-capture sweep
    #: (:func:`trellis_workers.session_capture.run_capture`) with the whole
    #: session funnel — seen / ephemeral / watermark-skipped / parsed /
    #: empty / sampled-out / triggered / judge-unavailable, and the count of
    #: distinct sessions that yielded a memory. Dry runs emit it too, flagged
    #: ``dry_run=True`` (the :attr:`CORPUS_SYNCED` convention).
    #:
    #: It exists because :attr:`CORPUS_SYNCED` cannot see the failure that
    #: matters: that event is emitted by the write seam and therefore only
    #: when the sweep wrote something, so a sweep that adjudicated forty
    #: sessions and produced nothing is indistinguishable from a sweep that
    #: never ran. That is precisely the #255 shape — capture shipped in July
    #: and did not write a memory until August while reporting success — and
    #: the denominator :mod:`trellis.ops.capture_coverage` needs lives
    #: nowhere else. Unconditional and fail-soft: a sweep that adjudicates
    #: nothing still says so.
    CAPTURE_SWEEP_COMPLETED = "capture.sweep_completed"

    #: Emitted by the session-capture sweep for each transcript it parses
    #: that holds a turn or a tool call: the context packs that session was
    #: served, read from its Trellis retrieval results. ``entity_id`` is the
    #: transcript's session id (its file stem, the ``session_id`` captured
    #: memories carry). ``pack_ids`` is empty for a session that never
    #: retrieved; no event means the sweep has not parsed that session.
    #: Nothing else joins a pack to the session that used it, because a
    #: pack's own ``session_id`` is a label the agent chooses. ``outcome``
    #: is what the session did, read from the transcript and from no pack:
    #: counts, a duration and flags
    #: (:class:`~trellis_workers.session_capture.outcome.SessionOutcome`); a
    #: join written before it existed has none. Written again only when the
    #: join changes, outcome included, so a session's latest event is its
    #: join.
    CAPTURE_SESSION_PACKS = "capture.session_packs"

    # Judged memory operation (north star — the memory system generates its
    # own training curriculum; plan-memory-lifecycle.md §0.1).
    #: Emitted once per **judged** memory-lifecycle operation — an
    #: extraction verdict, a reconciliation ADD/UPDATE/SUPERSEDE/NOOP
    #: call, a distillation summary, a curation verdict — to log the
    #: ``(input, decision)`` half of a training pair. The downstream
    #: *outcome label* that completes the pair is supplied later by the
    #: same feedback-attribution join that
    #: :mod:`trellis.learning.pack_observations` already runs for packs
    #: (join key: the payload's ``subject_ref``); this event does not
    #: invent a second join path. Payload is the typed, leak-safe
    #: :class:`~trellis.schemas.memory_op.MemoryOpJudgedPayload` — content
    #: digests, item refs, verdict labels, model identifiers only,
    #: **never** raw memory content or model prose (event logs have a
    #: different access/retention profile than the doc store). Opt-in and
    #: additive, the PACK_QUALITY_SCORED posture: nothing emits it until
    #: the judged-operation paths are wired (#263), so consumers who do
    #: not opt in see zero noise. See
    #: ``docs/design/plan-memory-lifecycle.md`` §0.1.
    MEMORY_OP_JUDGED = "memory_op.judged"

    #: Emitted when a reconciliation *fails closed* — the judge was
    #: unavailable, timed out, raised, or answered unusably — and
    #: ``save_memory`` fell back to an unconditional ADD.
    #:
    #: It is the companion of :attr:`MEMORY_OP_JUDGED`, not a variant of
    #: it, and the split is deliberate: a fallback ADD is *not* a training
    #: pair (no model judged, so there is no ``(input, decision)`` to
    #: label), and the judged stream is read as one — so folding a
    #: degradation into it would poison that stream's denominator. The
    #: suppression was already correct; what was missing is that it left
    #: **nothing** behind, so "the judge was never consulted" and "the
    #: judge failed every time" were byte-identical in the event log.
    #: That is the #514 gap: four of the five fail-closed LLM fallbacks
    #: are countable (``sessions_judge_malformed`` for distillation,
    #: :attr:`EXTRACTION_FAILED` for the miner, the enrichment service and
    #: the LLM extractor) and this one was not.
    #:
    #: Payload schema: ``{reason, judge_failure, model_id, decision,
    #: subject_ref_type, subject_ref_id}``, always present, plus an
    #: optional ``setting``, present only when a refused configuration
    #: caused the fallback (an unusable reconcile completion budget): it
    #: names the variable, never its value. ``reason`` is a
    #: :class:`~trellis.mcp.reconcile.ReconcileFallbackReason` value —
    #: a closed vocabulary, so a group-by over it is exhaustive.
    #: ``judge_failure`` is the boolean an operator actually wants:
    #: ``reason in JUDGE_FAILURE_REASONS``, i.e. false for the three
    #: reasons that are not a degraded judge: ``stale_recheck``, a *correctly
    #: handled* race, ``egress_withheld``, a pair the reconcile route may not
    #: carry so no verdict was asked for, and ``target_protected``, a
    #: SUPERSEDE verdict refused
    #: because its target is a promoted precedent's row (#994) — the
    #: same split ``sessions_skipped_empty`` / ``sessions_sampled_out``
    #: draws for capture (#332). ``decision`` is the fallback verdict
    #: (always ``"add"`` today) and is carried rather than assumed so a
    #: later fallback policy is visible in the record instead of in the
    #: reader; ``target_protected`` implies the verdict that was
    #: refused was ``supersede``.
    #: ``subject_ref_*`` point at the memory the reconciliation was
    #: about, matching :attr:`MEMORY_OP_JUDGED`'s join key.
    #:
    #: Digests and refs only — never memory content or model prose, the
    #: same rule the judged event follows, and for the same reason: the
    #: event log has a different access and retention profile than the
    #: document store. Fail-soft: a broken event log must not turn a
    #: degraded reconciliation into a failed write.
    RECONCILE_DEGRADED = "reconcile.degraded"

    #: Emitted by the MCP server when memory extraction changes state while
    #: ``TRELLIS_ENABLE_MEMORY_EXTRACTION`` is on (#987): ``unavailable`` when
    #: no extractor could be built, ``available`` on the first successful
    #: build in a process and on recovery. One row per **state change**, never
    #: per write; a persistent ``unavailable`` is refreshed once a day so it
    #: outlives the health window. A flag-off process writes nothing.
    #:
    #: It is a state event, unlike its siblings
    #: (:attr:`CLASSIFICATION_DEGRADED`, :attr:`RECONCILE_DEGRADED`, which count
    #: degraded operations), because the fault is a missing capability and not
    #: a failed call: no extraction was attempted, so :attr:`EXTRACTION_FAILED`
    #: has nothing to say, and no write was refused, so :attr:`WRITE_REJECTED`
    #: would count a rejection the save never had. The old ``info`` log line
    #: was invisible at the default ``TRELLIS_LOG_LEVEL``.
    #:
    #: Payload schema (all keys always present): ``{state, reason,
    #: error_type}``. ``state`` is ``"available"`` or ``"unavailable"``.
    #: ``reason`` is ``"no_llm_client"`` or ``"build_failed"`` for
    #: ``unavailable`` and ``None`` for ``available``. ``error_type`` is an
    #: exception class name for ``build_failed`` and ``None`` otherwise, never
    #: a message. Read by :mod:`trellis.ops.memory_extraction_health` and
    #: surfaced in ``trellis analyze health``.
    MEMORY_EXTRACTION_STATE = "memory_extraction.state"

    #: Emitted by the embed-on-write path when it withholds a stored document
    #: from the embedder because the document is labelled above ``internal``
    #: and ``embeddings.local`` is not declared true, or because the label
    #: could not be read. The document is stored as usual and gets no vector
    #: row; keyword and graph retrieval still find it. One row per withheld
    #: write, keyed by the document id (``entity_id``), so a count is a count
    #: of writes, not of distinct documents.
    #:
    #: An event rather than a log line or a new probe: a skip that reaches
    #: only the default-WARNING log is invisible, and an inline write has no
    #: report of its own to carry a count (the batch jobs count under
    #: ``egress_withheld`` in theirs). Fail-soft: a broken event log must not
    #: fail the write.
    #:
    #: Payload schema (all keys always present): ``{verdict, reason}``.
    #: ``verdict`` is ``"withheld"`` (a permanent fact about what is stored,
    #: holding on a retry) or ``"unreadable"`` (a store that could not answer,
    #: which a retry may clear); they are counted apart. ``reason`` is
    #: ``"egress_withheld"`` or ``"egress_unreadable"``. Never document
    #: content, a label value or a message. Read by
    #: :mod:`trellis.ops.embed_egress_health` and surfaced in
    #: ``trellis analyze health``.
    EMBED_WITHHELD = "embed.withheld"

    # Empirical-observation ingestion — see adr-observation-entity-type.md
    # and Item 1 Phase 1 of plan-self-improvement-program.md. Emitted by
    # the ObservationHandler / MeasurementHandler when a new Observation
    # or Measurement node lands in the graph.
    OBSERVATION_RECORDED = "observation.recorded"
    MEASUREMENT_RECORDED = "measurement.recorded"

    # Extraction (tiered extraction pipeline — raw input -> entity/edge drafts)
    EXTRACTION_DISPATCHED = "extraction.dispatched"
    #: Emitted when the :class:`~trellis.extract.dispatcher.ExtractionDispatcher`
    #: selects an extractor below the natural priority order (``prefer_tier``
    #: override) or when the chosen extractor produces an empty draft set
    #: ("silent failure"). Closes Gap 4.3 by giving graduation tracking
    #: (LLM → Hybrid → Deterministic as domains stabilize) an observable
    #: substrate — without this event, patterns like "rules always return
    #: empty for this source; LLM always runs" are invisible.
    EXTRACTOR_FALLBACK = "extractor.fallback"
    #: Emitted by :class:`~trellis.extract.dispatcher.ExtractionDispatcher`
    #: when one or more :class:`~trellis.extract.validators.ExtractionValidator`
    #: instances flag a malformed extraction result. Enforcing — when this
    #: fires the dispatcher has already quarantined the original
    #: ``entities`` / ``edges`` into
    #: ``unparsed_residue["rejected_by_validators"]`` and returned an empty
    #: result, so no Commands flow downstream. Operators consume this for
    #: trend analysis via
    #: :func:`~trellis.extract.telemetry.analyze_extraction_validation`.
    #: Payload: ``{ source_hint, extractor_used, findings: [...] }``.
    #: Closes Logic Gap 1.3. See
    #: ``docs/design/adr-extraction-validation.md``.
    EXTRACTION_REJECTED = "extraction.rejected"
    #: Emitted by :func:`~trellis.extract.telemetry.emit_extraction_failure`
    #: at any extractor site that previously swallowed a parse/validation
    #: failure silently. Replaces the silent
    #: ``except json.JSONDecodeError: return []`` defect in
    #: :class:`~trellis.extract.llm.LLMExtractor` and
    #: ``trellis_workers.learning.miner.PrecedentMiner._parse_candidates``
    #: with an emit-then-raise contract; see
    #: ``docs/design/adr-extraction-failure-telemetry.md``. Payload schema:
    #: ``{extractor_id, extractor_tier, failure_kind, source_hint,
    #: prompt_hash, source_excerpt_hash, model, error_class,
    #: error_excerpt, correlation_id, document_id}``. ``document_id`` is
    #: the stored document whose extraction failed, when the input named one
    #: (#1424); :mod:`trellis.ops.memory_extraction_health` counts the
    #: ``source_hint="save_memory"`` rows. ``error_excerpt`` is bounded at
    #: 200 chars and redacted of common PII patterns (email, UUID, SSN).
    EXTRACTION_FAILED = "extraction.failed"
    #: Emitted by
    #: :func:`~trellis.extract.memory_ingest_hook.run_memory_extraction` once
    #: per pass whose governed batch had at least one command succeed: the
    #: mirror image of the ``entities_not_written`` failure row. It is the only
    #: evidence that one document's own extraction did its job, so it is what
    #: clears that document's loss in
    #: :mod:`trellis.ops.memory_extraction_health`; an ``ENTITY_CREATED`` row
    #: linked to the document cannot, because any writer can link an entity to
    #: any document. A pass that only upserts an entity that already existed
    #: counts. A pass with no drafts, or none the draft policy kept, emits
    #: neither row.
    #:
    #: Its own type, not a ``failure_kind``, for the reason
    #: :attr:`EXTRACTION_PARSE_SALVAGED` gives: failure analyzers group
    #: :attr:`EXTRACTION_FAILED` by kind. Not :attr:`EXTRACTION_DISPATCHED`
    #: either: that is the dispatcher's row, and the fallback and validation
    #: analyzers use it as their denominator. Unsampled, and fail-soft: a broken
    #: event log must not fail the save. One row per successful memory
    #: extraction on every save path and on ``trellis admin
    #: reextract-memories``. Payload schema (all keys always present):
    #: ``{document_id, source_hint, requested_by, commands_succeeded,
    #: commands_refused}``; ``entity_id`` is the document id. Counts and labels
    #: only, never memory text or a draft name.
    EXTRACTION_SUCCEEDED = "extraction.succeeded"
    #: Emitted by :func:`~trellis.extract.telemetry.emit_parse_salvaged`
    #: when an LLM response that was *not* the requested JSON object was
    #: rescued by a salvage heuristic and parsed anyway (#514). Two sites
    #: salvage: the enrichment service's brace regex (``brace_regex``) and
    #: :class:`~trellis.extract.llm.LLMExtractor`'s first-``{``-to-last-``}``
    #: slice (``brace_span``) plus its bare-list lift (``list_lift``).
    #: Stripping one code fence is the clean path and is not counted.
    #: Without this event :attr:`EXTRACTION_FAILED` is only a floor on how
    #: often a model misses the format: a response the salvage caught
    #: recorded nothing at all.
    #:
    #: Deliberately **not** a ``failure_kind``: failure analyzers group
    #: :attr:`EXTRACTION_FAILED` by kind, and a rescued parse counted
    #: there would inflate every failure rate. Unsampled, because a
    #: sampler would turn the count back into a floor. Payload schema
    #: (all keys always present): ``{extractor_id, extractor_tier,
    #: salvage_kind, source_hint, prompt_hash, source_excerpt_hash, model,
    #: raw_length}`` — digests and a length only, never response text.
    #: Fail-soft: a broken event log must not fail a parse that succeeded.
    EXTRACTION_PARSE_SALVAGED = "extraction.parse_salvaged"

    #: Emitted by the well-known promotion loop
    #: (:mod:`trellis.learning.schema_evolution`) when an open-string
    #: ``node_type`` or ``edge_kind`` value crosses the operator-configured
    #: promotion thresholds. Surface-only — the canonical
    #: :mod:`trellis.schemas.well_known` registry is never auto-mutated;
    #: this event is the signal that a human-authored ADR amendment may
    #: be warranted. Payload includes the stable ``candidate_id`` so
    #: cooldown / recurrence tracking can deduplicate. See
    #: ``docs/design/adr-well-known-promotion-loop.md``.
    WELL_KNOWN_CANDIDATE = "well_known.candidate"
    #: Emitted by the tag-keyword promotion loop
    #: (:mod:`trellis.learning.tag_evolution`) when a keyword predicts an
    #: LLM-assigned tag across the shadow corpus strongly enough to be worth
    #: teaching the deterministic classifier. Sibling of
    #: :attr:`WELL_KNOWN_CANDIDATE` and surface-only in the same way: the
    #: analyzer proposes, a human writes ``classify.domain_keywords`` in
    #: ``config.yaml``. Never auto-applied for the ``domain`` facet — a wrong
    #: domain keyword *hides* documents from domain-scoped queries rather than
    #: merely re-ranking them (the #282 failure mode). Payload includes the
    #: stable ``candidate_id`` for cooldown / recurrence tracking, plus
    #: ``support`` / ``precision`` / ``lift`` so a reviewer can see the
    #: strength of the association rather than trusting a bare verdict.
    #: Carries ``example_count`` but **not** the example item ids: pairing a
    #: mined keyword with specific documents would turn an aggregate over
    #: ``>= min_support`` documents back into a per-document disclosure, which
    #: is the same rule :attr:`MEMORY_OP_JUDGED` follows. See ``#321`` Phase 2.
    TAG_KEYWORD_CANDIDATE = "tag_keyword.candidate"

    #: Emitted by
    #: :func:`trellis.learning.domain_normalization.analyze_domain_alias_candidates`
    #: when a low-support ``domain`` tag looks like a spelling of a
    #: high-support one and is worth merging. Advisory, human-gated, and for
    #: the same reason its sibling above is: an alias map decides which
    #: documents a domain-scoped query can *see*, so a wrong merge hides
    #: content — in bulk, which is strictly worse than one bad keyword.
    #: Payload carries the evidence a reviewer needs to judge the merge
    #: (``cooccurrence_rate``, ``neighbor_overlap``, ``shared_tokens``,
    #: ``documents_gained``) rather than a bare verdict, and omits example
    #: item ids under the same disclosure rule.
    DOMAIN_ALIAS_CANDIDATE = "domain_alias.candidate"

    # Proposal lifecycle (coding-agent self-improvement loop — Item 7).
    #: Emitted by
    #: :class:`trellis_workers.code_authoring.ProposalGenerator` when a
    #: new proposal is drafted for a signal cluster (e.g., a cluster of
    #: :attr:`EXTRACTION_FAILED` events crossing the count threshold, or
    #: a surfaced :attr:`WELL_KNOWN_CANDIDATE`). Payload schema:
    #: ``{proposal_id, cluster_signature, markdown_preview, source_event_count}``.
    #: ``proposal_id`` is the SHA-256 hash of the cluster signature so
    #: re-running the generator over the same window produces a stable
    #: ID for idempotency checks. See
    #: ``docs/design/adr-coding-agent-loop.md`` and
    #: ``docs/design/plan-coding-agent-loop.md`` Phase 0.
    PROPOSAL_DRAFTED = "proposal.drafted"
    #: Emitted by :class:`trellis_workers.code_authoring.ProposalGenerator`
    #: when a re-run of the generator surfaces the same ``proposal_id``
    #: that already has a :attr:`PROPOSAL_DRAFTED` event in the log.
    #: Currently fires whenever the same proposal would otherwise be
    #: re-drafted; Phase 2's growth-threshold logic ("cluster grew ≥
    #: 50%") will narrow this to the meaningful-change case. Payload is
    #: the same shape as :attr:`PROPOSAL_DRAFTED`.
    PROPOSAL_UPDATED = "proposal.updated"

    # System
    SYSTEM_INITIALIZED = "system.initialized"
    MUTATION_EXECUTED = "mutation.executed"
    MUTATION_REJECTED = "mutation.rejected"
    #: Emitted at an agent-facing write boundary (MCP tool, REST route)
    #: when a payload is rejected *before* a Command is constructed — the
    #: stage :attr:`MUTATION_REJECTED` cannot see because no Command ever
    #: existed. Without this event a schema-shaped rejection (an agent
    #: repeatedly putting ``artifacts`` under ``outcome``, an invalid
    #: ``source`` enum value) is visible only to the caller that made it;
    #: the 2026-08-07 recall-gap study found 13 such rejections across 12
    #: sessions, none observable from the backend. Payload schema:
    #: ``{tool, stage: "boundary", error_class, payload_chars,
    #: rejections: [{kind, loc, msg}], hints: [str]}``. ``kind`` is a
    #: closed taxonomy slug (see ``trellis.ops.write_health.RejectionKind``),
    #: ``loc`` the dotted field path, ``hints`` deterministic
    #: field-relocation guidance derived from the live schema. ``source``
    #: carries the same ``mcp:<tool>`` string the executor stores in
    #: ``requested_by``, so acceptance and rejection join per tool.
    #: Consumed by :func:`trellis.ops.write_health.summarize_write_health`.
    WRITE_REJECTED = "write.rejected"

    #: A call to a tool was accepted shortly after that tool's boundary
    #: rejections, so those rejections count as recovered by the retry that
    #: followed. Payload: ``tool``, ``rejected_attempts`` (how many tracked
    #: rejections this acceptance follows) and ``window_s``. Carries nothing
    #: about the call, the caller or the content. Paired by tool within a
    #: window, not by caller (see
    #: :class:`trellis.ops.write_health.RejectionRecoveryTracker`).
    #: Consumed by :func:`trellis.ops.write_health.summarize_write_health`.
    WRITE_RECOVERED = "write.recovered"

    #: A write tool returned success without writing, because what it was
    #: asked to store already exists (an exact or near duplicate of a stored
    #: memory). No ``MUTATION_EXECUTED`` accompanies such a reply, so without
    #: this row the call is missing from the attempts a rejection rate is
    #: divided by. Payload: ``tool`` and ``reason``, a closed slug (see
    #: ``trellis.ops.write_health.NOOP_REASONS``). Carries no content and no
    #: id. Rows from before this event existed are simply absent, so a rate
    #: read over a window that still holds them overstates.
    #: Consumed by :func:`trellis.ops.write_health.summarize_write_health`.
    WRITE_NOOP = "write.noop"

    #: A write surface accepted a trace after repairing a known shape
    #: mistake in it (a bare-string ``steps[].result``, a ``context.repo``;
    #: see :mod:`trellis.schemas.trace_repair`). The trace was stored in its
    #: canonical shape, so a ``MUTATION_EXECUTED`` accompanies this row and the
    #: call is an accepted one, never a rejection. Payload: ``tool`` (the
    #: surface label the executor stores in ``requested_by``), ``repairs``
    #: (``[{path, rule}]``, ``rule`` from ``trace_repair.REPAIR_RULES``) and
    #: ``trace_id``. Carries no content: paths are schema locations, never
    #: values. One event per accepted call, however many repairs it needed.
    #: Consumed by :func:`trellis.ops.write_health.summarize_write_health`.
    WRITE_COERCED = "write.coerced"

    #: Emitted by the API Review-queue endpoints (WP10) whenever a human
    #: operator acts on a governance surface from the UI inbox — approving
    #: or rejecting a tuner proposal, promoting learning candidates, or
    #: drafting a schema-evolution ADR. This is an *audit-of-the-reviewer*
    #: record that complements (never replaces) the surface-specific event
    #: the underlying pipeline already emits (e.g. ``PARAMS_UPDATED``). The
    #: payload always carries the authenticated key identity so the audit
    #: trail attributes the decision to a credential. Payload schema:
    #: ``{surface: str, action: str, key_id: str | None, key_name: str |
    #: None, ...surface-specific detail}``. See
    #: ``docs/design/adr-autonomy-ladder.md`` for which surfaces are
    #: human-gated.
    REVIEW_DECISION_RECORDED = "review.decision_recorded"

    # Token tracking
    TOKEN_TRACKED = "token.tracked"
    #: Emitted by a real-LLM-bearing context (today: the
    #: ``program_convergence_real_llm`` eval scenario — Unit E3) to record
    #: the total token + dollar cost of a single bounded run against a
    #: real provider. Payload schema (all keys required):
    #: ``{tokens_consumed: int, dollars_estimated: float, provider: str,
    #: model: str}``. ``provider`` is a short slug (``"openai"``,
    #: ``"anthropic"``) identifying which vendor the cost is billed
    #: against; ``model`` is the specific model identifier (e.g.,
    #: ``"text-embedding-3-small"``). One event per ``run()`` invocation,
    #: emitted unconditionally — including when the run aborts mid-loop on
    #: a hard cost cap — so operators always see the bill.
    #:
    #: Cohort 2's coding-agent loop (see
    #: ``docs/design/plan-coding-agent-loop-cohort2.md`` §5) reserves a
    #: richer payload variant carrying ``run_id`` / ``proposal_id`` /
    #: ``loc_delta`` etc. When that path lands it joins this same enum
    #: value; the payload union is documented in that plan's §5 schema.
    #: Consumers MUST tolerate both shapes (key on ``source``: the eval
    #: scenario emits with ``source="eval.program_convergence_real_llm"``,
    #: the coding-agent loop emits with
    #: ``source="trellis_workers.code_authoring.budget"``).
    BUDGET_CONSUMED = "budget.consumed"

    # Feedback-driven parameter tuning — audit trail of governance
    # decisions on ParameterStore snapshots (not raw OutcomeEvents;
    # those live in the Operational-Plane OutcomeStore).
    PARAMS_UPDATED = "parameters.updated"
    TUNER_PROPOSAL_CREATED = "tuner.proposal_created"
    TUNER_PROPOSAL_REJECTED = "tuner.proposal_rejected"
    #: Emitted when post-promotion monitoring detects a significant drop in
    #: success rate for a recently-promoted ``params_version`` vs. the
    #: baseline it replaced. Signal-only by default — auto-demotion is a
    #: separate opt-in (see :class:`PostPromotionPolicy.auto_demote`) so
    #: noisy outcomes can't silently unwind deliberate promotions.
    #: Closes Gap 2.2.
    PARAMETERS_DEGRADED = "parameters.degraded"
    #: Tier-1 autonomy events (see
    #: ``docs/design/adr-autonomy-ladder.md``). Distinct from the
    #: ``PARAMS_UPDATED`` emitted by a *manual* ``metrics promote --commit``
    #: so the audit trail makes the autonomous path self-identifying. A
    #: ``trellis worker tune`` run that auto-applies a qualifying proposal
    #: emits ``PARAMS_AUTO_PROMOTED`` *in addition to* the underlying
    #: ``PARAMS_UPDATED`` (same governance path, no new mutation route);
    #: when post-promotion monitoring later rolls that snapshot back, it
    #: emits ``PARAMS_AUTO_ROLLED_BACK`` alongside the rollback's own
    #: ``PARAMS_UPDATED``. The dedicated events are tier-1 invariant (c) —
    #: every autonomous action leaves a self-identifying audit record.
    PARAMS_AUTO_PROMOTED = "parameters.auto_promoted"
    PARAMS_AUTO_ROLLED_BACK = "parameters.auto_rolled_back"

    #: Emitted once per ``trellis curate auto-promote-candidates`` run (see
    #: ``trellis.learning.candidate_auto_promote``). Tier-1 autonomy event
    #: (c) for the learning-candidate promotion policy, mirroring
    #: :attr:`PARAMS_AUTO_PROMOTED`. Today every run is report-only — a
    #: commit mode exists in the schema but is refused at policy
    #: construction (see the module's "Scope: evaluation only") — so every
    #: candidate's disposition is one of ``would_promote``,
    #: ``already_promoted`` (a precedent already exists for it, human or
    #: automatic) or ``ineligible:<reason>``, and the run writes nothing
    #: besides this event. Payload carries ``mode``, ``configured_mode``,
    #: ``dispositions`` (per-candidate), ``counts``, and a
    #: ``policy_snapshot`` of the knobs that produced this run, so a later
    #: audit does not have to reconstruct settings state from elsewhere.
    LEARNING_AUTO_PROMOTE_EVALUATED = "learning.auto_promote_evaluated"

    #: Emitted once per ``trellis curate evaluate-precedent-demotion`` run
    #: (see ``trellis.learning.precedent_evidence_gate``). Report-only,
    #: like :attr:`LEARNING_AUTO_PROMOTE_EVALUATED`: this module never
    #: demotes anything, so every precedent's disposition is one of
    #: ``would_demote``, ``refused`` (see its own ``reason`` field for the
    #: slug) or ``skipped`` (already demoted, archived, or otherwise not
    #: the current lifecycle state), and the run writes nothing besides
    #: this event. Payload carries ``mode`` (always ``"report_only"``
    #: today), ``min_unhelpful_citations``, ``attribution_caveat`` (only a
    #: flat ``get_context`` pack can supply evidence; ``get_lessons`` and
    #: sectioned packs cannot), ``dispositions`` (per-precedent) and
    #: ``counts``.
    LEARNING_AUTO_DEMOTE_EVALUATED = "learning.auto_demote_evaluated"

    #: Emitted by the governed settings write path
    #: (``SettingsUpdateHandler`` / ``Operation.SETTINGS_UPDATE``) on every
    #: successful set or reset of one ``settings.json`` override. Payload:
    #: ``{name, old_value, new_value, overridden_by_at_write, changed_by}``.
    #: ``new_value`` is ``None`` for a reset — ``args["value"] is None``
    #: means "remove the override", not a separate ``SETTINGS_RESET``
    #: operation (see the handler's own docstring for why).
    SETTINGS_UPDATED = "settings.updated"

    #: Emitted by the governed API-key write path (``ApiKeyMintHandler`` /
    #: ``Operation.API_KEY_MINT``) on every key minted, from the CLI, REST and
    #: any other surface alike. Payload: ``{key_id, name, scopes, minted_by,
    #: actor_key_id, actor_key_name}``. It never carries the token, the
    #: secret half or its hash. ``actor_key_id`` / ``actor_key_name`` are
    #: ``None`` where no authenticated key made the call (the CLI, auth mode
    #: ``off``). ``entity_id`` is the new key id.
    API_KEY_MINTED = "api_key.minted"
    #: Emitted by the same path's revoke handler
    #: (``ApiKeyRevokeHandler`` / ``Operation.API_KEY_REVOKE``) on every key
    #: revoked. Payload: ``{key_id, name, scopes, revoked_by, actor_key_id,
    #: actor_key_name}``. ``entity_id`` is the revoked key id.
    API_KEY_REVOKED = "api_key.revoked"
    #: Emitted by the update handler (``Operation.API_KEY_UPDATE``) when a key's
    #: defaults block is set or cleared. Payload: ``{key_id, name, scopes,
    #: changed, defaults, updated_by, actor_key_id, actor_key_name}``
    #: (``changed`` lists the columns written; ``defaults`` is ``None`` once
    #: cleared). ``entity_id`` is the key id.
    API_KEY_UPDATED = "api_key.updated"

    #: Emitted by ``trellis admin record-job-run`` at the start and end of
    #: one dispatcher-driven job execution (see
    #: ``trellis.stores.schedule_store.ScheduleStore`` and the schedule
    #: registry documented in ``docs/agent-guide/operations.md``). Modeled on
    #: :attr:`CAPTURE_SWEEP_COMPLETED`: unconditional and fail-soft — a
    #: job that fails still gets its ``JOB_RUN_COMPLETED`` with a nonzero
    #: ``exit_code``, because "the dispatcher ran this job and it failed"
    #: is exactly the fact ``trellis admin due-jobs`` and an operator need,
    #: and a sweep that adjudicates nothing (crashes before reporting)
    #: still has to say so via ``JOB_RUN_STARTED`` alone. ``entity_id`` is
    #: the job name
    #: (:attr:`ScheduledJob.name <trellis.schemas.schedule.ScheduledJob.name>`).
    #: These are plain audit telemetry, not a governed mutation — there is
    #: no state these events gate, only a record of what ran.
    JOB_RUN_STARTED = "job.run_started"
    #: Paired with :attr:`JOB_RUN_STARTED`. Carries ``started_at``,
    #: ``finished_at``, ``duration_ms``, ``exit_code`` and
    #: ``run_id`` (ties the pair together when a job is dispatched more
    #: than once in the same second). ``due-jobs`` reads the latest
    #: completed run per job name as its due-ness anchor.
    JOB_RUN_COMPLETED = "job.run_completed"

    #: Emitted by the admin REST/CLI schedule-editing surface
    #: (``PATCH /admin/jobs/{name}``, ``trellis admin schedule set``)
    #: whenever a write to
    #: :class:`~trellis.stores.schedule_store.ScheduleStore`
    #: succeeds. ``entity_id`` is ``f"job:{name}"``, matching
    #: :attr:`JOB_RUN_STARTED`/:attr:`JOB_RUN_COMPLETED`. Payload carries
    #: ``old`` and ``new`` dicts (only the fields that changed:
    #: ``enabled``, ``cadence``, ``timeout_seconds``) plus the actor
    #: identity (``key_id``, ``key_name``) — never a command, argv, path
    #: or environment variable, which this surface cannot change.
    SCHEDULE_UPDATED = "schedule.updated"
    #: Emitted by ``POST /admin/jobs/{name}/run`` / ``trellis admin
    #: schedule run`` when a "Run now" request is accepted — i.e. the
    #: store write that sets ``run_requested_at`` succeeded. This is a
    #: *request*, not an execution: the actual run is still picked up by
    #: a dispatcher polling ``due-jobs`` on its own cadence (typically
    #: within ~5 minutes), which then emits :attr:`JOB_RUN_STARTED` /
    #: :attr:`JOB_RUN_COMPLETED` as usual. ``entity_id`` is
    #: ``f"job:{name}"``; payload carries ``run_requested_at`` and the
    #: actor identity.
    JOB_RUN_REQUESTED = "job.run_requested"
    #: Emitted by the governed classify-overlay write path
    #: (``ClassifyRuleApplyHandler`` / ``Operation.CLASSIFY_RULE_APPLY``) on
    #: every successful apply of a mined ``tag_keyword`` or ``domain_alias``
    #: candidate into ``classify_overrides.json``
    #: (:mod:`trellis.stores.classify_overrides_store`). Payload:
    #: ``{kind, key, target, support, precision, lift, applied_by, key_id,
    #: key_name, source_event_id, prior_target, prior_applied_by,
    #: prior_applied_at, prior_source_event_id, config_target}``, plus
    #: ``requested_by_claim`` when the caller supplied one — the candidate's
    #: own metrics are copied onto this event (not just referenced by
    #: ``source_event_id``) so an audit trail reader never has to join back
    #: to the original :attr:`TAG_KEYWORD_CANDIDATE` /
    #: :attr:`DOMAIN_ALIAS_CANDIDATE` event to see what was approved.
    #: ``entity_id`` is the overlay row's own id (``f"{kind}:{key}"``).
    CLASSIFY_RULE_APPLIED = "classify_rule.applied"
    #: Emitted by the same write path's revoke handler
    #: (``ClassifyRuleRevokeHandler`` / ``Operation.CLASSIFY_RULE_REVOKE``) on
    #: every successful removal of an overlay row. Payload: ``{kind, key,
    #: target, revoked_by, key_id, key_name, removed_applied_by,
    #: removed_applied_at, removed_source_event_id, config_target}``, plus
    #: ``requested_by_claim`` when the caller supplied one. Revoking a rule
    #: that came from ``config.yaml`` rather than the overlay is refused
    #: before this event would ever be emitted — see the handler's own
    #: docstring.
    CLASSIFY_RULE_REVOKED = "classify_rule.revoked"
    #: Emitted by ``POST /api/v1/classify/candidates/{id}/dismiss`` (no
    #: dedicated ``Operation`` — a dismiss changes no store state, only this
    #: audit trail, so it is plain telemetry like :attr:`JOB_RUN_STARTED`
    #: rather than a governed mutation). Payload: ``{candidate_id, kind,
    #: dismissed_by, key_id, key_name}``. ``GET /api/v1/classify/candidates``
    #: excludes a candidate with a ``CLASSIFY_CANDIDATE_DISMISSED`` event
    #: more recent than its latest ``TAG_KEYWORD_CANDIDATE`` /
    #: ``DOMAIN_ALIAS_CANDIDATE`` emission from its "open" listing, the same
    #: latest-event-wins resolution :mod:`trellis.learning.cooldown` already
    #: uses for recurrence.
    CLASSIFY_CANDIDATE_DISMISSED = "classify_candidate.dismissed"


class Event(VersionedModel):
    """An immutable event record."""

    event_id: str = Field(default_factory=generate_ulid)
    event_type: EventType
    source: str  # component that emitted the event
    entity_id: str | None = None
    entity_type: str | None = None
    occurred_at: datetime = Field(default_factory=utc_now)
    recorded_at: datetime = Field(default_factory=utc_now)
    payload: dict[str, Any] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)


class EventLog(ABC):
    """Abstract interface for an append-only event log."""

    def __init_subclass__(cls, **kwargs: Any) -> None:
        """Refuse any subclass that redefines the scrub-then-delegate ``append``.

        ``tests/unit/stores/test_event_log_append_seam_rule.py`` hand-reads
        the backends registered in ``_BUILTIN_BACKENDS``, but that AST rule
        is blind to two shapes: a subclass of an already-concrete backend
        (``class X(SQLiteEventLog)``) and an out-of-tree entry-point
        plugin, neither of which is in that hand-read set. This closes
        both at class-creation time instead of at the AST-scanned set:
        any class in the ``EventLog`` hierarchy that defines ``append`` in
        its own body fails to import, full stop.
        """
        super().__init_subclass__(**kwargs)
        if "append" in cls.__dict__:
            message = (
                f"{cls.__name__} defines `append`, which bypasses "
                f"EventLog.append's scrub-then-delegate template and would "
                f"silently store a raw NUL byte or lone surrogate. "
                f"Implement `_append` instead -- `EventLog.append` scrubs "
                f"the event, then calls `_append`."
            )
            raise TypeError(message)

    def append(self, event: Event) -> None:
        """Scrub, then append (immutable, no updates).

        The one seam every write path -- a direct ``append(Event(...))``
        and the ``emit()`` convenience helper alike -- runs through before
        a byte reaches a backend. Postgres ``text``/``jsonb`` columns
        reject a NUL byte or a lone UTF-16 surrogate outright; SQLite
        accepts both silently, which is exactly why a per-backend fix
        would stay invisible in the SQLite-only local suite. Replacing
        the hazard here, once, closes it for every backend without
        touching a single one of the ~75 ``event_log.emit(...)`` call
        sites, and a new backend gets it for free because this method is
        no longer abstract -- only :meth:`_append` is.

        Scrubs ``payload``, ``metadata``, ``entity_id``, ``entity_type``
        and ``source``: the fields a caller's free text can reach.
        ``event_id`` (a ULID), ``occurred_at``/``recorded_at``
        (datetimes) and ``event_type`` (a closed ``StrEnum``) carry no
        caller-supplied text, so they are left alone. Mutates ``event``
        in place -- ``Event`` is not a frozen model -- so ``emit()``'s
        return value reflects exactly what got persisted, and never runs
        on a read path: ``get_event``/``get_events`` reconstruct ``Event``
        straight from stored rows and must hand back a legacy hazardous
        row byte-for-byte, not a newly-scrubbed copy of it.

        For ``entity_id``/``entity_type``/``source`` (plain ``str`` fields)
        a lone surrogate never reaches this point at all: pydantic-core's
        own string validator refuses to construct a ``str`` field from one,
        raising before ``append`` runs. A NUL byte passes that validator
        fine, so it is the hazard this scrub actually removes for those
        three fields; both hazards still reach ``payload``/``metadata``
        (``dict[str, Any]`` -- pydantic does not deep-validate ``Any``
        values), which is where the scrub does its full job.
        """
        event.payload = scrub_jsonb_unsafe(event.payload)
        event.metadata = scrub_jsonb_unsafe(event.metadata)
        if event.entity_id is not None:
            event.entity_id = scrub_jsonb_unsafe(event.entity_id)
        if event.entity_type is not None:
            event.entity_type = scrub_jsonb_unsafe(event.entity_type)
        event.source = scrub_jsonb_unsafe(event.source)
        self._append(event)

    @abstractmethod
    def _append(self, event: Event) -> None:
        """Backend-specific persistence. Called only by :meth:`append`,
        which has already scrubbed ``event`` -- never call this directly
        with an unscrubbed ``Event``."""

    @abstractmethod
    def get_events(
        self,
        *,
        event_type: EventType | None = None,
        entity_id: str | None = None,
        source: str | None = None,
        since: datetime | None = None,
        until: datetime | None = None,
        limit: int = 100,
        order: EventOrder = "asc",
        payload_filters: dict[str, str] | None = None,
    ) -> list[Event]:
        """Query events with filters.

        ``since`` and ``until`` are inclusive and compare by instant: an event
        stored with a ``-11:00`` or ``+14:00`` offset is found by the moment it
        happened, not by the wall-clock digits it was written with, and results
        are ordered by instant, events at one instant in insertion order (SQLite).
        A naive bound or a naive ``occurred_at`` is read as UTC on both
        backends, whatever the server session's time zone; an aware datetime
        names its own instant. SQLite hands back the ``occurred_at`` it was
        appended with, naive or offset, and Postgres an aware one, so a caller
        that compares or sorts them across events must normalise (see
        ``_as_utc`` below) first. ``count(since=...)`` reads its bound the
        same way.

        ``order`` controls truncation semantics when ``limit`` is hit:
        ``"asc"`` (default) preserves chronological consumption for
        analytics aggregators; ``"desc"`` returns the most recent events
        first so duplicate-check / latest-N lookups can short-circuit
        without missing recent rows.

        ``payload_filters`` maps payload-key to expected string value;
        predicates are AND-ed and pushed into the backend SQL so the
        ``limit`` cap applies *after* the filter. This is the SQL-side
        equivalent of post-fetch ``e.payload.get(K) == V`` and matters
        when the unfiltered window would pull megabytes of JSON only to
        keep a few rows. Backends compare against the textual JSON value
        (``payload->>K`` on Postgres, ``json_extract(payload, '$.K')`` on
        SQLite), so callers comparing against ints / bools must coerce
        to ``str`` at the call site.

        **A row whose type this build does not know is skipped, never fatal.**
        A newer build can write an ``event_type`` an older one lacks. Rows of
        such a type are left out of the result and the read logs
        ``event_log.unknown_event_type_skipped`` (the type strings and how many
        rows, never a payload). They are neither deleted nor rewritten. A read
        that names an ``event_type`` is unaffected, and ``limit`` still returns
        up to ``limit`` readable rows: skipped rows do not use up the page.
        A field of a *readable* row that fails to parse still raises.
        """

    @abstractmethod
    def count(
        self,
        *,
        event_type: EventType | None = None,
        since: datetime | None = None,
    ) -> int:
        """Count events with optional filters.

        Counts every stored row, including rows of a type this build cannot
        read, so an unfiltered ``count()`` can exceed the number of events
        :meth:`get_events` returns (see its note on unknown types).
        """

    @abstractmethod
    def close(self) -> None:
        """Cleanup."""

    def has_idempotency_key(self, key: str) -> bool:
        """Check if an idempotency key exists in the event log.

        Default implementation queries events. Backends should override
        with a targeted index query for performance.

        ``key`` is scrubbed before comparison, matching what ``append``
        already did to any ``idempotency_key`` that reached storage via
        ``payload``. In practice a hazardous key never gets this far --
        ``CommandValidator.validate`` refuses one at Stage 1, by design:
        a key replaced with U+FFFD would no longer match the *raw* retry
        key a later caller sends, so it is rejected rather than stored.
        The scrub here is defense in depth for a caller outside that
        governed path, not a case the shipped system exercises.
        """
        scrubbed_key = scrub_jsonb_unsafe(key)
        events = self.get_events(
            event_type=EventType.MUTATION_EXECUTED,
            source="mutation_executor",
            limit=100,
        )
        return any(e.payload.get("idempotency_key") == scrubbed_key for e in events)

    def get_event(self, event_id: str) -> Event | None:
        """Fetch one event by id, independent of any caller's list window.

        ``get_events`` has no ``event_id`` filter and no offset, so a
        caller that only holds a recent page (a list view's ``until``
        cursor, say) cannot reach an older row by id through it. Default
        implementation scans the most recent ``DEFAULT_SCAN_LIMIT`` events
        and matches client-side; ``event_id`` is the primary key in the
        SQLite and Postgres backends, which override this with a direct,
        unbounded indexed lookup instead.
        """
        for event in self.get_events(limit=DEFAULT_SCAN_LIMIT, order="desc"):
            if event.event_id == event_id:
                return event
        return None

    def emit(
        self,
        event_type: EventType,
        source: str,
        *,
        entity_id: str | None = None,
        entity_type: str | None = None,
        payload: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> Event:
        """Convenience: create and append an event. Returns the event.

        Stamps ``metadata["write_provenance"]`` with the emitting build
        and the write-behaviour flags in effect (see
        :mod:`trellis.core.write_provenance`) so a stored row can be
        attributed to the code that produced it. Additive: the stamp
        lives in the free-form ``metadata`` dict, rows written before it
        existed simply lack the key, and a caller that supplies its own
        stamp (replay / backfill on behalf of another build) keeps it.
        """
        from trellis.core.write_provenance import stamp_metadata  # noqa: PLC0415

        event = Event(
            event_type=event_type,
            source=source,
            entity_id=entity_id,
            entity_type=entity_type,
            payload=payload or {},
            metadata=stamp_metadata(metadata),
        )
        self.append(event)
        return event


# ---------------------------------------------------------------------------
# Capped reads — scan_events (#374)
# ---------------------------------------------------------------------------

#: Cap every analyzer applies to a single ``get_events`` read. Kept here
#: rather than re-declared per module so the three analyzers that share
#: it cannot drift, and so a reader of a truncated report can look up one
#: number.
DEFAULT_SCAN_LIMIT = 5000


class ScanCoverage(TrellisModel):
    """What a capped :func:`scan_events` read did — and did not — cover.

    A report that hit its cap has to say so. Before #374 the three health
    and value analyzers each passed ``limit=5000`` and took the default
    ``order="asc"``, so a window with more matches than the cap silently
    returned **the oldest** rows: the newest events — a write outage that
    started this morning — fell outside the answer, and nothing in the
    output distinguished that from a healthy window. Both failure modes
    point at "looks healthy", which is the expensive direction.

    Two things fix it, and both live in :func:`scan_events`: the read is
    issued newest-first so truncation drops the *oldest* rows, and the
    fact that it truncated travels with the numbers in this model.

    ``matched`` and ``dropped`` are ``None`` when the true total could not
    be established (the backend's ``count`` raised, or the scan carried an
    ``until`` bound ``count`` cannot express). ``None`` there means
    *unknown*, never zero — the same distinction ``useful_token_fraction``
    makes between a refused ratio and a measured one.
    """

    #: The cap that was applied to each underlying read.
    limit: int = 0
    #: Events actually returned and aggregated.
    scanned: int = 0
    #: Events matching the filters in the window, when knowable.
    matched: int | None = None
    #: ``matched - scanned``: events the cap excluded. ``None`` when
    #: ``matched`` is unknown.
    dropped: int | None = None
    #: True when at least one read came back full, i.e. the window holds
    #: at least ``limit`` matching events and the cap may have bitten.
    truncated: bool = False
    #: Which event types were capped, sorted. Empty when nothing was.
    truncated_event_types: list[str] = Field(default_factory=list)
    #: ISO-8601 UTC timestamp of the oldest event this scan could see, set
    #: only when truncated. **This, not the requested window, is where the
    #: report's evidence actually begins.** A string rather than a
    #: ``datetime`` so ``model_dump()`` stays JSON-encodable for every
    #: report that embeds it.
    covered_since: str = ""
    #: Human-readable rendering of the above, empty when not truncated.
    note: str = ""


@dataclass(frozen=True, slots=True)
class EventScan:
    """One capped read: the events, in chronological order, plus coverage.

    ``events`` is ascending by ``occurred_at`` — the order aggregators
    already consume — even though the underlying read is issued
    descending. The reversal is what lets the cap drop the oldest rows
    without asking any caller to revisit whether its aggregation assumes
    chronological arrival.
    """

    events: list[Event]
    coverage: ScanCoverage


def _as_utc(moment: datetime) -> datetime:
    """Normalise a stored timestamp to aware UTC.

    Backends differ: SQLite round-trips the UTC ISO string it was given
    (naive), Postgres hands back a ``timestamptz``. Comparing the two
    without normalising raises on the naive/aware mix.
    """
    if moment.tzinfo is None:
        return moment.replace(tzinfo=UTC)
    return moment.astimezone(UTC)


def resolve_scan_window(
    days: int,
    *,
    since: datetime | None = None,
    until: datetime | None = None,
    now: datetime | None = None,
) -> tuple[datetime, datetime | None]:
    """The ``(since, until)`` a windowed reader hands to :func:`scan_events`.

    With neither bound this is the trailing-``days`` window every reader has
    always used: ``since = now - days``, no upper bound. A caller that needs a
    window which is not trailing (a calendar week, say) names ``since`` and/or
    ``until``; ``until`` alone opens the window ``days`` before it. An explicit
    ``since`` wins over ``days``, which is then only echoed by the reader.
    ``until`` is inclusive, as it is in :meth:`EventLog.get_events`, so a
    caller tiling adjacent windows must stop each one short of the next.
    """
    if since is not None:
        return since, until
    end = until if until is not None else (now or datetime.now(tz=UTC))
    return end - timedelta(days=days), until


def scan_events(
    event_log: EventLog,
    *,
    event_type: EventType | None = None,
    since: datetime | None = None,
    until: datetime | None = None,
    limit: int = DEFAULT_SCAN_LIMIT,
) -> EventScan:
    """Read a capped window newest-first, and report whether the cap bit.

    Use this instead of ``event_log.get_events(..., limit=N)`` anywhere the
    result is aggregated into a reported number.

    Two guarantees, in the order they matter:

    1. **The newest events survive the cap.** The read is issued
       ``order="desc"`` and the result reversed, so a window holding more
       than ``limit`` matches yields the most recent ``limit`` of them, in
       ascending order. Reversing rather than propagating descending order
       is deliberate: it keeps the *arrival* order every existing
       aggregation was written against, so the change is confined to
       *which* events are dropped.
    2. **Truncation is stated, never silent.** ``coverage.truncated`` is
       set when the read came back full, and ``coverage.covered_since``
       names the oldest event the caller could see — the real start of its
       evidence, as opposed to the window it asked for.

    ``matched`` is resolved with :meth:`EventLog.count`, which accepts only
    ``event_type`` and ``since``; a scan bounded by ``until`` therefore
    reports ``matched=None`` rather than a count over a wider window. A
    ``count`` that raises degrades the same way — telemetry about a read
    must never turn that read into a failure.

    A non-positive ``limit`` is passed through untouched and never
    reported as truncated; backends treat it as their own no-op.

    With no ``event_type``, ``matched`` comes from :meth:`EventLog.count`, which
    also counts rows of a type this build cannot read, while ``scanned`` does
    not; ``dropped`` is then too large by the number of such rows in the window.
    Every shipped caller names an ``event_type``, which no such row can match.
    """
    events = event_log.get_events(
        event_type=event_type,
        since=since,
        until=until,
        limit=limit,
        order="desc",
    )
    truncated = limit > 0 and len(events) >= limit
    scanned = len(events)
    matched: int | None = scanned
    covered_since = ""

    if truncated:
        matched = None
        if until is None:
            try:
                matched = event_log.count(event_type=event_type, since=since)
            except Exception:
                # GRACEFUL-DEGRADATION: an unknown total is reported as
                # unknown. Guessing one would be the silent-truncation
                # failure wearing a number.
                logger.warning(
                    "scan_events.count_failed",
                    event_type=str(event_type) if event_type else None,
                    exc_info=True,
                )
        oldest = min((_as_utc(event.occurred_at) for event in events), default=None)
        if oldest is not None:
            covered_since = oldest.isoformat()

    # Restore chronological consumption order (see guarantee 1).
    events.reverse()

    type_label = event_type.value if event_type is not None else "(any)"
    coverage = ScanCoverage(
        limit=limit,
        scanned=scanned,
        matched=matched,
        dropped=None if matched is None else max(matched - scanned, 0),
        truncated=truncated,
        truncated_event_types=[type_label] if truncated else [],
        covered_since=covered_since,
        note=_scan_note(type_label, limit, scanned, matched, covered_since)
        if truncated
        else "",
    )
    return EventScan(events=events, coverage=coverage)


def _scan_note(
    type_label: str,
    limit: int,
    scanned: int,
    matched: int | None,
    covered_since: str,
) -> str:
    total = f"{matched:,}" if matched is not None else "an unknown number of"
    tail = (
        f" This report's evidence begins at {covered_since}, not at the "
        "start of the requested window."
        if covered_since
        else ""
    )
    return (
        f"TRUNCATED: the {limit:,}-event cap was reached scanning "
        f"{type_label} ({scanned:,} of {total} matching events read). "
        f"The newest events were kept and the oldest dropped.{tail}"
    )


def merge_coverage(*coverages: ScanCoverage) -> ScanCoverage:
    """Combine the per-read coverages of one report into a single verdict.

    A report is truncated if any of its reads was. ``covered_since`` takes
    the **latest** of the truncated reads' starts, because the narrowest
    slice bounds what the whole report can claim — reporting the earliest
    would overstate coverage, which is the failure this model exists to
    prevent. ``matched`` is ``None`` as soon as any contributing read
    could not establish its own total.
    """
    present = [c for c in coverages if c is not None]
    if not present:
        return ScanCoverage()

    truncated = [c for c in present if c.truncated]
    scanned = sum(c.scanned for c in present)
    matched: int | None = None
    if all(c.matched is not None for c in present):
        matched = sum(c.matched or 0 for c in present)

    types = sorted({t for c in truncated for t in c.truncated_event_types})
    starts = sorted(c.covered_since for c in truncated if c.covered_since)
    covered_since = starts[-1] if starts else ""
    limit = max((c.limit for c in present), default=0)

    note = ""
    if truncated:
        note = " ".join(c.note for c in truncated if c.note)

    return ScanCoverage(
        limit=limit,
        scanned=scanned,
        matched=matched,
        dropped=None if matched is None else max(matched - scanned, 0),
        truncated=bool(truncated),
        truncated_event_types=types,
        covered_since=covered_since,
        note=note,
    )


# ---------------------------------------------------------------------------
# Rows of a type this build does not know
# ---------------------------------------------------------------------------

_Row = TypeVar("_Row")

#: Every ``event_type`` string this build can read, sorted. A backend binds
#: these to re-read a full page of readable rows after a page that held some
#: it cannot.
KNOWN_EVENT_TYPE_VALUES: tuple[str, ...] = tuple(sorted(e.value for e in EventType))

_KNOWN_EVENT_TYPE_SET = frozenset(KNOWN_EVENT_TYPE_VALUES)

#: A warning names at most this many distinct unknown types, each cut to
#: ``_MAX_TYPE_CHARS`` characters: the string came from a stored row, not from
#: this build, so it is bounded before it reaches a log line.
_MAX_NAMED_TYPES = 10
_MAX_TYPE_CHARS = 64


def partition_known_event_rows(
    rows: Iterable[_Row], type_of: Callable[[_Row], object]
) -> tuple[list[_Row], Counter[str]]:
    """Split stored rows into those whose type this build knows and a tally
    of the stored type strings of the rest.

    Only the type is judged; no other field of a skipped row is parsed, and
    a malformed field of a known row is left for ``_row_to_event`` to raise.
    """
    known: list[_Row] = []
    skipped: Counter[str] = Counter()
    for row in rows:
        raw = type_of(row)
        if raw in _KNOWN_EVENT_TYPE_SET:
            known.append(row)
        else:
            skipped[str(raw)] += 1
    return known, skipped


def warn_skipped_event_types(skipped: Mapping[str, int], *, operation: str) -> None:
    """Say that a read left rows out because their type is unknown here.

    Names the stored type strings and how many rows of each, never a payload
    or any other field. The count is of the rows this read met: a read that
    refilled its page past them does not count the ones beyond it.
    """
    named: Counter[str] = Counter()
    for event_type, rows in sorted(skipped.items(), key=lambda kv: (-kv[1], kv[0])):
        if len(named) < _MAX_NAMED_TYPES or event_type[:_MAX_TYPE_CHARS] in named:
            named[event_type[:_MAX_TYPE_CHARS]] += rows
    logger.warning(
        "event_log.unknown_event_type_skipped",
        operation=operation,
        rows_skipped=sum(skipped.values()),
        distinct_types=len(skipped),
        event_types=dict(named),
    )
