"""Domain usage report — read-only join of observed ``domain`` values.

``domain`` is the primary retrieval slice, yet a deployment has no built-in
visibility into which domains actually exist in its data. This module joins the
three places a domain value surfaces:

* :attr:`trellis.schemas.trace.TraceContext.domain` (TraceStore),
* ``ContentTags.domain`` / flat ``domain`` in document metadata (DocumentStore),
* pack + feedback events (EventLog), grouped by the pack payload's ``domain``.

The output is the empirical substrate a human needs to decide domain slices.

Two recording-only tallies ride beside the per-domain rows. Session captures
are counted by their ``metadata["domain_resolution"]`` record (the project the
session ran in, by ``how`` and by ``resolved``), and packs by the
``domain_resolution`` on ``PACK_ASSEMBLED`` (by ``how``). Captures are also
counted by the record's rule version ``v``, since the first record wins on a
re-put and a later rule may place a session an older one could not. A capture written
before the record existed counts as ``unrecorded``, as does a pack that named
a domain and carries no record; a pack that named none counts as
``no_domain``. Nothing reads either record to serve; these counts are what a
later decision on stamping ``domain`` onto captures would be priced from.

A third block, ``domain_resolution_audit`` (#1448), is the check to run before
``TRELLIS_DEMOTION_CITATION_SCOPE=own_project`` is switched on, since demotion
reads the record: ``non_capture_rows_with_record`` counts parent rows outside
``capture:`` carrying a top-level ``domain_resolution`` (only the sweep and the
backfill write one, on captures, so any such row was written by a caller before
the key was refused, or by a corpus sync of a note whose frontmatter named it),
and ``captures_not_sweep_shaped`` counts ``capture:`` parent rows without the
marks every sweep write leaves
(:func:`~trellis.core.reserved_doc_ids.is_sweep_shaped_capture`), of which
``with_record`` carry a record. Redaction tombstones are not counted. Both
should read zero; a row either counts was not left that way by a sanctioned
writer, and its record (if any) is not evidence of a project.

**Out of scope (deliberately not built here):** automatic domain
discovery / clustering and a domain *promotion* analyzer. Those follow the
column-leaf pattern — contract first, implementation gated on production
telemetry (see ``docs/design/adr-column-leaf-modeling-guardrails.md`` and
``docs/design/adr-autonomy-ladder.md`` tier 2). If this report proves
valuable, a future ADR amendment defines the analyzer.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.document_write import is_redaction_tombstone
from trellis.core.reserved_doc_ids import is_sweep_shaped_capture
from trellis.ingest_corpus.models import is_chunk_doc_id
from trellis.learning.pack_observations import join_pack_feedback
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY

if TYPE_CHECKING:
    from trellis.stores.base.document import DocumentStore
    from trellis.stores.base.event_log import EventLog
    from trellis.stores.base.trace import TraceStore

logger = structlog.get_logger(__name__)

#: Sentinel key for items / traces / packs that carry no domain. Surfaced as a
#: row so coverage gaps are visible rather than silently dropped.
NO_DOMAIN_KEY = "(none)"

#: Bucket for a capture, or a pack that named a domain, with no record.
UNRECORDED_KEY = "unrecorded"

#: Version bucket for a capture record that carries no rule version ``v``.
UNVERSIONED_KEY = "unversioned"

#: Bucket for a pack whose request named no domain.
NO_PACK_DOMAIN_KEY = "no_domain"

#: Doc-id prefix of a session capture's parent row.
_CAPTURE_PREFIX = "capture:"

#: Default scan limit for trace + document listing and event windows.
_DEFAULT_SCAN_LIMIT = 1000


@dataclass
class DomainUsage:
    """Per-domain usage tally across traces, documents, and pack feedback."""

    domain: str
    document_count: int = 0
    trace_count: int = 0
    packs_served: int = 0
    graded_packs: int = 0
    graded_successes: int = 0

    @property
    def success_rate(self) -> float | None:
        """Fraction of graded packs that succeeded, or ``None`` if none graded."""
        if self.graded_packs == 0:
            return None
        return self.graded_successes / self.graded_packs

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "document_count": self.document_count,
            "trace_count": self.trace_count,
            "packs_served": self.packs_served,
            "graded_packs": self.graded_packs,
            "graded_successes": self.graded_successes,
            "success_rate": self.success_rate,
        }


@dataclass
class ResolutionTally:
    """Counts of recorded ``domain_resolution`` values (recording only)."""

    total: int = 0
    by_how: dict[str, int] = field(default_factory=dict)
    by_resolved: dict[str, int] = field(default_factory=dict)
    by_version: dict[str, int] = field(default_factory=dict)

    def add(
        self, how: str, resolved: str | None = None, version: str | None = None
    ) -> None:
        self.total += 1
        self.by_how[how] = self.by_how.get(how, 0) + 1
        if resolved is not None:
            self.by_resolved[resolved] = self.by_resolved.get(resolved, 0) + 1
        if version is not None:
            self.by_version[version] = self.by_version.get(version, 0) + 1


@dataclass
class ResolutionAudit:
    """Rows whose ``domain_resolution`` no sanctioned writer put there (#1448)."""

    non_capture_rows_with_record: int = 0
    captures_not_sweep_shaped: int = 0
    not_sweep_shaped_with_record: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "non_capture_rows_with_record": self.non_capture_rows_with_record,
            "captures_not_sweep_shaped": self.captures_not_sweep_shaped,
            "with_record": self.not_sweep_shaped_with_record,
        }


@dataclass
class DomainReport:
    """Aggregate domain usage report."""

    days: int
    domains: list[DomainUsage] = field(default_factory=list)
    captures: ResolutionTally = field(default_factory=ResolutionTally)
    packs: ResolutionTally = field(default_factory=ResolutionTally)
    audit: ResolutionAudit = field(default_factory=ResolutionAudit)

    def to_payload(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "days": self.days,
            "domains": [d.to_dict() for d in self.domains],
            "capture_domain_resolution": {
                "captures": self.captures.total,
                "by_how": _sorted_counts(self.captures.by_how),
                "by_resolved": _sorted_counts(self.captures.by_resolved),
                "by_version": _sorted_counts(self.captures.by_version),
            },
            "pack_domain_resolution": {
                "packs": self.packs.total,
                "by_how": _sorted_counts(self.packs.by_how),
            },
            "domain_resolution_audit": self.audit.to_dict(),
        }


def _sorted_counts(counts: Mapping[str, int]) -> dict[str, int]:
    """``counts`` largest first, ties by name, so the payload is stable."""
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _tally_capture(tally: ResolutionTally, metadata: Mapping[str, Any]) -> None:
    """Count one capture by its record; a missing or malformed one is unrecorded."""
    record = metadata.get(DOMAIN_RESOLUTION_KEY)
    how = record.get("how") if isinstance(record, Mapping) else None
    if not isinstance(how, str) or not how:
        tally.add(UNRECORDED_KEY, UNRECORDED_KEY, UNRECORDED_KEY)
        return
    resolved = record.get("resolved") if isinstance(record, Mapping) else None
    named = isinstance(resolved, str) and bool(resolved)
    version = record.get("v") if isinstance(record, Mapping) else None
    tally.add(
        how,
        resolved if named else NO_DOMAIN_KEY,
        (
            str(version)
            if isinstance(version, int) and not isinstance(version, bool)
            else UNVERSIONED_KEY
        ),
    )


def _tally_if_capture(tally: ResolutionTally, doc: Mapping[str, Any]) -> None:
    """Count ``doc`` when it is a session capture's parent row (not a chunk)."""
    doc_id = str(doc.get("doc_id") or "")
    if doc_id.startswith(_CAPTURE_PREFIX) and not is_chunk_doc_id(doc_id):
        _tally_capture(tally, doc.get("metadata") or {})


def _audit_document(audit: ResolutionAudit, doc: Mapping[str, Any]) -> None:
    """Count ``doc`` if it is a parent row no sanctioned writer would leave so."""
    doc_id = str(doc.get("doc_id") or "")
    # A redaction tombstone keeps none of the sweep's marks and no record,
    # and a redaction is a sanctioned write, so it is not counted.
    if is_chunk_doc_id(doc_id) or is_redaction_tombstone(dict(doc)):
        return
    raw = doc.get("metadata")
    metadata: Mapping[str, Any] = raw if isinstance(raw, Mapping) else {}
    has_record = DOMAIN_RESOLUTION_KEY in metadata
    if not doc_id.startswith(_CAPTURE_PREFIX):
        if has_record:
            audit.non_capture_rows_with_record += 1
        return
    if not is_sweep_shaped_capture(doc_id, metadata):
        audit.captures_not_sweep_shaped += 1
        if has_record:
            audit.not_sweep_shaped_with_record += 1


def _tally_pack(tally: ResolutionTally, payload: Mapping[str, Any]) -> None:
    """Count one pack by its record, or by why it has none."""
    if payload.get("domain") is None:
        tally.add(NO_PACK_DOMAIN_KEY)
        return
    record = payload.get(DOMAIN_RESOLUTION_KEY)
    how = record.get("how") if isinstance(record, Mapping) else None
    tally.add(how if isinstance(how, str) and how else UNRECORDED_KEY)


def _document_domains(metadata: Mapping[str, Any]) -> list[str]:
    """Extract domain value(s) from one document's metadata.

    Prefers the canonical ``content_tags.domain`` facet (a list, written by the
    classification pipeline). Falls back to a flat ``metadata['domain']``
    (string or list) used by simpler ingest paths. Returns an empty list when
    no domain is present so the caller can attribute it to ``(none)``.
    """
    content_tags = metadata.get("content_tags")
    if isinstance(content_tags, Mapping):
        raw = content_tags.get("domain")
        if isinstance(raw, list):
            return [str(d) for d in raw if str(d)]
        if isinstance(raw, str) and raw:
            return [raw]
    flat = metadata.get("domain")
    if isinstance(flat, list):
        return [str(d) for d in flat if str(d)]
    if isinstance(flat, str) and flat:
        return [flat]
    return []


def analyze_domains(
    trace_store: TraceStore,
    document_store: DocumentStore,
    event_log: EventLog,
    *,
    days: int = 30,
    scan_limit: int = _DEFAULT_SCAN_LIMIT,
) -> DomainReport:
    """Build the per-domain usage report across the three sources.

    Args:
        trace_store: Source for :attr:`TraceContext.domain` tallies.
        document_store: Source for document ``domain`` tallies.
        event_log: Source for pack-served / graded-pack / success tallies,
            windowed to the last ``days``.
        days: Event look-back window for pack + feedback events.
        scan_limit: Max traces, documents, and per-event-type events to scan.

    Returns:
        A :class:`DomainReport`. Every observed domain gets one row; items,
        traces, and packs with no domain are attributed to :data:`NO_DOMAIN_KEY`
        so coverage gaps stay visible.
    """
    usage: dict[str, DomainUsage] = {}
    captures, packs = ResolutionTally(), ResolutionTally()
    audit = ResolutionAudit()

    def _row(domain: str) -> DomainUsage:
        if domain not in usage:
            usage[domain] = DomainUsage(domain=domain)
        return usage[domain]

    # 1. Traces — TraceContext.domain.
    for trace in trace_store.query(limit=scan_limit):
        domain = (trace.context.domain if trace.context else None) or NO_DOMAIN_KEY
        _row(domain).trace_count += 1

    # 2. Documents — ContentTags.domain (or flat domain) in metadata. A
    #    multi-domain document counts once per domain it carries; a document
    #    with no domain counts once under (none).
    offset = 0
    while True:
        batch = document_store.list_documents(limit=scan_limit, offset=offset)
        if not batch:
            break
        for doc in batch:
            _tally_if_capture(captures, doc)
            _audit_document(audit, doc)
            domains = _document_domains(doc.get("metadata") or {})
            if not domains:
                _row(NO_DOMAIN_KEY).document_count += 1
            else:
                for domain in domains:
                    _row(domain).document_count += 1
        if len(batch) < scan_limit:
            break
        offset += scan_limit

    # 3. Pack + feedback events — grouped by the pack payload's domain. Reuse
    #    the shared join so semantics can't drift from the learning loop.
    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=scan_limit
    )

    for payload in pack_payloads.values():
        domain = str(payload.get("domain") or "").strip() or NO_DOMAIN_KEY
        _row(domain).packs_served += 1
        _tally_pack(packs, payload)

    for event in feedback_events:
        payload = event.payload or {}
        pack_id = str(payload.get("pack_id") or "").strip()
        pack_payload = pack_payloads.get(pack_id) if pack_id else None
        if pack_payload is None:
            # No matching assembly event → can't attribute a domain. Skip
            # rather than guess; the pack-served tally already counts only
            # assemblies, so unmatched feedback is genuinely unattributable.
            continue
        domain = str(pack_payload.get("domain") or "").strip() or NO_DOMAIN_KEY
        row = _row(domain)
        row.graded_packs += 1
        if bool(payload.get("success")):
            row.graded_successes += 1

    report = DomainReport(
        days=days,
        domains=sorted(
            usage.values(),
            key=lambda u: (-u.document_count, -u.trace_count, u.domain),
        ),
        captures=captures,
        packs=packs,
        audit=audit,
    )
    logger.debug(
        "domain_report_built",
        domains=len(report.domains),
        days=days,
    )
    return report


__all__ = [
    "NO_DOMAIN_KEY",
    "NO_PACK_DOMAIN_KEY",
    "UNRECORDED_KEY",
    "UNVERSIONED_KEY",
    "DomainReport",
    "DomainUsage",
    "ResolutionAudit",
    "ResolutionTally",
    "analyze_domains",
]
