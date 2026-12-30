"""Re-run entity extraction for stored memories whose extraction was lost.

A memory whose extraction failed (a reply cut off at the token cap, an
unreadable reply, a graph write that landed nothing) is stored intact with no
graph entity extracted from it. Saving it again cannot repair it: the save
path's exact-hash dedup answers "already exists" and extracts nothing. This
module is the repair behind ``trellis admin reextract-memories``.

**One extraction path.** Each repaired document goes through
:func:`~trellis.extract.memory_ingest_hook.run_memory_extraction`, the function
every save path calls, with the extractor
:func:`~trellis.extract.memory_ingest_hook.build_memory_extractor` builds, so
the draft policy, the governed ``MutationExecutor`` batch and the
``extraction.failed`` telemetry are the save path's own. The document row is
only read: nothing here calls ``put_document``, so its content, hash, tags,
lifecycle and ``updated_at`` are untouched.

**The arguments a save passes, recovered from the row.** ``doc_id`` and
``content`` are the stored row's. ``participant_names`` is
:data:`~trellis.ingest_corpus.conversations.CONVERSATION_PARTICIPANT_NAMES` for a
conversation (the tuple ``ingest conversations`` passes) and empty otherwise
(what ``save_memory`` and ``ingest corpus`` pass). ``requested_by`` is not
recoverable as the original surface and is :data:`REQUESTED_BY`, so the
repair's graph writes are attributable to it.

**Eligibility** (:func:`eligibility_refusal`), in order; the first that holds
is the reason code:

* ``not_found`` — no document has the id;
* ``chunk`` — a corpus chunk id (``<parent>#chunk-<n>``); extraction runs on
  the parent's full text, never on a chunk;
* ``capture`` — a session capture (``capture:`` id); the capture writer never
  extracts;
* ``not_a_memory`` — no ``MEMORY_STORED`` row names the id. ``save_memory``,
  ``ingest corpus`` and ``ingest conversations`` each emit one per stored
  memory; nothing else in the document store does;
* ``archived`` / ``superseded`` — the row's lifecycle state;
* ``labelled`` — labelled above what an undeclared route may carry, the same
  skip every save path makes, because extracted names land in an unlabelled
  graph.

**Already done.** Whether a document is skipped turns first on its own
extraction record, read without a window by
:func:`~trellis.ops.memory_extraction_health.memory_extraction_outcome` with
the comparison ``analyze health`` makes:

* **lost** (a loss row with no strictly newer success row): eligible, whatever
  links to it. A loss means that pass wrote nothing, so an entity linked to
  the document normally came from another writer (``save_knowledge``
  evidence, a caller ``entity.create``, another memory's reply) and proves
  nothing. The one exception is history: a loss recorded before success rows
  existed, followed by a successful pass on that older build, also reads as
  lost, and re-extracting it mints its entities again. Each row therefore
  carries ``linked_entities`` so a dry run shows which lost documents to
  inspect first;
* **succeeded** (a success row and no loss row at or after it):
  ``skipped_not_lost``. This is what makes a second run a no-op, including a
  run whose only write upserted an entity that already existed and so left no
  new link;
* **neither row** (extraction was off at save time, or the memory predates
  success rows): skipped as ``skipped_has_entities`` when some graph entity
  already links to it, meaning a node whose id *is* the document id (the
  alias-match document anchor), any edge on that node, or a current node whose
  ``document_ids`` names it; refused as ``refused_link_check_truncated`` when
  that read came back full; eligible otherwise. A corpus document synced
  without ``--extract`` is in this case, so ``--doc-id`` reaches it.

``force`` skips all three checks and re-extracts anyway; the drafts a run mints
get new ids, so it can duplicate the fresh entities of an earlier pass. Resolved
and anchor drafts upsert by id.

**Not locked.** Two concurrent ``apply`` runs over the same document both
send it; run one at a time.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Final

import structlog

from trellis.extract.memory_ingest_hook import (
    build_memory_extractor,
    memory_extraction_env_enabled,
    run_memory_extraction,
)
from trellis.ingest_corpus.conversations import CONVERSATION_PARTICIPANT_NAMES
from trellis.ingest_corpus.models import is_chunk_doc_id
from trellis.llm.egress import may_reach_route
from trellis.ops.memory_extraction_health import (
    NOT_A_LOSS_ALONE_KINDS,
    SAVE_MEMORY_SOURCE_HINT,
    lost_memory_documents,
    memory_extraction_outcome,
)
from trellis.retrieve.lifecycle import ARCHIVED_STATE, SUPERSEDED_STATE
from trellis.schemas.classification import LIFECYCLE_KEY, sensitivity_of
from trellis.schemas.document_metadata import document_form_of
from trellis.stores.base.event_log import EventType
from trellis.stores.base.graph_query import DOC_LINK_FIELD, FilterClause, NodeQuery

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

__all__ = [
    "DEFAULT_GRAPH_SCAN_LIMIT",
    "REQUESTED_BY",
    "STATUSES_FIXED",
    "ReextractOutcome",
    "ReextractReport",
    "eligibility_refusal",
    "reextract_memories",
]

#: Audit identifier on the repair's graph writes.
REQUESTED_BY: Final = "cli:admin-reextract-memories"

#: Current doc-linked nodes read for the "already extracted" check. A read
#: that comes back full without finding the document cannot prove absence,
#: so the document is refused (``refused_link_check_truncated``).
DEFAULT_GRAPH_SCAN_LIMIT: Final = 20000

STATUS_WOULD_REEXTRACT: Final = "would_reextract"
STATUS_REEXTRACTED: Final = "reextracted"
STATUS_SKIPPED_HAS_ENTITIES: Final = "skipped_has_entities"
STATUS_SKIPPED_NOT_LOST: Final = "skipped_not_lost"

#: Statuses outside the ``refused_<reason>`` / ``failed_<kind>`` families.
STATUSES_FIXED: Final = frozenset(
    {
        STATUS_WOULD_REEXTRACT,
        STATUS_REEXTRACTED,
        STATUS_SKIPPED_HAS_ENTITIES,
        STATUS_SKIPPED_NOT_LOST,
    }
)

#: Reasons a document is refused, in the order they are checked.
REFUSAL_REASONS: Final = (
    "not_found",
    "chunk",
    "capture",
    "not_a_memory",
    "archived",
    "superseded",
    "labelled",
    "link_check_truncated",
)

#: ``failed_<kind>`` kinds this module decides itself; a kind read off an
#: ``extraction.failed`` row is the row's own.
FAILED_EXTRACTION_DISABLED: Final = "extraction_disabled"
FAILED_EXTRACTOR_UNAVAILABLE: Final = "extractor_unavailable"
FAILED_EXTRACTOR_RAISED: Final = "extractor_raised"
FAILED_NO_DRAFTS: Final = "no_drafts"
FAILED_MALFORMED_KIND: Final = "malformed"

_CAPTURE_PREFIX = "capture:"
_CONVERSATION_PREFIX = "conversation:"
_CONVERSATION_FORM = "conversation"

#: A failure kind is printed into a status only in this shape.
_KIND_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")


@dataclass
class ReextractOutcome:
    """What happened to one selected document."""

    doc_id: str
    status: str
    entities_written: int = 0
    edges_written: int = 0
    characters: int = 0
    #: Whether the stored content was handed to the extractor on this run.
    sent: bool = False
    #: A lost document that some graph entity already links to. Usually the
    #: link is another writer's, but a loss recorded before success rows
    #: existed, followed by a successful pass on that older build, reads as
    #: lost too, and re-extracting it mints its entities a second time.
    linked_entities: bool = False

    def to_dict(self) -> dict[str, Any]:
        """The JSON row for this document."""
        return {
            "doc_id": self.doc_id,
            "status": self.status,
            "entities_written": self.entities_written,
            "edges_written": self.edges_written,
            "characters": self.characters,
            "linked_entities": self.linked_entities,
        }


@dataclass
class ReextractReport:
    """Per-document outcomes plus the totals the command prints."""

    dry_run: bool
    outcomes: list[ReextractOutcome] = field(default_factory=list)
    #: Selected documents past ``limit``, never looked at.
    not_considered: int = 0
    #: ``lost`` selection only: the health read was capped.
    lost_scan_truncated: bool = False

    @property
    def failed(self) -> int:
        """Documents whose status is a ``failed_<kind>``."""
        return sum(1 for o in self.outcomes if o.status.startswith("failed_"))

    def to_dict(self) -> dict[str, Any]:
        """The JSON payload, without the command's own ``status``."""
        by_status: dict[str, int] = {}
        for outcome in self.outcomes:
            by_status[outcome.status] = by_status.get(outcome.status, 0) + 1
        eligible = [
            o
            for o in self.outcomes
            if o.status in (STATUS_WOULD_REEXTRACT, STATUS_REEXTRACTED)
            or o.status.startswith("failed_")
        ]
        return {
            "dry_run": self.dry_run,
            "documents": [o.to_dict() for o in self.outcomes],
            "totals": {
                "selected": len(self.outcomes),
                "not_considered": self.not_considered,
                "by_status": dict(sorted(by_status.items())),
                # The LLM spend basis: one extraction call per eligible
                # document, over this many characters. No price is assumed.
                "eligible_documents": len(eligible),
                "eligible_characters": sum(o.characters for o in eligible),
                # What this run actually handed to the extractor: zero on a
                # dry run, and never a document that failed before the send.
                "sent_documents": sum(1 for o in self.outcomes if o.sent),
                "sent_characters": sum(o.characters for o in self.outcomes if o.sent),
                "entities_written": sum(o.entities_written for o in self.outcomes),
                "edges_written": sum(o.edges_written for o in self.outcomes),
                "failed": self.failed,
            },
            "lost_scan_truncated": self.lost_scan_truncated,
        }


def eligibility_refusal(  # noqa: PLR0911 - one return per reason code, in order
    registry: StoreRegistry, doc: dict[str, Any] | None, doc_id: str
) -> str | None:
    """The reason code a document may not be re-extracted, or ``None``.

    Covers everything but the "already extracted" check, which needs the
    graph scan; see the module docstring for the order.
    """
    if doc is None:
        return "not_found"
    if is_chunk_doc_id(doc_id):
        return "chunk"
    if doc_id.startswith(_CAPTURE_PREFIX):
        return "capture"
    if not _has_memory_stored(registry, doc_id):
        return "not_a_memory"
    metadata = doc.get("metadata") or {}
    state = _lifecycle_state(metadata)
    if state == ARCHIVED_STATE:
        return "archived"
    if state == SUPERSEDED_STATE:
        return "superseded"
    # ``local=False`` whatever the route declares, as on every save path: the
    # reason is the unlabelled graph, not the route.
    if not may_reach_route(sensitivity_of(metadata), local=False):
        return "labelled"
    return None


def reextract_memories(
    registry: StoreRegistry,
    *,
    doc_ids: Sequence[str] = (),
    lost: bool = False,
    days: int = 7,
    limit: int | None = None,
    apply: bool = False,
    force: bool = False,
    graph_scan_limit: int = DEFAULT_GRAPH_SCAN_LIMIT,
    extractor_factory: Callable[..., Any] = build_memory_extractor,
) -> ReextractReport:
    """Select documents, check each, and (with ``apply``) re-extract them.

    ``lost`` selects what ``analyze health`` currently reports as lost over
    ``days`` (:func:`~trellis.ops.memory_extraction_health.lost_memory_documents`,
    newest loss first), ahead of any ``doc_ids``. ``limit`` caps the documents
    considered. Without ``apply`` nothing is built, sent or written.
    """
    report = ReextractReport(dry_run=not apply)
    selected: list[str] = []
    if lost:
        found = lost_memory_documents(registry.operational.event_log, days=days)
        report.lost_scan_truncated = found.failure_scan.truncated
        selected.extend(found.document_ids)
    selected.extend(doc_ids)
    selected = list(dict.fromkeys(selected))
    if limit is not None and len(selected) > limit:
        report.not_considered = len(selected) - limit
        selected = selected[:limit]
    if not selected:
        return report

    run = _Run(
        registry,
        apply=apply,
        force=force,
        graph_scan_limit=graph_scan_limit,
        extractor_factory=extractor_factory,
    )
    report.outcomes.extend(run.outcome_for(doc_id) for doc_id in selected)
    return report


class _Run:
    """One invocation's shared state: the link scan and the lazy extractor."""

    def __init__(
        self,
        registry: StoreRegistry,
        *,
        apply: bool,
        force: bool,
        graph_scan_limit: int,
        extractor_factory: Callable[..., Any],
    ) -> None:
        self._registry = registry
        self._apply = apply
        self._force = force
        self._factory = extractor_factory
        self._linked, self._scan_full = _doc_linked_ids(registry, graph_scan_limit)
        self._extractor: Any = None
        self._extractor_failure: str | None = None
        self._extractor_built = False

    def outcome_for(self, doc_id: str) -> ReextractOutcome:
        """Check one document and, when applying, re-extract it."""
        registry = self._registry
        doc = registry.knowledge.document_store.get(doc_id)
        refusal = eligibility_refusal(registry, doc, doc_id)
        if refusal is not None or doc is None:
            return ReextractOutcome(doc_id, f"refused_{refusal or 'not_found'}")
        content = str(doc.get("content") or "")
        outcome = ReextractOutcome(
            doc_id, STATUS_WOULD_REEXTRACT, characters=len(content)
        )
        # A document that is lost had an extraction that wrote nothing, so an
        # entity linked to it came from another writer: it never blocks the
        # repair. Otherwise its own success row, then any link, means done.
        if not self._force:
            state = memory_extraction_outcome(registry.operational.event_log, doc_id)
            skip = (
                None
                if state == "lost"
                else self._skip_status(doc_id, succeeded=state == "succeeded")
            )
            if skip is not None:
                outcome.status = skip
                return outcome
            outcome.linked_entities = state == "lost" and _has_linked_entities(
                registry, doc_id, self._linked
            )
        if not self._apply:
            return outcome
        failure = self._ensure_extractor()
        if failure is not None:
            outcome.status = f"failed_{failure}"
            return outcome
        _reextract_one(registry, self._extractor, doc, outcome)
        return outcome

    def _skip_status(self, doc_id: str, *, succeeded: bool) -> str | None:
        """Why a document that is not lost is skipped, or ``None`` to proceed."""
        if succeeded:
            return STATUS_SKIPPED_NOT_LOST
        if _has_linked_entities(self._registry, doc_id, self._linked):
            return STATUS_SKIPPED_HAS_ENTITIES
        if self._scan_full:
            return "refused_link_check_truncated"
        return None

    def _ensure_extractor(self) -> str | None:
        """Build the extractor once; the ``failed_<kind>`` kind if it cannot be."""
        if not self._extractor_built:
            self._extractor_built = True
            if not memory_extraction_env_enabled(self._registry):
                self._extractor_failure = FAILED_EXTRACTION_DISABLED
            else:
                self._extractor = self._factory(self._registry, opt_in=True)
                if self._extractor is None:
                    self._extractor_failure = FAILED_EXTRACTOR_UNAVAILABLE
        return self._extractor_failure


def _reextract_one(
    registry: StoreRegistry,
    extractor: Any,
    doc: dict[str, Any],
    outcome: ReextractOutcome,
) -> None:
    """Run the save path's extraction over one stored row and classify it."""
    doc_id = outcome.doc_id
    metadata = doc.get("metadata") or {}
    # Asked again right above the send: the egress predicate must sit in the
    # function that hands stored content to the extractor.
    if not may_reach_route(sensitivity_of(metadata), local=False):
        outcome.status = "refused_labelled"
        return
    started = datetime.now(tz=UTC)
    recorder = _RaiseRecorder(extractor)
    outcome.sent = True
    entities, edges = run_memory_extraction(
        registry,
        recorder,
        doc_id,
        str(doc.get("content") or ""),
        requested_by=REQUESTED_BY,
        participant_names=_participant_names(doc_id, metadata),
    )
    outcome.entities_written = entities
    outcome.edges_written = edges
    if entities or edges:
        outcome.status = STATUS_REEXTRACTED
        return
    kind = _newest_loss_kind(registry, doc_id, since=started)
    if kind is None:
        kind = FAILED_EXTRACTOR_RAISED if recorder.raised else FAILED_NO_DRAFTS
    outcome.status = f"failed_{kind}"


class _RaiseRecorder:
    """Forwards ``extract`` and remembers whether it raised.

    ``run_memory_extraction`` returns ``(0, 0)`` for a raise and for a pass
    with nothing to write alike; a client error that writes no
    ``extraction.failed`` row would otherwise read as "no drafts".
    """

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.raised = False

    @property
    def name(self) -> Any:
        """The wrapped extractor's, for the row a raise writes."""
        return getattr(self._inner, "name", type(self._inner).__name__)

    @property
    def tier(self) -> Any:
        return getattr(self._inner, "tier", None)

    async def extract(self, raw: Any, **kwargs: Any) -> Any:
        try:
            return await self._inner.extract(raw, **kwargs)
        except BaseException:
            self.raised = True
            raise


def _participant_names(doc_id: str, metadata: dict[str, Any]) -> tuple[str, ...]:
    """The ``participant_names`` the document's own save path passed."""
    if (
        doc_id.startswith(_CONVERSATION_PREFIX)
        or document_form_of(metadata) == _CONVERSATION_FORM
    ):
        return CONVERSATION_PARTICIPANT_NAMES
    return ()


def _newest_loss_kind(
    registry: StoreRegistry, doc_id: str, *, since: datetime
) -> str | None:
    """The kind of the newest loss row this run wrote for ``doc_id``."""
    try:
        events = registry.operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED,
            since=since,
            payload_filters={
                "document_id": doc_id,
                "source_hint": SAVE_MEMORY_SOURCE_HINT,
            },
            order="desc",
            limit=20,
        )
    except Exception:
        logger.exception("reextract_failure_read_failed", doc_id=doc_id)
        return None
    for event in events:
        kind = (event.payload or {}).get("failure_kind")
        if isinstance(kind, str) and kind in NOT_A_LOSS_ALONE_KINDS:
            continue
        if isinstance(kind, str) and _KIND_RE.fullmatch(kind):
            return kind
        return FAILED_MALFORMED_KIND
    return None


def _has_memory_stored(registry: StoreRegistry, doc_id: str) -> bool:
    """Whether a ``MEMORY_STORED`` row names ``doc_id``."""
    events = registry.operational.event_log.get_events(
        event_type=EventType.MEMORY_STORED, entity_id=doc_id, limit=1
    )
    return bool(events)


def _lifecycle_state(metadata: dict[str, Any]) -> str | None:
    record = metadata.get(LIFECYCLE_KEY)
    if not isinstance(record, dict):
        return None
    state = record.get("state")
    return state if isinstance(state, str) else None


def _doc_linked_ids(registry: StoreRegistry, limit: int) -> tuple[set[str], bool]:
    """Document ids current doc-linked nodes name, and whether the read was full."""
    graph = registry.knowledge.graph_store
    query = NodeQuery(filters=(FilterClause(DOC_LINK_FIELD, "exists"),), limit=limit)
    try:
        nodes = list(graph.execute_node_query(query))
    except NotImplementedError:
        # A backend without a DSL compiler: the unfiltered scan, which the
        # full-read check below still judges.
        nodes = list(graph.query(limit=limit))
    linked: set[str] = set()
    for node in nodes:
        for doc_id in node.get("document_ids") or []:
            if isinstance(doc_id, str):
                linked.add(doc_id)
    return linked, len(nodes) >= limit


def _has_linked_entities(
    registry: StoreRegistry, doc_id: str, linked: set[str]
) -> bool:
    """Whether some graph entity already links to ``doc_id``."""
    if doc_id in linked:
        return True
    graph = registry.knowledge.graph_store
    if graph.get_node(doc_id) is not None:
        return True
    return bool(graph.get_edges(doc_id))
