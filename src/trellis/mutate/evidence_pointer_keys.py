"""Document metadata keys a caller may not use to withhold or redirect an item.

The pack builder withholds items *by id*. A document whose ``metadata.lifecycle``
says ``superseded`` withholds every candidate under the document's id, so a
document written at a graph node's id hides that node too, and a document that
carries ``metadata.evidence_ref`` becomes the successor another item's
``superseded_by`` resolves to, which withholds that item. Both keys therefore
reach an item other than the document, so a caller does not get to set them.
Each has a governed writer, named in its refusal message.

``correction_proposal_id``, ``correction_of`` and ``correction_evidence_uri``
are refused the same way, as defence in depth: ``trellis curate corrections
apply`` writes them on the successor it stores, as a note for people. Its
ownership rule reads only the ``CORRECTION_APPLY_STARTED`` events, never these
keys, and its write goes through the executor directly, not through any door
below.

``domain_resolution`` (:data:`~trellis.ops.domain_resolution.DOMAIN_RESOLUTION_KEY`)
is refused the same way, for another reason (#1448): it says which project a
document was written in, and the demotion pass reads it to discount unhelpful
citations from a pack scoped to another project
(``TRELLIS_DEMOTION_CITATION_SCOPE=own_project``), so a made-up record would
shield a memory from noise tagging. Its writers are the session-capture sweep
(through corpus sync's ``sync_records``) and ``trellis worker
backfill-project-records`` (through ``apply_derived_metadata``); neither passes
a door below. Refusing the key alone did not stop a caller steering a record:
the backfill picks its rows by the ``capture:`` id prefix and joins them by
``metadata.session_id``, both caller-writable, so that namespace is reserved at
the handler too (``evidence_handler.capture_write_refusal``) and the backfill
reads only sweep-shaped rows.

The handler cannot hold this rule for every door:
``save_memory(supersedes=)`` stamps a document's ``lifecycle`` through
``evidence.ingest`` on purpose, so ``EvidenceIngestHandler`` accepts both
keys. The rule sits at the agent-facing doors instead, in two strengths:

* **Strict** (``POST /documents``): the key is refused whatever its value.
* **Restore form** (``POST /commands/batch``, MCP ``execute_mutation``): the
  documented operator undo of a supersession stamp sends the document's metadata
  bag back through ``evidence.ingest`` with ``lifecycle`` set to ``current``, so
  a ``lifecycle`` is accepted when it says ``{"state": "current"}`` with every
  other field null or at its default (the record ``Lifecycle()`` dumps), and an
  ``evidence_ref`` when it is the value the document the command will write
  already holds, so a round-tripped bag keeps working. Anything else is refused:
  a ``current`` record that also carries a ``deprecation_reason`` would forge the
  tombstone a redaction leaves, which blocks later writes to the id.

``POST /evidence`` needs neither: it never stores the body's own ``metadata``.

**A graph node's ``evidence_ref``** (:func:`node_evidence_ref_refusal`) reaches
the same place from the other side: a node that carries one is the item another
item's ``superseded_by`` resolves to. ``entity.create``, ``entity.update`` and
``observation.record`` keep the field, since they are its governed writers, but
a value a caller supplies must name a document that exists and that the caller
may read, and a node that already holds one keeps it: a different value is
refused, the unchanged value (a read-back node sent again) is accepted.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from trellis.core.precedent_document import is_promoted_precedent_document
from trellis.core.strict_json import strict_json_equal
from trellis.mutate.sensitivity_floor import visible_document
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.retrieve.lifecycle import EVIDENCE_REF_KEY
from trellis.retrieve.precedents import PrecedentClearance
from trellis.schemas.classification import LIFECYCLE_KEY, Lifecycle

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trellis.mutate.commands import Command
    from trellis.schemas.classification import Sensitivity
    from trellis.stores.base.document import DocumentStore
    from trellis.stores.base.graph import GraphStore

#: ``metadata`` keys a document write may not carry, with the refusal each gets.
DOCUMENT_POINTER_REFUSALS: Final[dict[str, str]] = {
    LIFECYCLE_KEY: (
        "metadata.lifecycle may not be set on a document write: it withholds "
        "every item under the document's id, a graph node's included. Supersede "
        "a document with MCP save_memory(supersedes=...); bring an archived one "
        "back with the retention.restore command. Nothing was written"
    ),
    EVIDENCE_REF_KEY: (
        "metadata.evidence_ref may not be set on a document write: it names the "
        "document another item is superseded by. MCP "
        "save_knowledge(evidence_ref=...) sets it on a graph node. "
        "Nothing was written"
    ),
    "correction_proposal_id": (
        "metadata.correction_proposal_id may not be set on a document write: "
        "only trellis curate corrections apply writes it, on the successor it "
        "stores. Propose a correction with MCP propose_correction. "
        "Nothing was written"
    ),
    "correction_of": (
        "metadata.correction_of may not be set on a document write: only "
        "trellis curate corrections apply writes it, on the successor it "
        "stores. Propose a correction with MCP propose_correction. "
        "Nothing was written"
    ),
    "correction_evidence_uri": (
        "metadata.correction_evidence_uri may not be set on a document write: "
        "only trellis curate corrections apply writes it, on the successor it "
        "stores. Propose a correction with MCP "
        "propose_correction(evidence_uri=...). Nothing was written"
    ),
    DOMAIN_RESOLUTION_KEY: (
        "metadata.domain_resolution may not be set on a document write: it "
        "names the project the document was written in, which demotion reads. "
        "Only the session-capture sweep and trellis worker "
        "backfill-project-records write it. Nothing was written"
    ),
}

#: Added to the ``lifecycle`` refusal at a door that accepts the restore form.
LIFECYCLE_RESTORE_NOTE: Final[str] = (
    '. A caller may write a lifecycle only as {"state": "current"}, with any '
    "other field null or at its default: that restores a document a "
    "supersession stamp withheld"
)

POINTER_KEYS: Final[frozenset[str]] = frozenset(DOCUMENT_POINTER_REFUSALS)

#: Lifecycle fields the restore form may carry, but only as null.
_NULL_ONLY_FIELDS: Final[frozenset[str]] = frozenset(
    {"valid_from", "valid_until", "superseded_by", "deprecation_reason"}
)
_DEFAULT_CLASSIFICATION_VERSION: Final[str] = Lifecycle().classification_version


#: ``ValidationError.code`` of a node ``evidence_ref`` refusal, one per reason.
NODE_EVIDENCE_REF_UNREADABLE: Final[str] = "node_evidence_ref_unreadable"
NODE_EVIDENCE_REF_CHANGED: Final[str] = "node_evidence_ref_changed"
NODE_EVIDENCE_REF_NOT_A_STRING: Final[str] = "node_evidence_ref_not_a_string"

#: Longest caller-supplied id a refusal message echoes back. The message becomes
#: the immutable ``mutation.rejected`` audit event, so a value is never copied
#: into it whole.
_ECHO_LIMIT: Final[int] = 120


@dataclass(frozen=True)
class PointerKeyRefusal:
    """Why a document write was refused: the offending key and the message."""

    key: str
    message: str


@dataclass(frozen=True)
class NodeEvidenceRefRefusal:
    """Why a graph node's ``evidence_ref`` was refused: the audit code and message."""

    code: str
    message: str


def _is_restore_form(value: object) -> bool:
    """Whether ``value`` is the documented restore record.

    ``{"state": "current"}``, optionally with the other :class:`Lifecycle`
    fields at their defaults, so the record ``Lifecycle().model_dump()``
    produces passes too. A set value in any other field is refused, not merely
    the withholding ones: ``deprecation_reason`` set to ``redacted`` on a
    document with empty content is the tombstone a redaction leaves
    (:func:`~trellis.core.document_write.is_redaction_tombstone`), which blocks
    later writes to the id, corpus sync and promotion. An unknown key is
    refused, and a record that leaves the state to its default is not the
    documented form either.
    """
    if not isinstance(value, dict) or value.get("state") != "current":
        return False
    for key, field_value in value.items():
        if key == "state":
            continue
        if key in _NULL_ONLY_FIELDS and field_value is None:
            continue
        if (
            key == "classification_version"
            and field_value == _DEFAULT_CLASSIFICATION_VERSION
        ):
            continue
        return False
    return True


def pointer_key_refusal(
    metadata: Mapping[str, Any],
    *,
    stored_metadata: Mapping[str, Any] | None = None,
    strict: bool = False,
) -> PointerKeyRefusal | None:
    """The refusal for the first pointer key in ``metadata``, or ``None``.

    ``strict`` refuses either key whatever its value. Without it a ``lifecycle``
    is accepted in the restore form, and an ``evidence_ref`` when
    ``stored_metadata`` (the metadata of the row the write replaces, or ``None``
    when there is none) holds the same value under the same key.
    """
    for key, message in DOCUMENT_POINTER_REFUSALS.items():
        if key not in metadata:
            continue
        value = metadata[key]
        if strict:
            return PointerKeyRefusal(key, message)
        if key == LIFECYCLE_KEY:
            if not _is_restore_form(value):
                return PointerKeyRefusal(key, message + LIFECYCLE_RESTORE_NOTE)
        elif not (
            stored_metadata is not None
            and key in stored_metadata
            and _same_stored_value(key, stored_metadata[key], value)
        ):
            return PointerKeyRefusal(key, message)
    return None


def _same_stored_value(key: str, stored: object, value: object) -> bool:
    """Whether ``value`` is the stored value of ``key``, sent back unchanged.

    The project record is compared type-strictly (#1448): with ``==`` its
    ``v: 2.0`` or ``v: True`` would pass for a stored ``v: 2`` / ``v: 1`` and be
    stored in the caller's spelling, which every reader of ``v`` then reads as
    another value. The other keys hold document ids, where ``==`` already is
    that comparison.
    """
    if key == DOMAIN_RESOLUTION_KEY:
        return strict_json_equal(stored, value)
    return stored == value


def _unreadable_value_refusal(value: object, writer: str) -> NodeEvidenceRefRefusal:
    """The refusal for an ``evidence_ref`` value naming no document the caller reads.

    One builder for both places it is needed, so the words cannot drift apart: a
    node that holds no pointer, and a node whose pointer the caller cannot read
    (:func:`node_evidence_ref_refusal`).
    """
    if value is not None and (not isinstance(value, str) or not value):
        return NodeEvidenceRefRefusal(
            NODE_EVIDENCE_REF_NOT_A_STRING,
            f"{writer} needs evidence_ref to be the id of a document, a "
            "non-empty string. Nothing was written",
        )
    shown = value[:_ECHO_LIMIT] if isinstance(value, str) else value
    return NodeEvidenceRefRefusal(
        NODE_EVIDENCE_REF_UNREADABLE,
        f"{writer} evidence_ref {shown!r} does not name a "
        "document this credential can read: a node's evidence_ref is "
        "the document another item is superseded by, so it must exist. "
        "Save the document first (MCP save_knowledge(evidence_ref=...) "
        "checks this). Nothing was written",
    )


def _stored_pointer_readable(
    stored: object,
    *,
    document_store: DocumentStore,
    clearance: Sensitivity,
    graph_store: GraphStore | None,
) -> bool:
    """Whether the caller can read the document a node's stored pointer names.

    A promoted precedent carries no label of its own, so the plain read above
    would call it readable whatever its source's label says. Its id is also
    judged by the precedent read doors' verdict, so the refusal agrees with
    what a graph read shows of the same property (#1232).
    """
    if not isinstance(stored, str):
        return False
    if visible_document(document_store, stored, clearance=clearance) is None:
        return False
    if not is_promoted_precedent_document(stored):
        return True
    gate = PrecedentClearance(document_store, clearance, graph_store)
    return gate.verdict_of(stored) is None


def node_evidence_ref_refusal(
    properties: Mapping[str, Any],
    *,
    stored_properties: Mapping[str, Any] | None,
    document_store: DocumentStore,
    clearance: Sensitivity,
    writer: str,
    graph_store: GraphStore | None = None,
) -> NodeEvidenceRefRefusal | None:
    """The refusal for the ``evidence_ref`` a node write carries, or ``None``.

    ``properties`` is the property bag the command writes (``entity.create``'s
    or ``entity.update``'s ``properties``, or the one key an observation sets);
    ``stored_properties`` is the node's current bag, or ``None`` for a node the
    write creates. ``writer`` names the command, for the message. A bag without
    the key is no verdict. With it:

    * A node that already holds an ``evidence_ref`` keeps it. The same value is
      accepted whether or not its document still exists (a node read back and
      sent again must keep working); any other value, ``null`` included, is
      refused. A caller that can read the stored document is told the node
      "may not change" it (:data:`NODE_EVIDENCE_REF_CHANGED`). One that cannot
      (the document is above its clearance, or gone; for a promoted precedent,
      its source is) is refused a different value with the words an unreadable
      target gets, so the refusal does not say the node holds a pointer at all
      (#1057). ``null`` from that caller is accepted, as it is on a node that
      holds none: it is a no-op they cannot tell from one, and the writers keep
      the stored pointer as it was (``graph_store`` lets a precedent's
      judgement read its node; the handlers pass it).
    * On a node that holds none, a value must be a non-empty string naming a
      document the caller may read under ``clearance``. A document that does not
      exist and one above the caller's clearance are refused with the same
      message, so a refusal does not tell a key that a document it may not read
      exists. ``null`` is accepted there: it points nowhere.

    Neither refusal carries the stored value. A caller that can read some other
    document still sees a refusal where a pointerless node would accept, and a
    full-id guess equal to the stored value is accepted unread (the restore
    form); both need that exact id, the posture ``evidence.ingest``'s 409 has.
    """
    if EVIDENCE_REF_KEY not in properties:
        return None
    value = properties[EVIDENCE_REF_KEY]
    stored = (
        stored_properties.get(EVIDENCE_REF_KEY)
        if stored_properties is not None
        else None
    )
    if stored not in (None, ""):
        if value == stored:
            return None
        if _stored_pointer_readable(
            stored,
            document_store=document_store,
            clearance=clearance,
            graph_store=graph_store,
        ):
            return NodeEvidenceRefRefusal(
                NODE_EVIDENCE_REF_CHANGED,
                f"{writer} may not change a node's evidence_ref once it is set: "
                "it names the document another item is superseded by, so a node "
                "keeps the one it has. Sending the stored value again is "
                "accepted. Nothing was written",
            )
        # A ``null`` from a key that cannot read the pointer is the no-op a
        # pointerless node accepts; the writers keep the stored value.
        return None if value is None else _unreadable_value_refusal(value, writer)
    if value is not None and (
        not isinstance(value, str)
        or not value
        or visible_document(document_store, value, clearance=clearance) is None
    ):
        return _unreadable_value_refusal(value, writer)
    return None


def evidence_ingest_pointer_refusal(
    command: Command,
    *,
    document_store: DocumentStore,
    clearance: Sensitivity,
) -> PointerKeyRefusal | None:
    """The refusal for a generic-door ``evidence.ingest`` command, or ``None``.

    ``command`` is the command the door built, so the check judges what the
    command will write: the document id is the one the builder resolved (the
    caller's ``doc_id``, else the batch item's ``target_id``, else the id derived
    from the idempotency key or a fresh one) and the metadata is the prepared
    ``evidence.metadata``. The stored row is read at the caller's ``clearance``:
    a row above it reads as absent, so the comparison for ``evidence_ref``
    cannot say what a document it may not read holds.
    """
    evidence = command.args.get("evidence")
    if not isinstance(evidence, dict):
        return None
    metadata = evidence.get("metadata")
    if not isinstance(metadata, dict) or POINTER_KEYS.isdisjoint(metadata):
        return None
    doc_id = evidence.get("doc_id")
    stored: dict[str, Any] | None = None
    if isinstance(doc_id, str) and doc_id:
        stored = visible_document(document_store, doc_id, clearance=clearance)
    stored_metadata = stored.get("metadata") if stored is not None else None
    return pointer_key_refusal(
        metadata,
        stored_metadata=stored_metadata if isinstance(stored_metadata, dict) else None,
    )


__all__ = [
    "DOCUMENT_POINTER_REFUSALS",
    "LIFECYCLE_RESTORE_NOTE",
    "NODE_EVIDENCE_REF_CHANGED",
    "NODE_EVIDENCE_REF_NOT_A_STRING",
    "NODE_EVIDENCE_REF_UNREADABLE",
    "POINTER_KEYS",
    "NodeEvidenceRefRefusal",
    "PointerKeyRefusal",
    "evidence_ingest_pointer_refusal",
    "node_evidence_ref_refusal",
    "pointer_key_refusal",
]
