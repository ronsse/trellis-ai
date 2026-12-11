"""The sensitivity floor on the mutation side (#194).

:mod:`trellis.retrieve.sensitivity` withholds a document above the caller's
clearance from every read. This module is the same boundary for writes: a
mutation whose target is a document the caller may not read is refused, so a
key that cannot see a labelled document cannot overwrite, restore, redact or
relabel it either. (``retention.restore`` makes the check in its handler, which
skips such a document, and a graph node the caller may not read
(:func:`visible_node`), as it skips a missing one.)

Two layers, one predicate (:class:`~trellis.retrieve.sensitivity.DocumentClearance`):

* **Stage 2.** :class:`SensitivityFloor` is injected into the policy gate
  (:class:`~trellis.mutate.policy_gate.DefaultPolicyGate`) and asked about every
  command before a handler runs. It reads only the target document's label and
  refuses above clearance, which is what the handlers cannot see for a verb
  they were never taught about.
* **Handlers.** ``evidence.ingest`` and ``classification.set`` decide the label
  being *written*, which Stage 2 cannot know, so they run
  :func:`refuse_written_label` themselves (one rule for all three doors: a
  caller may not write a label above its own clearance), and ``evidence.ingest``
  also runs :func:`~trellis.retrieve.sensitivity.refuse_overwrite` (a cleared
  caller may not silently downgrade, #1023).

``classification.set`` and ``classification.tag_regulatory`` are the verbs Stage 2
does not guard: their handlers read the target through :func:`visible_document`,
so a document above the caller's clearance answers exactly as a missing one
(``target_not_found``), the way every read surface does. A Stage-2 refusal would
tell a key that cannot read a document that it exists.

**Transparent by default.** A ``"restricted"`` clearance (trusted-local: the
CLI, stdio MCP, auth off, an admin key) reads nothing and refuses nothing. A
store with no labels refuses no one, so a command's result, payload and audit
fields are the ones it had before this module existed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from trellis.core.precedent_document import is_promoted_precedent_document
from trellis.mutate.commands import Command, Operation
from trellis.retrieve.precedents import PrecedentClearance
from trellis.retrieve.sensitivity import (
    DocumentClearance,
    OverwriteRefusedError,
    is_public_only,
    permits,
)
from trellis.schemas.classification import (
    DATA_CLASSIFICATION_KEY,
    is_public_label,
    sensitivity_of,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from trellis.schemas.classification import Sensitivity
    from trellis.stores.base.document import DocumentStore
    from trellis.stores.base.graph import GraphStore

#: ``PolicyViolationError.policy_id`` a handler-level refusal carries, so the
#: rejection names this floor rather than a policy file entry.
SENSITIVITY_FLOOR_POLICY_ID = "sensitivity_floor"


def refuse_above_clearance(
    document_store: DocumentStore,
    doc_id: str,
    *,
    clearance: Sensitivity,
) -> None:
    """Raise :class:`OverwriteRefusedError` when ``doc_id`` is above ``clearance``.

    A missing document is no verdict, and a chunk id is judged by the higher of
    its own label and its parent's, as every read surface does.
    """
    if clearance == "restricted":
        return
    existing = document_store.get(doc_id)
    if existing is None:
        return
    if not DocumentClearance(document_store, clearance).permits(
        doc_id, existing.get("metadata")
    ):
        msg = (
            f"document {doc_id!r} is above this credential's clearance; "
            "nothing was written"
        )
        raise OverwriteRefusedError(msg)


def visible_row(
    document_store: DocumentStore,
    row: dict[str, Any] | None,
    *,
    clearance: Sensitivity,
) -> dict[str, Any] | None:
    """``row`` itself, or ``None`` when it is absent *or above* ``clearance``.

    The one predicate for "answer as if it were not there", shared by every
    caller that must not tell a key that a document it may not read exists. A
    chunk row is judged by the higher of its own label and its parent's.
    """
    if row is None or clearance == "restricted":
        return row
    if not DocumentClearance(document_store, clearance).permits(
        str(row["doc_id"]), row.get("metadata")
    ):
        return None
    return row


def visible_document(
    document_store: DocumentStore,
    doc_id: str,
    *,
    clearance: Sensitivity,
) -> dict[str, Any] | None:
    """The stored row for ``doc_id``, or ``None`` when absent or above ``clearance``."""
    return visible_row(document_store, document_store.get(doc_id), clearance=clearance)


def visible_node(
    document_store: DocumentStore,
    graph_store: GraphStore,
    node: dict[str, Any] | None,
    *,
    clearance: Sensitivity,
) -> dict[str, Any] | None:
    """``node`` itself, or ``None`` when absent *or* not readable at ``clearance``.

    The node twin of :func:`visible_row`, with the rule ``get_graph`` applies to
    the entity it is asked for:
    :meth:`~trellis.retrieve.precedents.PrecedentClearance.verdict_of`. It
    withholds a node whose ``data_classification`` property is above the
    clearance (read by :func:`~trellis.schemas.classification.sensitivity_of`,
    so a malformed record reads ``restricted``), a node whose ``properties`` is
    not a mapping, and a promoted precedent whose own row or source the caller
    may not read. A node with no label reads ``internal``, as an unlabelled
    document does, so a public-only caller is shown only a node carrying the
    exact public record (:func:`~trellis.schemas.classification.is_public_label`),
    as :class:`~trellis.retrieve.sensitivity.DocumentClearance` decides for a
    document.
    """
    if node is None or clearance == "restricted":
        return node
    if is_public_only(clearance) and not is_public_label(node.get("properties")):
        return None
    gate = PrecedentClearance(document_store, clearance, graph_store)
    if gate.verdict_of(str(node["node_id"]), node) is not None:
        return None
    return node


def refuse_written_label(
    doc_id: str,
    sensitivity: Sensitivity,
    *,
    clearance: Sensitivity,
) -> None:
    """Refuse writing ``sensitivity`` onto ``doc_id`` above the caller's clearance.

    A caller may not assign a label above its own clearance: that would put the
    document out of its own reach, an escalation it could not undo. The rule is
    the same for a new document and an existing one, and for ``save_memory``,
    ``evidence.ingest`` and ``classification.set`` alike, so the three cannot
    disagree. It names neither label and reads no stored row.
    """
    if not permits(clearance, sensitivity):
        msg = (
            "this credential's clearance does not cover the label requested "
            f"for document {doc_id!r}; nothing was written"
        )
        raise OverwriteRefusedError(msg)


def refuse_written_node_label(
    node_id: str,
    properties: Mapping[str, Any],
    *,
    clearance: Sensitivity,
) -> None:
    """Refuse a node's ``data_classification`` property above the writer's clearance.

    The node twin of :func:`refuse_written_label`: a node label lives only as
    the raw ``data_classification`` key in the node's property bag, and a
    writer may not set one it could not read. A bag without the key is no
    verdict. A present but malformed record reads ``restricted``, as every read
    of it does. The message names the entity and neither label.
    """
    if DATA_CLASSIFICATION_KEY not in properties:
        return
    if not permits(clearance, sensitivity_of(properties)):
        msg = (
            "this credential's clearance does not cover the label requested "
            f"for entity {node_id!r}; nothing was written"
        )
        raise OverwriteRefusedError(msg)


def targeted_document_ids(command: Command) -> list[str]:
    """The document ids ``command`` names as its target, by operation.

    An explicit map rather than a scan of ``args``: an operation that does not
    write a caller-named document row (entity, link, label, trace and the
    record verbs) names none, and a scan would read a graph node id as a
    document id. ``entity.create``'s ``document_ids`` are pointers stored
    verbatim, not writes to those documents, so they are not targets.
    """
    args: Mapping[str, Any] = command.args
    op = command.operation
    if op == Operation.EVIDENCE_INGEST:
        evidence = args.get("evidence")
        doc_id = evidence.get("doc_id") if isinstance(evidence, dict) else None
        return [doc_id] if isinstance(doc_id, str) and doc_id else []
    # ``classification.set``, ``classification.tag_regulatory``,
    # ``retention.archive`` and ``retention.restore`` are deliberately absent:
    # their handlers read the target at the caller's clearance
    # (:func:`visible_document` / :func:`visible_row`) and answer an
    # above-clearance document as not found (restore: skipped, as for an id
    # that names nothing), which a Stage-2 refusal would contradict.
    if op in (
        Operation.REDACTION_APPLY,
        Operation.PRECEDENT_DEMOTE,
        Operation.PRECEDENT_REINSTATE,
    ):
        target = args.get("target_id")
        return [target] if isinstance(target, str) and target else []
    if op == Operation.PRECEDENT_PROMOTE:
        # Only the learning path writes a row. A re-promotion keeps the stored
        # label, but it still rewrites that row's content, which a caller below
        # the label must not do. A trace-sourced promotion (the default
        # ``entity_type``) names a trace, not a document, and writes none.
        target = command.target_id
        if args.get("entity_type") == "precedent" and is_promoted_precedent_document(
            target
        ):
            return [str(target)]
    return []


class SensitivityFloor:
    """Stage-2 predicate: refuse a command aimed at a document above clearance.

    Injected into :class:`~trellis.mutate.policy_gate.DefaultPolicyGate`, which
    asks :meth:`refusal` before it evaluates any policy. Returns the refusal
    text, or ``None`` to let the command through. A store read that raises
    propagates: an outage must not read as permission.
    """

    def __init__(self, document_store: DocumentStore, clearance: Sensitivity) -> None:
        self._document_store = document_store
        self._clearance = clearance

    def refusal(self, command: Command) -> str | None:
        if self._clearance == "restricted":
            return None
        for doc_id in targeted_document_ids(command):
            try:
                refuse_above_clearance(
                    self._document_store, doc_id, clearance=self._clearance
                )
            except OverwriteRefusedError as exc:
                return exc.message
        return None


__all__ = [
    "SENSITIVITY_FLOOR_POLICY_ID",
    "SensitivityFloor",
    "refuse_above_clearance",
    "refuse_written_label",
    "refuse_written_node_label",
    "targeted_document_ids",
    "visible_document",
    "visible_node",
    "visible_row",
]
