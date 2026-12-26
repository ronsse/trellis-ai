"""Document ids a caller may not name because a worker's bookkeeping reads them.

The trace-embed worker decides a trace is already embedded by asking the vector
store whether a row exists at ``trace-summary:<trace_id>``. A caller who could
file a document at that id, with embed-on-ingest on, would get a vector row
there and the worker would skip the real trace for good. The prefix is
therefore the worker's alone, and every write door refuses it.

The session-capture sweep's ``capture:`` namespace is reserved the same way,
for another reason (#1448): ``trellis worker backfill-project-records`` selects
rows by that prefix and joins each to a transcript by its
``metadata["session_id"]``, then writes the project that session ran in onto
the row, and demotion reads that record. A caller who could file a row there,
or rewrite one, could have a chosen session's project stamped onto its own
text. A caller may therefore neither create nor rewrite a row under the prefix;
the one write it may make there is a change to the row's ``lifecycle`` alone
(see :func:`~trellis.mutate.handlers.evidence_handler.capture_write_refusal`).

This module imports nothing from the package, so ``mutate``, the CLI, the API
and the worker can all import it without a cycle (``trellis_workers`` imports
``trellis.mutate``, so ``mutate`` cannot import ``trellis_workers``).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: The id namespace of a trace's rendered summary, document row and vector row
#: alike. Exact and case-sensitive, as the worker builds it: ``trace-summary``
#: without the colon, ``Trace-Summary:x`` and ``my-trace-summary:x`` are
#: ordinary ids.
TRACE_SUMMARY_DOC_ID_PREFIX = "trace-summary:"

#: ``ValidationError.code`` of a caller-chosen document id under the prefix,
#: shared by every surface that refuses one so they cannot disagree. Distinct
#: from ``RESERVED_DOCUMENT_ID_CODE`` so a caller can tell which namespace it hit.
RESERVED_TRACE_SUMMARY_ID_CODE = "reserved_trace_summary_id"


#: The session-capture sweep's id namespace: ``capture:<source_system>:<hash>``.
#: Exact and case-sensitive, like :data:`TRACE_SUMMARY_DOC_ID_PREFIX`.
CAPTURE_DOC_ID_PREFIX = "capture:"

#: ``ValidationError.code`` of a caller write refused under
#: :data:`CAPTURE_DOC_ID_PREFIX`, shared by every surface that refuses one.
RESERVED_CAPTURE_ID_CODE = "reserved_capture_id"

#: ``metadata.source_path`` of every row the sweep writes is
#: ``session/<session_id>#<index>`` (``SyncRecord.source_key``, stored by
#: ``sync_records``), unchanged since the sweep's first version (#273).
_SWEEP_SOURCE_PATH = re.compile(r"session/(?P<session>.+)#\d+")


def is_trace_summary_doc_id(doc_id: object) -> bool:
    """Whether ``doc_id`` is under the trace-summary prefix.

    Reads the id and nothing else, as ``is_promoted_precedent_document`` does:
    metadata is a caller's to write.
    """
    return isinstance(doc_id, str) and doc_id.startswith(TRACE_SUMMARY_DOC_ID_PREFIX)


def reserved_trace_summary_id_message(field: str, doc_id: str) -> str:
    """The refusal text for a caller-chosen ``doc_id`` under the prefix.

    ``field`` names where the caller supplied it (``evidence.doc_id``,
    ``evidence_id``).
    """
    return (
        f"{field} {doc_id!r} starts with {TRACE_SUMMARY_DOC_ID_PREFIX!r}, "
        "which belongs to the trace embed worker: a row at that id makes the "
        "trace it names look already embedded, so its real summary would "
        "never be written"
    )


def is_capture_doc_id(doc_id: object) -> bool:
    """Whether ``doc_id`` is under the session-capture prefix (chunks included)."""
    return isinstance(doc_id, str) and doc_id.startswith(CAPTURE_DOC_ID_PREFIX)


def reserved_capture_id_message(field: str, doc_id: str) -> str:
    """The refusal text for a caller write under the capture prefix.

    The same words whether or not a row exists at ``doc_id``, so the refusal
    is no existence oracle.
    """
    shown = doc_id[:120]
    return (
        f"{field} {shown!r} starts with {CAPTURE_DOC_ID_PREFIX!r}, which belongs "
        "to the session-capture sweep: a caller may not create or rewrite a row "
        "there, because the project-record backfill trusts its session_id. The "
        "one write accepted is a change to the row's lifecycle alone (MCP "
        "save_memory(supersedes=...), or the documented undo of a stamp), with "
        "the stored content and every other metadata key sent back unchanged. "
        "Nothing was written"
    )


def is_sweep_shaped_capture(doc_id: object, metadata: Mapping[str, Any]) -> bool:
    """Whether a ``capture:`` parent row carries the marks every sweep write leaves.

    The sweep writes ``metadata.source_system`` equal to the id's own source
    segment and ``metadata.source_path`` as ``session/<session_id>#<index>``,
    naming the row's own ``session_id``; both have been written on every
    capture since the sweep's first version, and every later writer of a
    capture row (supersession stamps, archive and restore, noise tags, label
    writes, the backfill) keeps them.

    **This is not proof of authorship.** Every key here was writable through a
    caller door before #1448 reserved the namespace, so a row planted earlier
    by a caller who copied the shape passes. What it does catch is the plain
    plant and a caller re-put that changed ``session_id`` without rewriting
    ``source_path`` to match. After #1448 no caller door can create or rewrite
    a capture row's metadata, so a row that fails this was written before it.
    """
    if not isinstance(doc_id, str) or not is_capture_doc_id(doc_id):
        return False
    # ``capture:<source>:<hash>``: the source is a free string and may itself
    # hold a colon, the hash cannot, so split on the last one.
    source = doc_id[len(CAPTURE_DOC_ID_PREFIX) :].rpartition(":")[0]
    session_id = metadata.get("session_id")
    source_path = metadata.get("source_path")
    if not source or not isinstance(session_id, str) or not session_id:
        return False
    if metadata.get("source_system") != source or not isinstance(source_path, str):
        return False
    match = _SWEEP_SOURCE_PATH.fullmatch(source_path)
    return match is not None and match.group("session") == session_id


__all__ = [
    "CAPTURE_DOC_ID_PREFIX",
    "RESERVED_CAPTURE_ID_CODE",
    "RESERVED_TRACE_SUMMARY_ID_CODE",
    "TRACE_SUMMARY_DOC_ID_PREFIX",
    "is_capture_doc_id",
    "is_sweep_shaped_capture",
    "is_trace_summary_doc_id",
    "reserved_capture_id_message",
    "reserved_trace_summary_id_message",
]
