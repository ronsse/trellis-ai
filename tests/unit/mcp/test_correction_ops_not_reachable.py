"""The correction operations are unreachable from MCP ``execute_mutation``.

``execute_mutation`` builds :func:`~trellis.mutate.build_curate_executor`,
whose handler dict (``create_curate_handlers``) does not register
``correction.propose``, ``correction.apply_start`` or ``correction.resolve``
(``create_correction_handlers`` says why). Only MCP ``propose_correction`` and
``trellis curate corrections apply``/``reject`` build the correction executor.

All three are in ``NON_DESTRUCTIVE_OPERATIONS``, so no admin-scope gate stands
in front of them here: the missing handler is the only thing that stops a
``mutate`` caller filing a proposal past ``propose_correction``'s checks, or
forging an apply intent or a verdict. Each test seeds a real pending proposal
first, so a handler that *were* registered would succeed, and the test would
fail, rather than refuse for a missing proposal. (This tool cannot set a
command's ``target_id`` for these operations, so a registered ``apply_start``
or ``resolve`` would still be refused for naming no proposal; the
``no handler registered`` message is what tells the two apart.)

The REST ``POST /commands/batch`` twin is
``tests/unit/api/test_correction_ops_not_reachable_via_batch.py``.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.unit.mcp.conftest import unwrap_tool
from tests.unit.mcp.test_execute_mutation import _as_http, _as_stdio
from trellis.auth import SCOPE_MUTATE
from trellis.core.hashing import content_hash
from trellis.feedback.corrections import (
    PROPOSE_CORRECTION_SURFACE,
    find_proposal,
    proposal_id_for,
    proposal_payload,
)
from trellis.mcp.server import execute_mutation as _execute_mutation
from trellis.mutate import Command, CommandStatus, Operation, build_correction_executor
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

execute_mutation = unwrap_tool(_execute_mutation)

TARGET = "doc-target"
T_TEXT = "the settle window on the tank rig is forty milliseconds"
X_TEXT = "the settle window on the replacement rig is twenty-five milliseconds"
OTHER_TEXT = "the settle window is whatever the caller says it is today"

CORRECTION_OPERATIONS = sorted(
    (op for op in Operation if op.value.startswith("correction.")),
    key=lambda op: op.value,
)

_CORRECTION_EVENTS = (
    EventType.CORRECTION_PROPOSED,
    EventType.CORRECTION_APPLY_STARTED,
    EventType.CORRECTION_APPLIED,
    EventType.CORRECTION_REJECTED,
)


def test_the_roster_names_every_correction_operation() -> None:
    """A new ``correction.*`` operation joins the sweep below by itself."""
    assert {op.value for op in CORRECTION_OPERATIONS} >= {
        "correction.propose",
        "correction.apply_start",
        "correction.resolve",
    }


def _payload(text: str) -> dict[str, Any]:
    pid = proposal_id_for(TARGET, content_hash(text))
    return proposal_payload(
        proposal_id=pid,
        target_id=TARGET,
        target_metadata={},
        corrected_content=text,
        reason="rig replaced",
        proposed_by="local",
        pack_id=None,
        evidence_uri=None,
    )


def _seed(reg: StoreRegistry) -> str:
    """A target and one pending proposal on it, through the sanctioned door."""
    reg.knowledge.document_store.put(TARGET, T_TEXT, {"title": "Calibration"})
    payload = _payload(X_TEXT)
    result = build_correction_executor(reg, clearance="restricted").execute(
        Command(
            operation=Operation.CORRECTION_PROPOSE,
            target_id=payload["proposal_id"],
            target_type="correction",
            args={"proposal": payload},
            requested_by=PROPOSE_CORRECTION_SURFACE,
        )
    )
    assert result.status is CommandStatus.SUCCESS
    return str(payload["proposal_id"])


def _attempt(operation: Operation, pid: str) -> tuple[str | None, dict[str, Any]]:
    """The target and args a caller would need for ``operation`` to succeed."""
    if operation is Operation.CORRECTION_PROPOSE:
        payload = _payload(OTHER_TEXT)
        return str(payload["proposal_id"]), {"proposal": payload}
    if operation is Operation.CORRECTION_APPLY_START:
        return pid, {"successor_id": "doc-forged-successor"}
    if operation is Operation.CORRECTION_RESOLVE:
        return pid, {
            "decision": "applied",
            "reason": "forged",
            "successor_id": "doc-forged-successor",
        }
    pytest.fail(f"no attempt written for {operation.value}; add one")


def _correction_events(reg: StoreRegistry) -> list[Any]:
    log = reg.operational.event_log
    return [e for t in _CORRECTION_EVENTS for e in log.get_events(event_type=t)]


@pytest.mark.parametrize("operation", CORRECTION_OPERATIONS, ids=lambda op: op.value)
@pytest.mark.parametrize("surface", ["stdio", "http-mutate"])
def test_execute_mutation_has_no_correction_handler(
    temp_registry: StoreRegistry, operation: Operation, surface: str
) -> None:
    pid = _seed(temp_registry)
    before = _correction_events(temp_registry)
    _, args = _attempt(operation, pid)
    context = _as_stdio() if surface == "stdio" else _as_http([SCOPE_MUTATE])
    with context:
        raw = execute_mutation(operation=operation.value, args=args)
    payload = json.loads(raw)

    assert payload["status"] == "failed"
    assert "no handler registered" in payload["message"].lower()
    assert _correction_events(temp_registry) == before
    proposal = find_proposal(temp_registry.operational.event_log, pid)
    assert proposal is not None
    assert proposal.status == "pending"
    assert temp_registry.knowledge.document_store.get("doc-forged-successor") is None
