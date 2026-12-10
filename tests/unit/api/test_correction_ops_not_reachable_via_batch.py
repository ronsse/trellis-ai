"""The correction operations are unreachable from REST ``POST /commands/batch``.

The route builds :func:`~trellis.mutate.build_curate_executor`, as MCP
``execute_mutation`` does, and its handler dict does not register
``correction.propose``, ``correction.apply_start`` or ``correction.resolve``.
All three are in ``NON_DESTRUCTIVE_OPERATIONS``, so the admin-scope check the
route runs first does not stand in front of them: the missing handler is the
only guard. Unlike ``execute_mutation``, this route carries a caller's
``target_id`` onto the command, so a fully targeted forged verdict on a real
pending proposal is what each case sends; a registered handler would accept it.

The MCP twin is ``tests/unit/mcp/test_correction_ops_not_reachable.py``.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import trellis_api.app as app_module
from tests.unit.mcp.test_correction_ops_not_reachable import (
    CORRECTION_OPERATIONS,
    _attempt,
    _correction_events,
    _seed,
)
from trellis.feedback.corrections import find_proposal
from trellis.mutate import Operation
from trellis.stores.registry import StoreRegistry
from trellis_api.routes import mutations


@pytest.fixture
def registry(tmp_path: Path) -> Iterator[StoreRegistry]:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir(parents=True, exist_ok=True)
    reg = StoreRegistry(stores_dir=stores_dir)
    app_module._registry = reg
    yield reg
    reg.close()
    app_module._registry = None


@pytest.fixture
def client(registry: StoreRegistry) -> TestClient:
    @asynccontextmanager
    async def noop_lifespan(app: FastAPI) -> Any:
        yield

    app = FastAPI(lifespan=noop_lifespan)
    app.include_router(mutations.router, prefix="/api/v1")
    return TestClient(app)


@pytest.mark.parametrize("operation", CORRECTION_OPERATIONS, ids=lambda op: op.value)
def test_batch_has_no_correction_handler(
    client: TestClient, registry: StoreRegistry, operation: Operation
) -> None:
    pid = _seed(registry)
    before = _correction_events(registry)
    target_id, args = _attempt(operation, pid)
    resp = client.post(
        "/api/v1/commands/batch",
        json={
            "commands": [
                {
                    "operation": operation.value,
                    "target_id": target_id,
                    "target_type": "correction",
                    "args": args,
                }
            ],
            "requested_by": "test:batch-bypass-attempt",
        },
    )

    assert resp.status_code == 200, resp.text
    body = resp.json()
    (result,) = body["results"]
    assert result["status"] == "failed"
    assert "no handler registered" in result["message"].lower()
    assert body["succeeded"] == 0
    assert _correction_events(registry) == before
    proposal = find_proposal(registry.operational.event_log, pid)
    assert proposal is not None
    assert proposal.status == "pending"
    assert registry.knowledge.document_store.get("doc-forged-successor") is None
