"""REST doors and the ``capture:`` namespace (#1448).

``trellis worker backfill-project-records`` selects rows by the ``capture:``
prefix and joins each to a transcript by its ``metadata.session_id``. A caller
that could file a row there, or rewrite one, naming another session's id would
have that session's project stamped onto its own text by the next ``--apply``.
Each REST document door is driven with both variants, then the backfill runs:
the write is refused, nothing is stored, and no record lands on any row the
caller touched. Real SQLite stores and the real routes.

Defective subject: drop the ``capture_write_refusal`` call in
``EvidenceIngestHandler.handle`` and every refusal below stores the row, after
which the backfill stamps the victim's project on it.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import trellis_api.app as app_module
from tests.capture_namespace import (
    OWN_SESSION,
    PLANTED_ID,
    VICTIM_SESSION,
    run_backfill,
    sweep_capture,
    write_both_sessions,
)
from trellis.auth import generate_api_key
from trellis.ops.domain_resolution import clear_domain_vocabulary_cache
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis_api.app import create_app
from trellis_workers.session_capture import backfill

KEY = "domain_resolution"
TEXT = "caller text filed in the sweep's namespace " * 5


@pytest.fixture
def registry(tmp_path, monkeypatch):
    clear_domain_vocabulary_cache()
    monkeypatch.delenv("TRELLIS_API_KEY", raising=False)
    monkeypatch.setenv("TRELLIS_AUTH_MODE", "required")
    # CI's tmp_path sits under a temp directory, which the sweep never reads.
    monkeypatch.setattr(backfill, "is_ephemeral_project", lambda _p, _r: False)
    reg = StoreRegistry(stores_dir=tmp_path / "stores")
    app_module._registry = reg
    yield reg
    reg.close()
    app_module._registry = None
    clear_domain_vocabulary_cache()


@pytest.fixture
def client(registry):
    return TestClient(create_app())


def _headers(registry, scopes=("read", "mutate", "ingest")):
    token, record = generate_api_key("k", list(scopes))
    registry.operational.api_key_store.create(record)
    return {"Authorization": f"Bearer {token}"}


def _post(client, headers, door: str, doc_id: str, metadata: dict[str, Any]):
    if door == "documents":
        return client.post(
            "/api/v1/documents",
            json={"doc_id": doc_id, "content": TEXT, "metadata": metadata},
            headers=headers,
        )
    if door == "evidence":
        return client.post(
            "/api/v1/evidence",
            json={
                "evidence_id": doc_id,
                "evidence_type": "document",
                "source_origin": "manual",
                "content": TEXT,
                "metadata": metadata,
            },
            headers=headers,
        )
    assert door == "batch"
    return client.post(
        "/api/v1/commands/batch",
        json={
            "commands": [
                {
                    "operation": "evidence.ingest",
                    "args": {
                        "evidence": {
                            "doc_id": doc_id,
                            "content": TEXT,
                            "metadata": metadata,
                        }
                    },
                }
            ],
            "strategy": "continue_on_error",
        },
        headers=headers,
    )


def _refused(response) -> bool:
    """Whether the door refused the write, with the capture refusal's words."""
    if response.status_code != 200:
        return "session-capture sweep" in response.text
    body = response.json()
    results = body.get("results") or []
    return bool(results) and all(
        r.get("status") in {"rejected", "failed"}
        and "session-capture sweep" in (r.get("message") or "")
        for r in results
    )


DOORS = ["documents", "batch", "evidence"]


@pytest.mark.parametrize("door", DOORS)
def test_a_caller_cannot_create_a_row_in_the_capture_namespace(
    registry: StoreRegistry, client, tmp_path, door: str
) -> None:
    root = write_both_sessions(tmp_path)

    response = _post(
        client,
        _headers(registry),
        door,
        PLANTED_ID,
        {"title": "mine", "session_id": VICTIM_SESSION},
    )
    report = run_backfill(registry, root)

    assert _refused(response), response.text
    assert registry.knowledge.document_store.get(PLANTED_ID) is None
    assert registry.knowledge.vector_store.get(PLANTED_ID) is None
    assert report.captures_scanned == 0
    assert report.outcomes["written"] == 0
    # A refusal may record its own rejection, never a stored document.
    assert (
        registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED, entity_id=PLANTED_ID
        )
        == []
    )


@pytest.mark.parametrize("door", DOORS)
def test_a_caller_cannot_re_point_a_sweep_capture_at_another_session(
    registry: StoreRegistry, client, tmp_path, door: str
) -> None:
    root = write_both_sessions(tmp_path)
    doc_id = sweep_capture(registry)
    before = registry.knowledge.document_store.get(doc_id)
    assert before is not None
    stolen = {**before["metadata"], "session_id": VICTIM_SESSION}

    response = _post(client, _headers(registry), door, doc_id, stolen)

    assert _refused(response), response.text
    assert registry.knowledge.document_store.get(doc_id) == before
    report = run_backfill(registry, root)
    record = registry.knowledge.document_store.get(doc_id)["metadata"][KEY]
    # The record the backfill wrote is the capture's own session's.
    assert report.outcomes["written"] == 1
    assert record["raw"] == "gadget-app"
    assert before["metadata"]["session_id"] == OWN_SESSION


def test_the_documented_undo_of_a_stamp_still_works_on_a_capture(
    registry: StoreRegistry, client
) -> None:
    """Read the bag, set ``lifecycle`` current, send it back through the batch."""
    doc_id = sweep_capture(registry)
    store = registry.knowledge.document_store
    row = store.get(doc_id)
    stamped = {
        **row["metadata"],
        "lifecycle": {"state": "superseded", "superseded_by": "doc-next"},
    }
    store.put(doc_id, row["content"], stamped, preserve_updated_at=True)
    headers = _headers(registry)
    read = client.get(f"/api/v1/documents/{doc_id}", headers=headers)
    bag = dict(read.json()["document"]["metadata"])
    bag["lifecycle"] = {"state": "current"}

    response = client.post(
        "/api/v1/commands/batch",
        json={
            "commands": [
                {
                    "operation": "evidence.ingest",
                    "args": {
                        "evidence": {
                            "doc_id": doc_id,
                            "content": row["content"],
                            "metadata": bag,
                            "preserve_updated_at": True,
                        }
                    },
                }
            ]
        },
        headers=headers,
    )

    assert response.status_code == 200, response.text
    assert response.json()["results"][0]["status"] == "success", response.text
    after = store.get(doc_id)
    assert after["metadata"]["lifecycle"]["state"] == "current"
    assert {k: v for k, v in after["metadata"].items() if k != "lifecycle"} == {
        k: v for k, v in row["metadata"].items() if k != "lifecycle"
    }
