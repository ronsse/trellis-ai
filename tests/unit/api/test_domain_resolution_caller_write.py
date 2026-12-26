"""REST document writes and the ``domain_resolution`` record (#1448).

``metadata["domain_resolution"]`` says which project a document was written in,
and the demotion pass reads it under ``TRELLIS_DEMOTION_CITATION_SCOPE=
own_project``, so a caller must not plant one. Each REST door holds it to the
rule it holds ``lifecycle`` and ``evidence_ref`` to: ``POST /documents`` refuses
it whatever the value, ``POST /commands/batch`` refuses an ``evidence.ingest``
that sets it unless the stored row already holds the same record, and
``POST /evidence`` (the SDK's only document write) never stores the body's
``metadata`` at all. Real SQLite stores and the real routes.
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

import trellis_api.app as app_module
from trellis.auth import generate_api_key
from trellis.schemas.classification import LIFECYCLE_KEY
from trellis.stores.registry import StoreRegistry
from trellis_api.app import create_app

#: The key, spelled by hand rather than imported from the table under test.
KEY = "domain_resolution"
OLD = "rotation notes old: rotate the signing key, then the verifier. " * 4
NEW = "rotation notes new: rotate the verifier first, then the key. " * 4
MUTATE = ["mutate"]
SWEEP_RECORD = {
    "raw": "demo-project",
    "resolved": "demo-project",
    "how": "exact",
    "project_from": "cwd",
    "v": 1,
}
FORGED = {"raw": "nowhere", "resolved": "nowhere", "how": "exact"}


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.delenv("TRELLIS_API_KEY", raising=False)
    monkeypatch.setenv("TRELLIS_AUTH_MODE", "required")
    reg = StoreRegistry(stores_dir=tmp_path / "stores")
    app_module._registry = reg
    documents = reg.knowledge.document_store
    documents.put("doc-old", OLD, {"title": "Old"})
    documents.put("doc-captured", OLD, {"title": "Cap", KEY: SWEEP_RECORD})
    yield reg
    reg.close()
    app_module._registry = None


@pytest.fixture
def client(registry):
    return TestClient(create_app())


def _headers(registry, scopes=MUTATE):
    token, record = generate_api_key("k", scopes)
    registry.operational.api_key_store.create(record)
    return {"Authorization": f"Bearer {token}"}


def _footprint(registry, *doc_ids: str) -> dict[str, Any]:
    """Everything a write could touch: documents, vectors and events."""
    knowledge = registry.knowledge
    return {
        "documents": knowledge.document_store.count(),
        "rows": {d: knowledge.document_store.get(d) for d in doc_ids},
        "vectors": {d: knowledge.vector_store.get(d) for d in doc_ids},
        "events": registry.operational.event_log.count(),
    }


def _ingest(metadata: Any, doc_id: str) -> dict[str, Any]:
    return {
        "operation": "evidence.ingest",
        "args": {"evidence": {"doc_id": doc_id, "content": NEW, "metadata": metadata}},
    }


def _batch(client, headers, *commands: dict[str, Any]):
    return client.post(
        "/api/v1/commands/batch",
        json={"commands": list(commands), "strategy": "continue_on_error"},
        headers=headers,
    )


class TestPostDocuments:
    @pytest.mark.parametrize("value", [FORGED, SWEEP_RECORD, {}, "x", None], ids=str)
    @pytest.mark.parametrize("doc_id", ["doc-fresh", "doc-old", "doc-captured"])
    def test_any_record_is_refused_and_nothing_is_written(
        self, client, registry, value, doc_id
    ):
        ids = ("doc-fresh", "doc-old", "doc-captured")
        before = _footprint(registry, *ids)
        resp = client.post(
            "/api/v1/documents",
            json={"doc_id": doc_id, "content": NEW, "metadata": {KEY: value}},
            headers=_headers(registry),
        )
        assert resp.status_code == 422, resp.text
        detail = resp.json()["detail"]
        assert detail.startswith("metadata.domain_resolution may not be set")
        assert detail.endswith("Nothing was written")
        assert _footprint(registry, *ids) == before

    def test_a_re_put_treats_the_record_as_it_treats_a_lifecycle(
        self, client, registry
    ):
        """The precedent, pinned: a re-put replaces the bag, both keys alike.

        Neither key may be sent here, so a re-put of a row that holds them
        rebuilds its metadata without either. The record is not carried where
        the lifecycle is not.
        """
        registry.knowledge.document_store.put(
            "doc-both",
            OLD,
            {"title": "B", KEY: SWEEP_RECORD, LIFECYCLE_KEY: {"state": "current"}},
        )
        resp = client.post(
            "/api/v1/documents",
            json={"doc_id": "doc-both", "content": NEW, "metadata": {"title": "B2"}},
            headers=_headers(registry),
        )
        assert resp.status_code == 200, resp.text
        stored = registry.knowledge.document_store.get("doc-both")
        assert stored is not None
        assert (KEY in stored["metadata"]) == (LIFECYCLE_KEY in stored["metadata"])
        assert KEY not in stored["metadata"]


class TestCommandsBatch:
    @pytest.mark.parametrize("value", [FORGED, SWEEP_RECORD, None], ids=str)
    @pytest.mark.parametrize("doc_id", ["doc-fresh", "doc-old"])
    def test_a_new_record_is_refused_whole_batch(self, client, registry, value, doc_id):
        before = _footprint(registry, "doc-fresh", "doc-old", "doc-innocent")
        resp = _batch(
            client,
            _headers(registry),
            _ingest({"title": "x"}, "doc-innocent"),
            _ingest({KEY: value}, doc_id),
        )
        assert resp.status_code == 422, resp.text
        assert "metadata.domain_resolution may not be set" in resp.json()["detail"]
        assert _footprint(registry, "doc-fresh", "doc-old", "doc-innocent") == before

    def test_a_changed_record_is_refused(self, client, registry):
        before = _footprint(registry, "doc-captured")
        resp = _batch(
            client, _headers(registry), _ingest({KEY: FORGED}, "doc-captured")
        )
        assert resp.status_code == 422, resp.text
        assert _footprint(registry, "doc-captured") == before

    def test_a_round_tripped_record_is_accepted_and_kept(self, client, registry):
        resp = _batch(
            client,
            _headers(registry),
            _ingest({"title": "Cap", KEY: SWEEP_RECORD}, "doc-captured"),
        )
        assert resp.status_code == 200, resp.text
        stored = registry.knowledge.document_store.get("doc-captured")
        assert stored is not None
        assert stored["metadata"][KEY] == SWEEP_RECORD


class TestPostEvidence:
    def test_the_body_metadata_never_reaches_the_row(self, client, registry):
        """The SDK's ``ingest_evidence`` door: nothing to refuse, nothing stored."""
        resp = client.post(
            "/api/v1/evidence",
            json={
                "evidence_id": "doc-evidence",
                "evidence_type": "document",
                "source_origin": "manual",
                "content": NEW,
                "metadata": {KEY: FORGED},
            },
            headers=_headers(registry, ["ingest"]),
        )
        assert resp.status_code == 200, resp.text
        stored = registry.knowledge.document_store.get("doc-evidence")
        assert stored is not None
        assert KEY not in stored["metadata"]
