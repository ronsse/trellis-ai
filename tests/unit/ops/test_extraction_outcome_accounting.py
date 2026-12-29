"""Every memory-extraction pass with drafts or a raised call is accounted once.

#1438, #1439, #1440: before them a raised LLM call and a partly written batch
left no failure row, and a batch denied by policy counted as lost. Here one
pass of each outcome runs on its own document, and the health counts must add
up: ``lost_extractions`` + ``extraction.succeeded`` rows +
``policy_denied_extractions`` equals the passes made. A partial pass is a
success with a ``partial_extractions`` count beside it, never a loss.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from trellis import mutate
from trellis.extract.memory_ingest_hook import (
    MEMORY_EXTRACTION_FLAG,
    build_memory_extractor,
    run_memory_extraction,
)
from trellis.extract.memory_reextract import reextract_memories
from trellis.extract.telemetry import reset_extraction_failure_state
from trellis.llm.types import LLMResponse
from trellis.mutate.commands import CommandStatus
from trellis.ops.memory_extraction_health import summarize_memory_extraction
from trellis.schemas.extraction import (
    EntityDraft,
    ExtractionProvenance,
    ExtractionResult,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

_OK = SimpleNamespace(status=CommandStatus.SUCCESS, reason=None)
_FAIL = SimpleNamespace(status=CommandStatus.FAILED, reason=None)
_DENY = SimpleNamespace(status=CommandStatus.REJECTED, reason="policy_violation")

#: Document id -> the per-command outcomes its two-draft batch gets.
_BATCHES: dict[str, list[SimpleNamespace]] = {
    "doc-ok": [_OK, _OK],
    "doc-part": [_OK, _FAIL],
    "doc-part-denied": [_OK, _DENY],
    "doc-fail": [_FAIL, _FAIL],
    "doc-deny": [_DENY, _DENY],
    "doc-mix": [_DENY, _FAIL],
}


class _ScriptedExecutor:
    def __init__(self, outcomes: list[SimpleNamespace]) -> None:
        self._outcomes = outcomes

    def execute_batch(self, batch: Any) -> list[Any]:
        return [
            SimpleNamespace(
                operation=command.operation,
                status=outcome.status,
                created_id=f"ent-{i}"
                if outcome.status is CommandStatus.SUCCESS
                else None,
                metadata={"rejection_reason": outcome.reason} if outcome.reason else {},
            )
            for i, (command, outcome) in enumerate(
                zip(batch.commands, self._outcomes, strict=True)
            )
        ]


class _TwoDrafts:
    async def extract(self, raw: Any, *, source_hint: Any, context: Any) -> Any:
        return ExtractionResult(
            entities=[
                EntityDraft(entity_type="Device", name="Quillon Gasket"),
                EntityDraft(entity_type="Device", name="Brisket Valve"),
            ],
            edges=[],
            extractor_used="fake",
            tier="deterministic",
            provenance=ExtractionProvenance(extractor_name="fake"),
        )


class _RaisingLLM:
    async def generate(self, **kwargs: Any) -> LLMResponse:
        msg = "upstream unavailable"
        raise ConnectionError(msg)


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    return StoreRegistry(stores_dir=stores)


@pytest.fixture(autouse=True)
def _unsampled(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    reset_extraction_failure_state()
    yield
    reset_extraction_failure_state()


def _run_every_outcome(registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch) -> int:
    """One pass per scripted batch plus one raised call; returns the passes."""
    passes = 0
    for doc_id, outcomes in _BATCHES.items():
        with monkeypatch.context() as patch:
            patch.setattr(
                mutate,
                "build_curate_executor",
                lambda *a, _o=outcomes, **k: _ScriptedExecutor(_o),
            )
            run_memory_extraction(
                registry, _TwoDrafts(), doc_id, "text", requested_by="test"
            )
        passes += 1
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    llm = _RaisingLLM()
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
    extractor = build_memory_extractor(registry, opt_in=True)
    run_memory_extraction(
        registry, extractor, "doc-raise", "a note", requested_by="test"
    )
    return passes + 1


def test_lost_plus_succeeded_plus_denied_equals_passes(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    passes = _run_every_outcome(registry, monkeypatch)
    log = registry.operational.event_log

    report = summarize_memory_extraction(log, days=7)
    succeeded = log.get_events(event_type=EventType.EXTRACTION_SUCCEEDED)

    assert passes == 7
    assert report.lost_extractions == 3
    assert len(succeeded) == 3
    assert report.policy_denied_extractions == 1
    assert (
        report.lost_extractions + len(succeeded) + report.policy_denied_extractions
        == passes
    )
    assert report.partial_extractions == 2
    assert report.lost_by_kind == {"entities_not_written": 2, "model_error": 1}
    assert set(report.lost_document_ids) == {"doc-fail", "doc-mix", "doc-raise"}
    assert {e.payload["document_id"] for e in succeeded} == {
        "doc-ok",
        "doc-part",
        "doc-part-denied",
    }


def test_the_repair_selects_only_the_lost(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``reextract-memories --lost`` never picks a denial or a partial pass."""
    _run_every_outcome(registry, monkeypatch)

    report = reextract_memories(registry, lost=True)

    assert {o.doc_id for o in report.outcomes} == {"doc-fail", "doc-mix", "doc-raise"}


def test_a_repair_the_policy_denies_reports_the_denial(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Named explicitly, the denied repair says why, not ``failed_no_drafts``."""
    import json

    from trellis.mutate.policy_source import POLICY_FILENAME
    from trellis.schemas.enums import Enforcement, PolicyType
    from trellis.schemas.policy import Policy, PolicyRule, PolicyScope

    class _MintingLLM:
        async def generate(self, **kwargs: Any) -> LLMResponse:
            return LLMResponse(
                content=(
                    '{"entities": [{"entity_id": null, "entity_type": "concept", '
                    '"name": "Quillon Gasket", "confidence": 0.9}], "edges": []}'
                ),
                model="fake-model",
            )

    policy = Policy(
        policy_type=PolicyType.MUTATION,
        scope=PolicyScope(level="global"),
        rules=[PolicyRule(operation="entity.create", action="deny")],
        enforcement=Enforcement.ENFORCE,
    )
    (registry.stores_dir / POLICY_FILENAME).write_text(
        json.dumps({"policies": [policy.model_dump(mode="json")]})
    )
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    llm = _MintingLLM()
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
    registry.knowledge.document_store.put("mem-a", "The Quillon Gasket.", {})
    registry.operational.event_log.emit(
        EventType.MEMORY_STORED, source="test", entity_id="mem-a", payload={}
    )

    report = reextract_memories(registry, doc_ids=["mem-a"], apply=True)

    assert [(o.doc_id, o.status) for o in report.outcomes] == [
        ("mem-a", "failed_policy_violation")
    ]


def test_a_partial_pass_is_not_lost_even_without_its_success_row(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The kind itself is exempt; it does not lean on the success row clearing it.

    Here the success row's emit fails (it is advisory), so only the partial
    row lands. The memory still has entities, so it is not lost and the
    repair does not pick it.
    """
    log = registry.operational.event_log
    real_emit = log.emit

    def _emit(event_type: Any, *args: Any, **kwargs: Any) -> Any:
        if event_type is EventType.EXTRACTION_SUCCEEDED:
            msg = "event log down"
            raise OSError(msg)
        return real_emit(event_type, *args, **kwargs)

    monkeypatch.setattr(log, "emit", _emit)
    monkeypatch.setattr(
        mutate,
        "build_curate_executor",
        lambda *a, **k: _ScriptedExecutor(_BATCHES["doc-part"]),
    )

    run_memory_extraction(registry, _TwoDrafts(), "doc-part", "text", requested_by="t")

    report = summarize_memory_extraction(log, days=7)
    assert log.get_events(event_type=EventType.EXTRACTION_SUCCEEDED) == []
    assert report.partial_extractions == 1
    assert report.lost_extractions == 0
    assert reextract_memories(registry, lost=True).outcomes == []
