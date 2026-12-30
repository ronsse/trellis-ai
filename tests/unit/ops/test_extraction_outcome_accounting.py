"""Every memory-extraction pass with drafts or a raised call is accounted once.

#1438, #1439, #1440: before them a raised LLM call and a partly written batch
left no failure row, and a batch denied by policy counted as lost. A raise
anywhere else in the pass (ADR §2.7) wrote no row either; it now writes
``extractor_raised``. Here one pass of each outcome runs on its own document,
and the health counts must add up: ``lost_extractions`` +
``extraction.succeeded`` rows + ``policy_denied_extractions`` equals the
passes made. A partial pass is a success with a ``partial_extractions`` count
beside it, never a loss.
"""

from __future__ import annotations

import json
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


#: Planted in the raise's message; it must never reach a row.
_PLANTED_WORD = "Quillon-zebra-77"


class _RaisingExtractor:
    """Raises inside ``extract``, before any LLM call."""

    name = "raising-fake"
    tier = "deterministic"

    async def extract(self, raw: Any, *, source_hint: Any, context: Any) -> Any:
        msg = f"bad input shape near {_PLANTED_WORD}"
        raise ValueError(msg)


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
    run_memory_extraction(
        registry, _RaisingExtractor(), "doc-extractor-raise", "t", requested_by="test"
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

    assert passes == 8
    assert report.lost_extractions == 4
    assert len(succeeded) == 3
    assert report.policy_denied_extractions == 1
    assert (
        report.lost_extractions + len(succeeded) + report.policy_denied_extractions
        == passes
    )
    assert report.partial_extractions == 2
    assert report.lost_by_kind == {
        "entities_not_written": 2,
        "model_error": 1,
        "extractor_raised": 1,
    }
    assert set(report.lost_document_ids) == {
        "doc-fail",
        "doc-mix",
        "doc-raise",
        "doc-extractor-raise",
    }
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

    assert {o.doc_id for o in report.outcomes} == {
        "doc-fail",
        "doc-mix",
        "doc-raise",
        "doc-extractor-raise",
    }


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


def _failure_rows(registry: StoreRegistry, doc_id: str) -> list[dict[str, Any]]:
    return [
        e.payload
        for e in registry.operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        if e.payload.get("document_id") == doc_id
    ]


def test_every_pass_writes_exactly_one_failure_row_or_a_success(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A raised LLM call keeps its one ``model_error`` row; no second is added."""
    _run_every_outcome(registry, monkeypatch)

    assert [r["failure_kind"] for r in _failure_rows(registry, "doc-raise")] == [
        "model_error"
    ]
    (row,) = _failure_rows(registry, "doc-extractor-raise")
    assert row["failure_kind"] == "extractor_raised"
    assert row["error_class"] == "ValueError"
    assert row["extractor_id"] == "raising-fake"
    assert row["extractor_tier"] == "deterministic"
    assert _PLANTED_WORD not in json.dumps(row)


def test_a_raise_in_the_draft_policy_writes_extractor_raised(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.extract import draft_policy

    def boom(*args: Any, **kwargs: Any) -> Any:
        msg = f"policy bug {_PLANTED_WORD}"
        raise KeyError(msg)

    monkeypatch.setattr(draft_policy, "apply_memory_draft_policy", boom)

    assert run_memory_extraction(
        registry, _TwoDrafts(), "doc-policy-raise", "t", requested_by="t"
    ) == (0, 0)

    (row,) = _failure_rows(registry, "doc-policy-raise")
    assert (row["failure_kind"], row["error_class"]) == ("extractor_raised", "KeyError")
    assert _PLANTED_WORD not in json.dumps(row)


@pytest.mark.parametrize("wrapped", ["failure_error", "marked", "marked_context"])
def test_a_raise_already_recorded_writes_no_second_row(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch, wrapped: str
) -> None:
    """A recorded raise re-raised from a wrapper is still recorded once."""
    from trellis.extract.telemetry import (
        ExtractionFailureError,
        mark_failure_recorded,
    )

    class _Wrapper:
        async def extract(self, raw: Any, *, source_hint: Any, context: Any) -> Any:
            inner: Exception
            if wrapped == "failure_error":
                inner = ExtractionFailureError(
                    "x", failure_kind="parse_error", extractor_id="fake"
                )
            else:
                inner = ConnectionError("down")
                mark_failure_recorded(inner, "doc-wrapped")
            msg = "wrapper"
            if wrapped == "marked_context":
                # Re-raised while handling it, with no ``from``: the mark is
                # reached through ``__context__`` alone.
                try:
                    raise inner
                except ConnectionError:
                    raise RuntimeError(msg)  # noqa: B904
            raise RuntimeError(msg) from inner

    run_memory_extraction(registry, _Wrapper(), "doc-wrapped", "t", requested_by="t")

    assert _failure_rows(registry, "doc-wrapped") == []


def test_telemetry_that_raises_never_fails_the_save(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis.extract import telemetry

    def broken(*args: Any, **kwargs: Any) -> None:
        msg = "event log down"
        raise OSError(msg)

    monkeypatch.setattr(telemetry, "emit_extraction_failure", broken)

    assert run_memory_extraction(
        registry, _RaisingExtractor(), "doc-x", "t", requested_by="t"
    ) == (0, 0)
    assert _failure_rows(registry, "doc-x") == []


def test_a_repair_of_an_extractor_raise_reports_it_by_its_row(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The row's kind is the status the repair already gave a rowless raise."""
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    registry.knowledge.document_store.put("mem-r", "A note.", {})
    registry.operational.event_log.emit(
        EventType.MEMORY_STORED, source="test", entity_id="mem-r", payload={}
    )

    report = reextract_memories(
        registry,
        doc_ids=["mem-r"],
        apply=True,
        extractor_factory=lambda *a, **k: _RaisingExtractor(),
    )

    assert [(o.doc_id, o.status) for o in report.outcomes] == [
        ("mem-r", "failed_extractor_raised")
    ]
    (row,) = _failure_rows(registry, "mem-r")
    assert row["extractor_id"] == "raising-fake"


def test_a_model_error_row_that_did_not_land_leaves_the_fallback_row(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The raise is marked only once its ``model_error`` row was appended.

    The event log refuses the first ``extraction.failed`` append, the
    ``model_error`` row; the seam's ``extractor_raised`` row is then the
    pass's only record, so the raise is not left with none.
    """
    log = registry.operational.event_log
    real_emit = log.emit
    refused: list[str] = []

    def emit(event_type: Any, *args: Any, **kwargs: Any) -> Any:
        if event_type is EventType.EXTRACTION_FAILED and not refused:
            refused.append(kwargs["payload"]["failure_kind"])
            msg = "event log down"
            raise OSError(msg)
        return real_emit(event_type, *args, **kwargs)

    monkeypatch.setattr(log, "emit", emit)
    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    llm = _RaisingLLM()
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
    extractor = build_memory_extractor(registry, opt_in=True)

    run_memory_extraction(
        registry, extractor, "doc-lost-row", "a note", requested_by="t"
    )

    assert refused == ["model_error"]
    rows = _failure_rows(registry, "doc-lost-row")
    assert [(r["failure_kind"], r["error_class"]) for r in rows] == [
        ("extractor_raised", "ConnectionError")
    ]


def test_a_shared_exception_instance_does_not_hide_a_later_document(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A mark names the document it was written for, not just the exception.

    One exception instance, reused: raised by the LLM call for the first
    document (``model_error``, marked), then by an extractor outside any LLM
    call for the second, which must still get its ``extractor_raised`` row.
    """
    shared = ConnectionError("upstream unavailable")

    class _SharedRaisingLLM:
        async def generate(self, **kwargs: Any) -> LLMResponse:
            raise shared

    class _SharedRaisingExtractor:
        name = "shared-fake"
        tier = "deterministic"

        async def extract(self, raw: Any, *, source_hint: Any, context: Any) -> Any:
            raise shared

    monkeypatch.setenv(MEMORY_EXTRACTION_FLAG, "1")
    llm = _SharedRaisingLLM()
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer: llm)
    extractor = build_memory_extractor(registry, opt_in=True)

    run_memory_extraction(registry, extractor, "doc-first", "a note", requested_by="t")
    run_memory_extraction(
        registry, _SharedRaisingExtractor(), "doc-second", "t", requested_by="t"
    )

    assert [r["failure_kind"] for r in _failure_rows(registry, "doc-first")] == [
        "model_error"
    ]
    assert [r["failure_kind"] for r in _failure_rows(registry, "doc-second")] == [
        "extractor_raised"
    ]


@pytest.mark.parametrize("tier", [None, "", "quantum"])
def test_an_extractor_with_no_known_tier_is_recorded_as_llm(
    registry: StoreRegistry, tier: str | None
) -> None:
    """The row's tier falls back to ``llm`` when the extractor names none known."""

    class _Untiered(_RaisingExtractor):
        pass

    extractor = _Untiered()
    if tier is None:
        extractor.tier = None  # type: ignore[assignment]
    else:
        extractor.tier = tier

    run_memory_extraction(registry, extractor, "doc-untiered", "t", requested_by="t")

    (row,) = _failure_rows(registry, "doc-untiered")
    assert (row["failure_kind"], row["extractor_tier"]) == ("extractor_raised", "llm")


def test_emit_reports_no_append_without_an_event_log(registry: StoreRegistry) -> None:
    """``False`` with no event log, ``True`` once a row was appended."""
    from trellis.extract.telemetry import emit_extraction_failure

    fields: dict[str, Any] = {
        "extractor_id": "fake",
        "extractor_tier": "llm",
        "failure_kind": "extractor_raised",
        "error_class": "ValueError",
        "error_excerpt": "fixed text",
        "document_id": "doc-emit",
    }
    assert emit_extraction_failure(event_log=None, **fields) is False
    assert _failure_rows(registry, "doc-emit") == []
    assert (
        emit_extraction_failure(event_log=registry.operational.event_log, **fields)
        is True
    )
    assert len(_failure_rows(registry, "doc-emit")) == 1
