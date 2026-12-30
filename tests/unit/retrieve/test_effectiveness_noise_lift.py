"""A lifted noise demotion is not re-demoted on the evidence it overrode (#1456).

The demotion gate ignores, for an item, every unhelpful citation dated at or
before that item's latest ``CONTENT_TAGS_NOISE_LIFTED`` event; citations after
the lift count as any other.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest

import trellis.retrieve.effectiveness as eff_mod
from trellis.classify.demotion_gate import (
    CITATION_SCOPE_ENV,
    REFUSED_PREDATE_NOISE_LIFT,
)
from trellis.classify.feedback import apply_noise_tags
from trellis.core.pack_holdout import HOLDOUT_KEY
from trellis.feedback.models import PackFeedback
from trellis.feedback.recording import (
    reconcile_feedback_log_to_event_log,
    record_feedback,
)
from trellis.ingest_corpus.models import chunk_doc_id
from trellis.mutate import build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.effectiveness import (
    analyze_effectiveness,
    read_noise_lifts,
    run_effectiveness_feedback,
)
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.registry import StoreRegistry


@pytest.fixture(autouse=True)
def _no_scope_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CITATION_SCOPE_ENV, raising=False)


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    return StoreRegistry(stores_dir=stores)


def _put(reg: StoreRegistry, doc_id: str, meta: dict[str, Any] | None = None) -> None:
    metadata = meta or {"content_tags": {"signal_quality": "standard"}}
    reg.knowledge.document_store.put(doc_id, f"content of {doc_id}", metadata)


def _quality(reg: StoreRegistry, doc_id: str) -> Any:
    row = reg.knowledge.document_store.get(doc_id)
    assert row is not None
    return (row["metadata"].get("content_tags") or {}).get("signal_quality")


def _cite(
    reg: StoreRegistry,
    pack_id: str,
    items: list[str],
    unhelpful: list[str],
    *,
    pack_extra: dict[str, Any] | None = None,
) -> None:
    log = reg.operational.event_log
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={"injected_item_ids": items, **(pack_extra or {})},
    )
    log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={"pack_id": pack_id, "success": False, "unhelpful_item_ids": unhelpful},
    )


def _lift(reg: StoreRegistry, doc_id: str) -> None:
    result = build_curate_executor(reg, clearance="restricted").execute(
        Command(
            operation=Operation.CONTENT_TAGS_LIFT_NOISE,
            args={"doc_id": doc_id, "reason": "operator reviewed"},
            requested_by="test",
        )
    )
    assert result.status is CommandStatus.SUCCESS, result.message


def _run(reg: StoreRegistry) -> Any:
    return run_effectiveness_feedback(
        reg.operational.event_log,
        reg.knowledge.document_store,
        days=30,
        min_appearances=2,
        vector_store=reg.knowledge.vector_store,
    )


def _decision(report: Any, item_id: str) -> Any:
    screen = report.demotion_screen
    assert screen is not None
    (decision,) = [d for d in screen.decisions if d.item_id == item_id]
    return decision


def test_the_next_run_does_not_redemote_on_the_same_evidence(
    registry: StoreRegistry,
) -> None:
    """The reviewer's repro: demote, lift, run again on the same citations."""
    _put(registry, "item-n")
    for i in range(5):
        _cite(registry, f"p{i}", ["item-n"], ["item-n"])
    first = _run(registry)
    assert first.noise_tags_written == 1
    assert _quality(registry, "item-n") == "noise"
    _lift(registry, "item-n")

    second = _run(registry)
    assert _quality(registry, "item-n") == "standard"
    assert second.noise_tags_written == 0
    assert second.noise_lifts_read == 1
    assert second.demotion_screen is not None
    assert second.demotion_screen.refused_by_reason == {REFUSED_PREDATE_NOISE_LIFT: 1}
    decision = _decision(second, "item-n")
    assert decision.unhelpful_count == 5
    assert decision.unhelpful_predate_noise_lift == 5
    assert decision.unhelpful_counted == 0
    comparison = second.demotion_screen.scope_comparison
    assert comparison.unhelpful_predate_noise_lift == 5
    assert comparison.demoted_under_all == comparison.demoted_under_own_project == []


def test_new_evidence_after_the_lift_demotes_again(registry: StoreRegistry) -> None:
    _put(registry, "item-n")
    for i in range(5):
        _cite(registry, f"p{i}", ["item-n"], ["item-n"])
    _run(registry)
    _lift(registry, "item-n")
    _cite(registry, "after-0", ["item-n"], ["item-n"])
    one_after = _run(registry)
    assert _quality(registry, "item-n") == "standard"
    # One post-lift citation is below the floor of two; with the pre-lift ones
    # counted the item would be admitted, so the refusal names the lift.
    assert _decision(one_after, "item-n").reason == REFUSED_PREDATE_NOISE_LIFT
    _cite(registry, "after-1", ["item-n"], ["item-n"])
    two_after = _run(registry)
    decision = _decision(two_after, "item-n")
    assert decision.admitted
    assert decision.unhelpful_counted == 2
    assert decision.unhelpful_predate_noise_lift == 5
    assert _quality(registry, "item-n") == "noise"


def test_a_chunk_lift_cuts_that_chunk_and_a_parent_lift_its_listed_chunks(
    registry: StoreRegistry,
) -> None:
    parent = "doc-p"
    chunks = [chunk_doc_id(parent, i) for i in range(2)]
    _put(registry, parent, {"chunk_count": 2})
    for chunk in chunks:
        _put(registry, chunk, {"parent_doc_id": parent})
    served = [parent, *chunks]
    for i in range(5):
        _cite(registry, f"p{i}", served, served)
    _run(registry)
    assert [_quality(registry, i) for i in served] == ["noise"] * 3

    _lift(registry, chunks[0])
    after_chunk = _run(registry)
    assert [_decision(after_chunk, i).admitted for i in served] == [True, False, True]
    assert _quality(registry, chunks[0]) == "standard"

    # The parent and its one still-noise chunk; chunk 0 is already lifted and
    # so is not listed, but its own earlier lift still cuts its citations.
    _lift(registry, parent)
    after_parent = _run(registry)
    assert [_decision(after_parent, i).admitted for i in served] == [False] * 3
    assert [_quality(registry, i) for i in served] == ["standard"] * 3


def test_a_lift_that_failed_part_way_cuts_only_what_it_lifted(
    registry: StoreRegistry,
) -> None:
    log = registry.operational.event_log
    for i in range(3):
        _cite(registry, f"p{i}", ["doc-p", "doc-p#chunk-0"], ["doc-p", "doc-p#chunk-0"])
    log.emit(
        EventType.CONTENT_TAGS_NOISE_LIFTED,
        source="test",
        entity_id="cmd-1",
        entity_type="content_tags_lift",
        payload={
            "doc_id": "doc-p",
            "doc_lifted": False,
            "lifted_chunk_ids": [],
            "unfinished_ids": ["doc-p", "doc-p#chunk-0"],
            "error": "RuntimeError",
        },
    )
    assert read_noise_lifts(log, since=_epoch()).lifted_at == {}


def _epoch() -> Any:
    from datetime import UTC, datetime

    return datetime(2000, 1, 1, tzinfo=UTC)


def test_a_truncated_lift_read_is_reported(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    log = registry.operational.event_log
    for i in range(3):
        log.emit(
            EventType.CONTENT_TAGS_NOISE_LIFTED,
            source="test",
            entity_id=f"cmd-{i}",
            entity_type="content_tags_lift",
            payload={"doc_id": f"doc-{i}", "doc_lifted": True, "lifted_chunk_ids": []},
        )
    capped = read_noise_lifts(log, since=_epoch(), limit=2)
    assert capped.truncated is True
    assert capped.covered_since
    # Newest-first: the oldest lift is the one the cap drops.
    assert sorted(capped.lifted_at) == ["doc-1", "doc-2"]
    whole = read_noise_lifts(log, since=_epoch())
    assert whole.truncated is False
    assert sorted(whole.lifted_at) == ["doc-0", "doc-1", "doc-2"]

    monkeypatch.setattr(eff_mod, "NOISE_LIFT_SCAN_LIMIT", 2)
    report = analyze_effectiveness(log, days=30)
    assert report.noise_lift_scan_truncated is True
    assert report.noise_lift_scan_covered_since == capped.covered_since
    assert report.noise_lifts_read == 2


def test_held_out_packs_stay_dropped_with_a_lift_present(
    registry: StoreRegistry,
) -> None:
    """A held-out pack's citations count neither before nor after a lift."""
    _put(registry, "item-n")
    for i in range(5):
        _cite(registry, f"p{i}", ["item-n"], ["item-n"])
    _run(registry)
    _lift(registry, "item-n")
    for i in range(3):
        _cite(registry, f"h{i}", ["item-n"], ["item-n"], pack_extra={HOLDOUT_KEY: True})
    report = _run(registry)
    decision = _decision(report, "item-n")
    assert decision.unhelpful_count == 5
    assert not decision.admitted
    assert _quality(registry, "item-n") == "standard"


def test_apply_noise_tags_alone_is_unaffected_by_a_lift(
    registry: StoreRegistry,
) -> None:
    """The writer stays dumb: a deliberate manual demotion after a lift lands."""
    _put(registry, "item-n", {"content_tags": {"signal_quality": "noise"}})
    _lift(registry, "item-n")
    result = apply_noise_tags(
        ["item-n"], registry.knowledge.document_store, registry.knowledge.vector_store
    )
    assert result.updated == 1
    assert _quality(registry, "item-n") == "noise"


def test_the_latest_of_two_lifts_is_the_cut_off(registry: StoreRegistry) -> None:
    _put(registry, "item-n")
    for i in range(5):
        _cite(registry, f"p{i}", ["item-n"], ["item-n"])
    _run(registry)
    _lift(registry, "item-n")
    for i in range(2):
        _cite(registry, f"q{i}", ["item-n"], ["item-n"])
    assert _decision(_run(registry), "item-n").admitted
    _lift(registry, "item-n")
    again = _decision(_run(registry), "item-n")
    assert not again.admitted
    assert again.unhelpful_predate_noise_lift == 7
    assert _quality(registry, "item-n") == "standard"


def test_own_project_does_not_discount_a_foreign_pre_lift_citation_twice(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CITATION_SCOPE_ENV, "own_project")

    def record(project: str) -> dict[str, Any]:
        return {"raw": project, "resolved": project, "how": "exact"}

    _put(
        registry,
        "item-n",
        {
            "content_tags": {"signal_quality": "standard"},
            "domain_resolution": record("alpha"),
        },
    )
    for i in range(3):
        for project in ("alpha", "beta"):
            _cite(
                registry,
                f"{project}-{i}",
                ["item-n"],
                ["item-n"],
                pack_extra={"domain_resolution": record(project)},
            )
    assert _decision(_run(registry), "item-n").admitted
    _lift(registry, "item-n")
    for i in range(2):
        _cite(
            registry,
            f"after-{i}",
            ["item-n"],
            ["item-n"],
            pack_extra={"domain_resolution": record("alpha")},
        )
    decision = _decision(_run(registry), "item-n")
    assert decision.unhelpful_count == 8
    assert decision.unhelpful_foreign_project == 3
    assert decision.unhelpful_predate_noise_lift == 6
    assert decision.unhelpful_counted == 2
    assert decision.admitted


def test_pre_lift_feedback_replayed_after_the_lift_still_predates_it(
    registry: StoreRegistry, tmp_path: Path
) -> None:
    """``reconcile-feedback`` re-emits with ``occurred_at`` = now; the row's own
    ``timestamp_utc`` keeps a pre-lift grade pre-lift."""
    log = registry.operational.event_log
    fb_dir = tmp_path / "feedback"
    _put(registry, "item-n")
    for i in range(7):
        pack_id = f"p{i}"
        log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={"injected_item_ids": ["item-n"]},
        )
        signal = PackFeedback.from_agent_signal(
            run_id=f"run-{i}",
            rating=0.2,
            unhelpful_item_ids=["item-n"],
            pack_id=pack_id,
        )
        # Packs 5 and 6: the emit "failed" at record time (JSONL only).
        record_feedback(
            signal,
            log_dir=fb_dir,
            event_log=log if i < 5 else None,
            pack_id=pack_id,
            entity_id=pack_id,
            entity_type="pack",
        )
    first = _run(registry)
    assert _quality(registry, "item-n") == "noise", first.demotion_screen
    _lift(registry, "item-n")

    replay = reconcile_feedback_log_to_event_log(fb_dir, log)
    assert replay.emitted == 2

    after = _run(registry)
    decision = _decision(after, "item-n")
    assert decision.unhelpful_count == 7
    assert decision.unhelpful_predate_noise_lift == 7
    assert decision.reason == REFUSED_PREDATE_NOISE_LIFT
    assert _quality(registry, "item-n") == "standard"


def _feedback_event(occurred_at: datetime, stamp: Any) -> Event:
    payload: dict[str, Any] = {"pack_id": "p"}
    if stamp is not None:
        payload["timestamp_utc"] = stamp
    return Event(
        event_type=EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id="p",
        entity_type="pack",
        payload=payload,
        occurred_at=occurred_at,
    )


@pytest.mark.parametrize(
    ("stamp", "expected_offset_hours"),
    [
        (None, 0),  # no stamp: occurred_at
        ("not a time", 0),  # unparseable: occurred_at
        (7, 0),  # not a string: occurred_at
        ("", 0),
        ("-2h", -2),  # earlier stamp wins
        ("+2h", 0),  # a later stamp never moves the date later
        ("naive-2h", -2),  # a naive stamp reads as UTC
    ],
)
def test_a_citation_is_dated_by_the_earlier_of_event_and_payload_stamp(
    stamp: Any, expected_offset_hours: int
) -> None:
    occurred = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)
    if isinstance(stamp, str) and stamp.endswith("2h") and stamp[0] in "+-":
        hours = 2 if stamp[0] == "+" else -2
        stamp = (occurred + timedelta(hours=hours)).isoformat()
    elif stamp == "naive-2h":
        stamp = (occurred - timedelta(hours=2)).replace(tzinfo=None).isoformat()
    dated = eff_mod._citation_time(_feedback_event(occurred, stamp))
    assert dated == occurred + timedelta(hours=expected_offset_hours)
    assert dated.tzinfo is not None


def test_a_pack_re_grade_after_the_lift_does_not_re_date_its_citation(
    registry: StoreRegistry,
) -> None:
    """Only an event that carries unhelpful ids dates a pack's citations."""
    log = registry.operational.event_log
    _put(registry, "item-n")
    for i in range(5):
        _cite(registry, f"p{i}", ["item-n"], ["item-n"])
    _run(registry)
    _lift(registry, "item-n")
    for i in range(5):
        log.emit(
            EventType.FEEDBACK_RECORDED,
            source="test",
            entity_id=f"p{i}",
            entity_type="pack",
            payload={"pack_id": f"p{i}", "success": False, "rating": 0.1},
        )
    decision = _decision(_run(registry), "item-n")
    assert decision.unhelpful_count == 5
    assert decision.unhelpful_predate_noise_lift == 5
    assert not decision.admitted
    assert _quality(registry, "item-n") == "standard"


def test_a_retry_lift_covers_its_chunks_when_the_parent_was_not_lifted(
    registry: StoreRegistry,
) -> None:
    """The finishing retry reads ``doc_lifted: false`` and lists the chunks."""
    log = registry.operational.event_log
    log.emit(
        EventType.CONTENT_TAGS_NOISE_LIFTED,
        source="test",
        entity_id="cmd-retry",
        entity_type="content_tags_lift",
        payload={
            "doc_id": "doc-p",
            "doc_lifted": False,
            "lifted_chunk_ids": ["doc-p#chunk-0", "doc-p#chunk-1"],
        },
    )
    lifted = read_noise_lifts(log, since=_epoch()).lifted_at
    assert sorted(lifted) == ["doc-p#chunk-0", "doc-p#chunk-1"]


def test_unhelpful_counted_is_rebuilt_from_the_decision_under_own_project(
    registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(CITATION_SCOPE_ENV, "own_project")

    def record(project: str) -> dict[str, Any]:
        return {"raw": project, "resolved": project, "how": "exact"}

    _put(
        registry,
        "item-n",
        {
            "content_tags": {"signal_quality": "standard"},
            "domain_resolution": record("alpha"),
        },
    )
    for i in range(3):
        for project in ("alpha", "beta"):
            _cite(
                registry,
                f"{project}-{i}",
                ["item-n"],
                ["item-n"],
                pack_extra={"domain_resolution": record(project)},
            )
    _run(registry)
    _lift(registry, "item-n")
    for i in range(2):
        for project in ("alpha", "beta"):
            _cite(
                registry,
                f"after-{project}-{i}",
                ["item-n"],
                ["item-n"],
                pack_extra={"domain_resolution": record(project)},
            )
    d = _decision(_run(registry), "item-n")
    assert d.unhelpful_predate_foreign_project == 3
    assert d.unhelpful_foreign_project == 5
    rebuilt = (
        d.unhelpful_count
        - d.unhelpful_predate_noise_lift
        - (d.unhelpful_foreign_project - d.unhelpful_predate_foreign_project)
    )
    assert rebuilt == d.unhelpful_counted == 2
