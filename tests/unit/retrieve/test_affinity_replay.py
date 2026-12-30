"""The report-only affinity replay arm (``trellis analyze replay --affinity-boost``).

Pins: own-session and own-project captures the budget cut are lifted in and
counted as unjudged, unit boosts reproduce the baseline, unknown never
matches on either side, the sweep-shape check gates a capture's session, the
pack's project prefers its ``domain_resolution`` record over its stamp,
held-out packs reach no count, and serving is untouched.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.unit.retrieve.replay_seeds import (
    AFFINITY_CAPTURES,
    affinity_capture_row,
    copy_with_dedup_rows,
    seed_affinity,
)
from trellis.retrieve.pack_replay import (
    _CaptureAffinityLookup,
    replay_affinity,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.sqlite.document import SQLiteDocumentStore
from trellis.stores.sqlite.event_log import SQLiteEventLog

OWN, OTHER, THIRD = (doc_id for doc_id, _, _ in AFFINITY_CAPTURES)


@pytest.fixture
def stores(tmp_path: Path) -> Iterator[tuple[SQLiteEventLog, SQLiteDocumentStore]]:
    log = SQLiteEventLog(tmp_path / "events.db")
    docs = SQLiteDocumentStore(tmp_path / "documents.db")
    try:
        yield log, docs
    finally:
        log.close()
        docs.close()


def _arm(report: Any, side: str) -> dict[str, int]:
    return getattr(report, side).model_dump()


def test_own_session_and_project_captures_move_from_cut_to_served(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(log, document_store=docs)

    assert report.replayed_packs == 1, report.unmodelled_reasons
    assert report.packs_with_session == 1
    assert report.packs_with_project == 1
    assert report.packs_project_from_stamp == 1
    assert report.packs_project_from_domain_resolution == 0
    assert report.candidates == 6
    assert report.capture_candidates == 3
    assert report.capture_candidates_with_session == 3
    assert report.capture_candidates_with_project == 3
    assert report.capture_candidates_unresolved == 0
    assert report.own_session_candidates == 1
    assert report.own_project_candidates == 2
    assert report.packs_with_match == 1
    assert report.packs_order_changed == 1
    # OWN (x1.5 x1.15) and OTHER (x1.15) jump the three keyword items.
    assert report.own_session_cut_to_served == 1
    assert report.own_project_cut_to_served == 2
    assert report.own_session_served_to_cut == 0
    assert report.own_project_served_to_cut == 0
    assert report.newly_served == 2
    assert _arm(report, "baseline") == {
        "items": 3,
        "body_items": 3,
        "pointer_items": 0,
        "tokens": 300,
        "helpful_items": 1,
        "helpful_tokens": 100,
        "unhelpful_items": 1,
        "unhelpful_tokens": 100,
        "unjudged_items": 1,
        "unjudged_tokens": 100,
    }
    # The newly admitted captures were never shown: unjudged, not helpful.
    assert _arm(report, "counterfactual") == {
        "items": 3,
        "body_items": 3,
        "pointer_items": 0,
        "tokens": 300,
        "helpful_items": 1,
        "helpful_tokens": 100,
        "unhelpful_items": 0,
        "unhelpful_tokens": 0,
        "unjudged_items": 2,
        "unjudged_tokens": 200,
    }
    assert any("2 newly served" in note for note in report.notes)
    assert report.session_dedup_note == ""


def test_project_alone_lifts_only_the_project_captures(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    """Session boost 1: only project matches move, and x1.15 lifts both."""
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(log, document_store=docs, session_boost=1.0)
    assert report.own_session_candidates == 1
    assert report.own_project_cut_to_served == 2
    assert report.own_session_cut_to_served == 1


def test_a_session_boost_too_small_to_cross_moves_nothing(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    """Project off, session x1.01: OWN stays below k3, so nothing moves."""
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(
        log, document_store=docs, session_boost=1.01, project_boost=1.0
    )
    assert report.own_session_candidates == 1
    assert report.packs_order_changed == 0
    assert report.own_session_cut_to_served == 0
    assert report.newly_served == 0


def test_session_alone_lifts_only_the_own_session_capture(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    """Project boost 1: OWN (x1.5) crosses k1; OTHER stays cut."""
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(log, document_store=docs, project_boost=1.0)
    assert report.own_session_cut_to_served == 1
    # OWN is also own-project; OTHER, own-project only, is not lifted.
    assert report.own_project_cut_to_served == 1
    assert report.newly_served == 1
    # OWN, k1, k2 served; k3 cut. OWN was never shown, so it is unjudged.
    assert report.counterfactual.unjudged_items == 1
    assert report.counterfactual.unhelpful_items == 1


def test_a_cited_pointer_counts_in_items_not_in_helpful_tokens(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    """One body, then pointers: ``k2`` (unhelpful) is a pointer as built."""
    from trellis.retrieve.disclosure import DisclosureConfig

    log, docs = stores
    seed_affinity(
        log, docs, disclosure=DisclosureConfig(mode="graduated", body_items=1)
    )
    report = replay_affinity(log, document_store=docs)
    assert report.replayed_packs == 1, report.unmodelled_reasons
    base = report.baseline
    assert (base.body_items, base.pointer_items) == (1, 2)
    assert base.unhelpful_items == 1
    assert base.unhelpful_tokens == 0
    assert base.helpful_tokens == 100
    assert base.unjudged_tokens == base.tokens - 100
    # OWN becomes the one body; k1 (helpful) falls to a pointer.
    cf = report.counterfactual
    assert cf.helpful_items == 1
    assert cf.helpful_tokens == 0
    assert report.body_to_pointer == 1


def test_unit_boosts_reproduce_the_baseline(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(
        log, document_store=docs, session_boost=1.0, project_boost=1.0
    )
    assert report.replayed_packs == 1
    assert report.own_session_candidates == 1
    assert report.packs_order_changed == 0
    assert report.newly_served == 0
    assert report.baseline == report.counterfactual


def test_unknown_on_the_pack_side_never_matches(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs, session_id=None, project=None)
    report = replay_affinity(log, document_store=docs)
    assert report.replayed_packs == 1
    assert report.packs_with_session == 0
    assert report.packs_with_project == 0
    # The captures' own records are known; the pack's are not.
    assert report.capture_candidates_with_session == 3
    assert report.own_session_candidates == 0
    assert report.own_project_candidates == 0
    assert report.packs_with_match == 0
    assert report.baseline == report.counterfactual


def test_unknown_on_the_capture_side_never_matches(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    """No rows: every capture is unresolved; a row with no project record
    and a row failing the sweep-shape check name no project / no session."""
    log, docs = stores
    seed_affinity(log, docs, store_captures=False)
    report = replay_affinity(log, document_store=docs)
    assert report.capture_candidates == 3
    assert report.capture_candidates_unresolved == 3
    assert report.own_session_candidates == 0
    assert report.own_project_candidates == 0

    docs.put(OWN, "m", affinity_capture_row("sess-own", None))
    forged = affinity_capture_row("sess-own", "widget")
    forged["source_path"] = "session/sess-else#0"
    docs.put(OTHER, "m", forged)
    report = replay_affinity(log, document_store=docs)
    assert report.capture_candidates_unresolved == 1
    # OWN names its session but no project; OTHER fails the sweep shape, so
    # its session is not trusted while its project record still reads.
    assert report.capture_candidates_with_session == 1
    assert report.capture_candidates_with_project == 1
    assert report.own_session_candidates == 1
    assert report.own_project_candidates == 1


def test_no_document_store_reads_nothing_and_says_so(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs)
    report = replay_affinity(log, document_store=None)
    assert report.capture_candidates_unresolved == 3
    assert report.own_session_candidates == 0
    assert report.baseline == report.counterfactual
    assert any("No document store" in note for note in report.notes)


def test_the_domain_resolution_record_wins_over_the_stamp(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore], tmp_path: Path
) -> None:
    """The record names ``gadget``, the stamp ``widget``: only THIRD matches."""
    log, docs = stores
    _seed_with_domain(log, docs, tmp_path, resolved="gadget")
    report = replay_affinity(log, document_store=docs)
    assert report.packs_project_from_domain_resolution == 1
    assert report.packs_project_from_stamp == 0
    assert report.own_project_candidates == 1
    assert report.own_project_cut_to_served == 1


def _seed_with_domain(
    log: SQLiteEventLog, docs: SQLiteDocumentStore, tmp_path: Path, *, resolved: str
) -> None:
    """``seed_affinity`` with its event's ``domain_resolution`` set.

    The builder records the record only for a requested domain, and the
    seed's mock strategy does not scope by one, so the record is set on a
    re-emitted copy rather than by building with a domain the fixture's
    items do not carry.
    """
    scratch = SQLiteEventLog(tmp_path / "scratch.db")
    try:
        seed_affinity(scratch, docs, session_id=None)
        for event in scratch.get_events(limit=10, order="asc"):
            payload = dict(event.payload or {})
            if event.event_type == EventType.PACK_ASSEMBLED:
                payload["domain_resolution"] = {
                    "raw": resolved,
                    "resolved": resolved,
                    "how": "exact",
                }
            log.emit(
                event.event_type,
                source=event.source,
                entity_id=event.entity_id,
                entity_type=event.entity_type,
                payload=payload,
            )
    finally:
        scratch.close()


def test_a_held_out_pack_reaches_no_count(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs, holdout_rate=1.0)
    report = replay_affinity(log, document_store=docs)
    assert report.attributed_packs == 0
    assert report.replayed_packs == 0
    assert report.candidates == 0


def test_a_deduped_pack_that_changes_no_form_sets_no_note(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore], tmp_path: Path
) -> None:
    """Disclosure is off, so no serving crosses the body/pointer line."""
    log, docs = stores
    source = SQLiteEventLog(tmp_path / "source.db")
    try:
        seed_affinity(source, docs)
        copy_with_dedup_rows(source, log)
    finally:
        source.close()
    report = replay_affinity(log, document_store=docs)
    assert report.replayed_packs == 1
    assert report.own_session_cut_to_served == 1
    assert report.session_dedup_note == ""


@pytest.mark.parametrize("bad", [0.0, -1.0, math.inf, math.nan])
@pytest.mark.parametrize("which", ["session_boost", "project_boost"])
def test_a_degenerate_boost_is_refused(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore], which: str, bad: float
) -> None:
    log, docs = stores
    with pytest.raises(ValueError, match=which):
        replay_affinity(log, document_store=docs, **{which: bad})


class _CountingStore:
    def __init__(self, inner: SQLiteDocumentStore) -> None:
        self.inner = inner
        self.reads: list[str] = []

    def get(self, doc_id: str) -> dict[str, Any] | None:
        self.reads.append(doc_id)
        return self.inner.get(doc_id)


class _RaisingStore:
    def get(self, doc_id: str) -> dict[str, Any] | None:
        msg = "boom"
        raise RuntimeError(msg)


def test_lookup_reads_only_capture_parents_once(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    _, docs = stores
    docs.put(OWN, "m", affinity_capture_row("sess-own", "widget"))
    counting = _CountingStore(docs)
    lookup = _CaptureAffinityLookup(counting)  # type: ignore[arg-type]
    assert lookup.parent_of("k1") is None
    assert lookup.parent_of(f"{OWN}#chunk-0001") == OWN
    for _ in range(3):
        affinity = lookup.lookup(OWN)
    assert affinity is not None
    assert affinity.session_id == "sess-own"
    assert affinity.project == frozenset({"widget"})
    assert counting.reads == [OWN]


def test_lookup_survives_a_store_that_raises() -> None:
    lookup = _CaptureAffinityLookup(_RaisingStore())  # type: ignore[arg-type]
    assert lookup.lookup(OWN) is None


def test_the_replay_writes_nothing(
    stores: tuple[SQLiteEventLog, SQLiteDocumentStore],
) -> None:
    log, docs = stores
    seed_affinity(log, docs)
    before = [e.event_id for e in log.get_events(limit=100)]
    docs_before = [docs.get(doc_id) for doc_id, _, _ in AFFINITY_CAPTURES]
    replay_affinity(log, document_store=docs)
    assert [e.event_id for e in log.get_events(limit=100)] == before
    assert [docs.get(doc_id) for doc_id, _, _ in AFFINITY_CAPTURES] == docs_before
