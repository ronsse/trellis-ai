"""``analyze_effectiveness`` splits each unhelpful citation by project.

The pack side is ``PACK_ASSEMBLED.domain_resolution.resolved``; the item side
is the item's own ``metadata["domain_resolution"].resolved``. A citation is
foreign only when both are names and they differ; every other case is
unknown (counted under both scopes) or same-project.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from trellis.classify.demotion_gate import (
    CITATION_SCOPE_ENV,
    CITATION_SCOPE_SETTING,
)
from trellis.retrieve.effectiveness import (
    analyze_effectiveness,
    run_effectiveness_feedback,
)
from trellis.stores.base.event_log import EventType
from trellis.stores.sqlite.document import SQLiteDocumentStore
from trellis.stores.sqlite.event_log import SQLiteEventLog

#: Synthetic project names.
ALPHA = "alpha-svc"
BETA = "beta-svc"


@pytest.fixture(autouse=True)
def _no_scope_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CITATION_SCOPE_ENV, raising=False)


@pytest.fixture
def event_log(tmp_path: Path):
    log = SQLiteEventLog(tmp_path / "events.db")
    yield log
    log.close()


@pytest.fixture
def doc_store(tmp_path: Path):
    store = SQLiteDocumentStore(tmp_path / "docs.db")
    yield store
    store.close()


def _pack_fields(side: str) -> dict[str, Any]:
    """The pack payload's ``domain`` / ``domain_resolution`` for ``side``."""
    if side in (ALPHA, BETA):
        return {
            "domain": side,
            "domain_resolution": {"raw": side, "resolved": side, "how": "exact"},
        }
    if side == "none":
        return {
            "domain": " ",
            "domain_resolution": {"raw": " ", "resolved": None, "how": "empty"},
        }
    if side == "unrecorded":
        return {"domain": ALPHA}
    assert side == "nodomain"
    return {"domain": None, "domain_resolution": None}


def _put_item(doc_store: SQLiteDocumentStore, item_id: str, side: str) -> None:
    """Write the item with its own record, or none, or not at all."""
    if side == "absent":
        return
    metadata: dict[str, Any] = {}
    if side in (ALPHA, BETA):
        metadata["domain_resolution"] = {
            "raw": side,
            "resolved": side,
            "how": "exact",
            "v": 1,
        }
    elif side == "none":
        metadata["domain_resolution"] = {
            "raw": None,
            "resolved": None,
            "how": "none_home",
            "v": 1,
        }
    else:
        assert side == "unrecorded"
    doc_store.put(item_id, "synthetic body", metadata)


_seq = iter(range(1_000_000))


def _cite_unhelpful(
    event_log: SQLiteEventLog,
    item_id: str,
    pack_side: str,
    *,
    extra: dict[str, Any] | None = None,
) -> str:
    pack_id = f"pack-{next(_seq)}"
    event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "injected_item_ids": [item_id],
            **_pack_fields(pack_side),
            **(extra or {}),
        },
    )
    event_log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "pack_id": pack_id,
            "success": False,
            "rating": 0.0,
            "unhelpful_item_ids": [item_id],
        },
    )
    return pack_id


def _filler(event_log: SQLiteEventLog) -> None:
    """Enough attributed packs to clear the coverage floor."""
    for _ in range(5):
        _cite_unhelpful(event_log, "filler-item", "nodomain")


PACK_SIDES = (ALPHA, BETA, "none", "unrecorded", "nodomain")
ITEM_SIDES = (ALPHA, BETA, "none", "unrecorded", "absent")


def _expected(pack_side: str, item_side: str) -> str:
    known = (ALPHA, BETA)
    if pack_side in known and item_side in known:
        return "same" if pack_side == item_side else "foreign"
    return "unknown"


@pytest.mark.parametrize("item_side", ITEM_SIDES)
@pytest.mark.parametrize("pack_side", PACK_SIDES)
@pytest.mark.parametrize("scope", ["all", "own_project"])
def test_every_cell_of_the_side_table(
    event_log: SQLiteEventLog,
    doc_store: SQLiteDocumentStore,
    monkeypatch: pytest.MonkeyPatch,
    scope: str,
    pack_side: str,
    item_side: str,
) -> None:
    monkeypatch.setenv(CITATION_SCOPE_ENV, scope)
    item_id = "capture:cell-item"
    _put_item(doc_store, item_id, item_side)
    _cite_unhelpful(event_log, item_id, pack_side)
    _cite_unhelpful(event_log, item_id, pack_side)
    _filler(event_log)

    report = analyze_effectiveness(
        event_log, days=30, min_appearances=2, document_store=doc_store
    )
    screen = report.demotion_screen
    assert screen is not None
    assert screen.citation_scope == scope
    row = next(d for d in screen.decisions if d.item_id == item_id)
    expected = _expected(pack_side, item_side)
    assert row.unhelpful_count == 2
    assert row.unhelpful_foreign_project == (2 if expected == "foreign" else 0)
    assert row.unhelpful_unknown_side == (2 if expected == "unknown" else 0)
    discounted = scope == "own_project" and expected == "foreign"
    assert row.unhelpful_counted == (0 if discounted else 2)
    assert row.admitted is (not discounted)
    # The comparison does not depend on which scope is active.
    assert (item_id in screen.scope_comparison.demoted_under_all) is True
    assert (item_id in screen.scope_comparison.demoted_under_own_project) is (
        expected != "foreign"
    )


@pytest.mark.parametrize(
    ("item_record", "pack_record", "expected_foreign"),
    [
        # The resolver's own drift: new (normalised) then exact (as sent).
        (
            {"raw": "Gadget_Svc", "resolved": "gadget-svc", "how": "new"},
            {"raw": "Gadget_Svc", "resolved": "Gadget_Svc", "how": "exact"},
            0,
        ),
        # Two known spellings of one name.
        (
            {"raw": "Widget-App", "resolved": "Widget-App", "how": "exact"},
            {"raw": "widget-app", "resolved": "widget-app", "how": "exact"},
            0,
        ),
        # An alias approved later: same raw name, different resolved.
        (
            {"raw": "widget", "resolved": "widget", "how": "new"},
            {"raw": "widget", "resolved": "widget-app", "how": "alias"},
            0,
        ),
        # No raw on one side: resolved alone, normalised.
        (
            {"resolved": "Gadget Svc", "how": "exact"},
            {"raw": "gadget_svc", "resolved": "gadget_svc", "how": "exact"},
            0,
        ),
        # Different raw and different resolved stay foreign.
        (
            {"raw": "widget", "resolved": "widget", "how": "new"},
            {"raw": "widget-app", "resolved": "widget-app", "how": "exact"},
            3,
        ),
        # A resolved name that normalises to nothing names no project.
        (
            {"raw": "widget", "resolved": "--", "how": "exact"},
            {"raw": "gadget", "resolved": "gadget", "how": "exact"},
            0,
        ),
    ],
)
def test_one_project_under_two_spellings_is_not_foreign(
    event_log: SQLiteEventLog,
    doc_store: SQLiteDocumentStore,
    monkeypatch: pytest.MonkeyPatch,
    item_record: dict[str, Any],
    pack_record: dict[str, Any],
    expected_foreign: int,
) -> None:
    monkeypatch.setenv(CITATION_SCOPE_ENV, "own_project")
    item_id = "capture:spelling"
    doc_store.put(item_id, "synthetic body", {"domain_resolution": item_record})
    for _ in range(3):
        _cite_unhelpful(
            event_log,
            item_id,
            "nodomain",
            extra={"domain": "x", "domain_resolution": pack_record},
        )
    _filler(event_log)

    report = analyze_effectiveness(
        event_log, days=30, min_appearances=2, document_store=doc_store
    )

    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert row.unhelpful_count == 3
    assert row.unhelpful_foreign_project == expected_foreign
    assert row.admitted is (expected_foreign == 0)


def test_mixed_citations_split_and_sum(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:mixed"
    _put_item(doc_store, item_id, ALPHA)
    for side in (ALPHA, BETA, BETA, "nodomain"):
        _cite_unhelpful(event_log, item_id, side)
    _filler(event_log)
    report = analyze_effectiveness(event_log, days=30, document_store=doc_store)
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert (
        row.unhelpful_count,
        row.unhelpful_foreign_project,
        row.unhelpful_unknown_side,
    ) == (4, 2, 1)
    score = next(s for s in report.item_scores if s["item_id"] == item_id)
    assert score["unhelpful_count"] == row.unhelpful_count


def test_no_document_store_makes_every_item_side_unknown(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:foreign"
    _put_item(doc_store, item_id, ALPHA)
    _cite_unhelpful(event_log, item_id, BETA)
    _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)
    report = analyze_effectiveness(
        event_log, days=30, demotion_settings={CITATION_SCOPE_SETTING: "own_project"}
    )
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert (row.unhelpful_foreign_project, row.unhelpful_unknown_side) == (0, 2)
    assert row.admitted is True


def test_chunk_reads_its_own_row_not_its_parent(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    parent = "capture:parent"
    chunk = f"{parent}#chunk-0"
    _put_item(doc_store, parent, ALPHA)
    _put_item(doc_store, chunk, "unrecorded")
    _cite_unhelpful(event_log, chunk, BETA)
    _cite_unhelpful(event_log, chunk, BETA)
    _filler(event_log)
    report = analyze_effectiveness(
        event_log,
        days=30,
        document_store=doc_store,
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == chunk)
    assert (row.unhelpful_foreign_project, row.unhelpful_unknown_side) == (0, 2)
    assert row.admitted is True


def _serve(
    event_log: SQLiteEventLog, item_id: str, pack_side: str, feedback: dict[str, Any]
) -> None:
    pack_id = f"pack-{next(_seq)}"
    event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={"injected_item_ids": [item_id], **_pack_fields(pack_side)},
    )
    event_log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={"pack_id": pack_id, **feedback},
    )


def test_helpful_citations_are_never_scoped(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:helped"
    _put_item(doc_store, item_id, ALPHA)
    for _ in range(3):
        _cite_unhelpful(event_log, item_id, ALPHA)
    # A foreign-project helpful citation still counts as helpful.
    _serve(
        event_log,
        item_id,
        BETA,
        {"success": True, "rating": 1.0, "helpful_item_ids": [item_id]},
    )
    _serve(event_log, item_id, BETA, {"success": False, "rating": 0.0})
    _filler(event_log)
    report = analyze_effectiveness(
        event_log,
        days=30,
        document_store=doc_store,
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert (row.unhelpful_counted, row.helpful_count) == (3, 1)
    assert row.admitted is True


def test_store_read_failure_reads_as_unknown(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:broken"
    _cite_unhelpful(event_log, item_id, BETA)
    _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)

    class _Broken:
        def get(self, _doc_id: str) -> None:
            msg = "synthetic read failure"
            raise RuntimeError(msg)

    report = analyze_effectiveness(
        event_log,
        days=30,
        document_store=_Broken(),  # type: ignore[arg-type]
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert (row.unhelpful_unknown_side, row.admitted) == (2, True)


def test_failed_item_reads_are_counted_once_per_item(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    """#1448: a failed item-side read is reported, not only logged.

    Two items fail, one is read cleanly; each item is read once however many
    citations it has, so the count is items, not citations.
    """
    broken = {"capture:broken-a", "capture:broken-b"}
    for item_id in (*sorted(broken), "capture:fine"):
        for _ in range(3):
            _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)

    class _PartlyBroken:
        def __init__(self) -> None:
            self.reads: list[str] = []

        def get(self, doc_id: str) -> dict[str, Any] | None:
            self.reads.append(doc_id)
            if doc_id in broken:
                msg = "synthetic read failure"
                raise RuntimeError(msg)
            return None

    store = _PartlyBroken()
    report = analyze_effectiveness(
        event_log,
        days=30,
        document_store=store,  # type: ignore[arg-type]
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    assert report.citation_scope_reads_degraded == 2
    assert sorted(store.reads) == [
        "capture:broken-a",
        "capture:broken-b",
        "capture:fine",
    ]
    assert report.model_dump()["citation_scope_reads_degraded"] == 2


def test_no_failed_read_reports_zero(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:healthy"
    _put_item(doc_store, item_id, ALPHA)
    _cite_unhelpful(event_log, item_id, BETA)
    _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)
    report = analyze_effectiveness(event_log, days=30, document_store=doc_store)
    assert report.citation_scope_reads_degraded == 0
    no_store = analyze_effectiveness(event_log, days=30)
    assert no_store.citation_scope_reads_degraded == 0


def test_every_citation_discounted_has_its_own_reason(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    """#1448: not ``no_unhelpful_citation``, which says nobody cited it."""
    item_id = "capture:all-foreign"
    _put_item(doc_store, item_id, ALPHA)
    _cite_unhelpful(event_log, item_id, BETA)
    _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)
    report = analyze_effectiveness(
        event_log,
        days=30,
        document_store=doc_store,
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    screen = report.demotion_screen
    assert screen is not None
    row = next(d for d in screen.decisions if d.item_id == item_id)
    assert (row.admitted, row.reason) == (False, "all_unhelpful_citations_discounted")
    assert screen.refused_by_reason.get("all_unhelpful_citations_discounted") == 1
    assert "no_unhelpful_citation" not in screen.refused_by_reason


def test_live_run_under_own_project_writes_only_the_scoped_set(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    foreign, same = "capture:foreign", "capture:same"
    _put_item(doc_store, foreign, ALPHA)
    _put_item(doc_store, same, ALPHA)
    for _ in range(2):
        _cite_unhelpful(event_log, foreign, BETA)
        _cite_unhelpful(event_log, same, ALPHA)
    _filler(event_log)
    settings = {CITATION_SCOPE_SETTING: "own_project"}
    report = run_effectiveness_feedback(
        event_log, doc_store, days=30, demotion_settings=settings
    )
    assert report.demotion_screen is not None
    assert same in report.demotion_screen.admitted
    assert foreign not in report.demotion_screen.admitted
    assert report.noise_tags_written == 1
    tags = (doc_store.get(foreign) or {}).get("metadata", {}).get("content_tags")
    assert not tags or tags.get("signal_quality") != "noise"
    same_tags = (doc_store.get(same) or {})["metadata"]["content_tags"]
    assert same_tags["signal_quality"] == "noise"
    cmp = report.demotion_screen.scope_comparison
    assert cmp.demoted_only_under_all == [foreign]
    assert cmp.demoted_only_under_own_project == []


def test_an_already_tagged_item_is_not_untagged(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    item_id = "capture:already"
    doc_store.put(
        item_id,
        "synthetic body",
        {
            "content_tags": {"signal_quality": "noise"},
            "domain_resolution": {"raw": ALPHA, "resolved": ALPHA, "how": "exact"},
        },
    )
    _cite_unhelpful(event_log, item_id, BETA)
    _cite_unhelpful(event_log, item_id, BETA)
    _filler(event_log)
    report = run_effectiveness_feedback(
        event_log,
        doc_store,
        days=30,
        demotion_settings={CITATION_SCOPE_SETTING: "own_project"},
    )
    assert report.demotion_screen is not None
    assert item_id not in report.demotion_screen.admitted
    tags = (doc_store.get(item_id) or {})["metadata"]["content_tags"]
    assert tags["signal_quality"] == "noise"


def test_sectioned_and_held_out_packs_are_read_as_today(
    event_log: SQLiteEventLog, doc_store: SQLiteDocumentStore
) -> None:
    """A sectioned pack reads its ``injected_item_ids`` and ``domain_resolution``
    as a flat one does; a held-out pack is dropped by the join, as it was
    before the split existed, so its citation is in neither count."""
    item_id = "capture:shapes"
    _put_item(doc_store, item_id, ALPHA)
    sections = {"sections": [{"name": "s", "items_count": 1, "item_ids": [item_id]}]}
    _cite_unhelpful(event_log, item_id, BETA, extra=sections)
    _cite_unhelpful(event_log, item_id, BETA, extra=sections)
    _cite_unhelpful(event_log, item_id, BETA, extra={"holdout": True})
    _filler(event_log)
    report = analyze_effectiveness(event_log, days=30, document_store=doc_store)
    assert report.demotion_screen is not None
    row = next(d for d in report.demotion_screen.decisions if d.item_id == item_id)
    assert (row.unhelpful_count, row.unhelpful_foreign_project) == (2, 2)
