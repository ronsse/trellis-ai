"""A varied synthetic event set for the yield reports' ``ignored`` count.

Shared by ``test_yield_reports_ignored.py`` and by the one-off capture that
wrote the ``yield_reports_pre_ignored/`` goldens on the commit before the
``ignored`` count existed. Every id, intent and surface below is invented.

Feedback is emitted as raw ``FEEDBACK_RECORDED`` payloads, not through
``record_feedback``, so the set can carry the shapes the current writer never
produces: a row from before ``ignored_item_ids`` existed (no key), a row with
an explicit empty list, and a held-out pack's feedback.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Any

from trellis.analyze.memory_yield import summarize_memory_yield
from trellis.analyze.unanswered_intents import summarize_unanswered_intents
from trellis.core.pack_holdout import HOLDOUT_KEY
from trellis.retrieve.pack_value import summarize_pack_value
from trellis.schemas.enums import OutcomeStatus, TraceSource
from trellis.schemas.trace import Outcome, Trace, TraceContext
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

INTENT_A = "invented request about the widget frobnicator"
INTENT_B = "invented request about teapot calibration"
TRACE_ID = "01INVENTEDTRACE0000000000A"

#: Keys whose value is a wall-clock stamp of the run, not a count.
VOLATILE_KEYS = frozenset({"since", "first_seen", "last_seen", "scan", "fetch_scan"})

_SURFACES = ("mcp:save_memory", "worker:session-capture")


def _items(pack: str) -> list[str]:
    return [f"{pack}_{letter}" for letter in "abcd"]


def _put_doc(registry: StoreRegistry, doc_id: str, index: int) -> None:
    surface = _SURFACES[index % 2]
    metadata: dict[str, Any] = {}
    if surface == "worker:session-capture":
        metadata = {"session_id": "agent-x" if index % 4 == 1 else "top-y"}
    registry.knowledge.document_store.put(doc_id, f"invented body {doc_id}", metadata)
    registry.operational.event_log.emit(
        EventType.MEMORY_STORED,
        source=surface,
        entity_id=doc_id,
        entity_type="document",
        payload={"requested_by": surface, "action": "created"},
    )


def _pack(
    registry: StoreRegistry,
    pack_id: str,
    item_ids: list[str],
    *,
    intent: str,
    holdout: bool = False,
) -> None:
    rows = []
    for rank, item_id in enumerate(item_ids):
        rows.append(
            {
                "item_id": item_id,
                "item_type": "entity" if item_id.startswith("trace:") else "document",
                "strategy_source": ("keyword", "semantic", "graph")[rank % 3],
                "estimated_tokens": 10 * (rank + 1),
                "rank": rank,
            }
        )
    payload: dict[str, Any] = {
        "intent": intent,
        "domain": "invented-domain",
        "intent_family": "general_context",
        "injected_items": rows,
    }
    if holdout:
        payload[HOLDOUT_KEY] = True
    registry.operational.event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload=payload,
    )


def _feedback(
    registry: StoreRegistry,
    pack_id: str | None,
    *,
    rating: float | None = None,
    success: bool | None = None,
    helpful: tuple[str, ...] = (),
    unhelpful: tuple[str, ...] = (),
    ignored: tuple[str, ...] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "feedback_id": f"fb-{pack_id}-{len(helpful)}-{len(unhelpful)}-{ignored}",
        "helpful_item_ids": list(helpful),
        "unhelpful_item_ids": list(unhelpful),
        "followed_advisory_ids": [],
        "intent_family": "general_context",
    }
    if pack_id is not None:
        payload["pack_id"] = pack_id
    if rating is not None:
        payload["rating"] = rating
    if success is not None:
        payload["success"] = success
    elif rating is not None:
        payload["success"] = rating >= 0.5
    if ignored is not None:
        payload["ignored_item_ids"] = list(ignored)
    registry.operational.event_log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload=payload,
    )


def _governed(registry: StoreRegistry, pack_id: str, rating: float) -> None:
    registry.operational.event_log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id=pack_id,
        entity_type="pack",
        payload={
            "target_id": pack_id,
            "rating": rating,
            "comment": None,
            "success": rating >= 0.5,
            "pack_id": pack_id,
        },
    )


def seed(registry: StoreRegistry) -> None:
    """Write the whole set. Packs ``p0``..``p11``; see the inline notes."""
    registry.operational.trace_store.append(
        Trace(
            trace_id=TRACE_ID,
            source=TraceSource.AGENT,
            intent="invented trace task",
            outcome=Outcome(status=OutcomeStatus.SUCCESS, summary="invented"),
            context=TraceContext(agent_id="test-agent"),
            created_at=datetime.now(tz=UTC) - timedelta(days=1),
        )
    )
    packs: dict[str, list[str]] = {}
    for index in range(12):
        pack_id = f"p{index}"
        packs[pack_id] = _items(pack_id)
        for doc_index, doc_id in enumerate(packs[pack_id]):
            _put_doc(registry, doc_id, index + doc_index)
    packs["p0"].append(f"trace:{TRACE_ID}")
    packs["p1"].append(f"{packs['p1'][0]}#chunk-0")
    for index, (pack_id, items) in enumerate(packs.items()):
        _pack(
            registry,
            pack_id,
            items,
            intent=INTENT_A if index < 6 else INTENT_B,
            holdout=pack_id == "p8",
        )

    # p0: one row, all three verdicts on distinct items, plus the trace.
    _feedback(
        registry,
        "p0",
        rating=0.8,
        helpful=("p0_a",),
        unhelpful=("p0_b",),
        ignored=("p0_c", f"trace:{TRACE_ID}"),
    )
    # p1: one id named helpful AND ignored in the same row; a chunk ignored.
    _feedback(
        registry,
        "p1",
        rating=0.3,
        helpful=("p1_a",),
        ignored=("p1_a", "p1_b", "p1_a#chunk-0"),
    )
    # p2: two rows that disagree: unhelpful then ignored for p2_a.
    _feedback(registry, "p2", rating=0.2, unhelpful=("p2_a",))
    _feedback(registry, "p2", rating=0.9, helpful=("p2_b",), ignored=("p2_a", "p2_c"))
    # p3: a row from before the field existed (no ``ignored_item_ids`` key).
    _feedback(registry, "p3", rating=0.1, helpful=("p3_a",), unhelpful=("p3_b",))
    # p4: helpful and unhelpful on one id, plus an ignored one; explicit fail.
    _feedback(
        registry,
        "p4",
        rating=0.7,
        success=False,
        helpful=("p4_a",),
        unhelpful=("p4_a",),
        ignored=("p4_c", "p4_d"),
    )
    # p5: ignored only, so the pack is not attributed anywhere.
    _feedback(registry, "p5", success=False, ignored=("p5_a", "p5_b"))
    # p6: an explicit empty ignored list.
    _feedback(registry, "p6", rating=0.6, helpful=("p6_a",), ignored=())
    # p7: governed family, no item ids at all.
    _governed(registry, "p7", 0.1)
    # p8: held out; its feedback must be dropped whole.
    _feedback(registry, "p8", rating=0.2, helpful=("p8_b",), ignored=("p8_a",))
    # p9: never graded.
    # p10: an ignored id the pack never served, beside a helpful one.
    _feedback(
        registry, "p10", rating=0.2, helpful=("p10_a",), ignored=("zz_not_served",)
    )
    # p11: unhelpful and ignored on different items; failure.
    _feedback(
        registry, "p11", rating=0.0, unhelpful=("p11_a",), ignored=("p11_b", "p11_c")
    )
    # Feedback naming no pack.
    _feedback(registry, None, rating=1.0, helpful=("p0_a",), ignored=("p0_d",))


def strip(value: Any, extra: frozenset[str] = frozenset()) -> Any:
    """``value`` without :data:`VOLATILE_KEYS` or ``extra``, at any depth."""
    drop = VOLATILE_KEYS | extra
    if isinstance(value, dict):
        return {k: strip(v, extra) for k, v in value.items() if k not in drop}
    if isinstance(value, list):
        return [strip(v, extra) for v in value]
    return value


def reports(registry: StoreRegistry) -> dict[str, Any]:
    """Every report over the seeded set, as dumped dicts."""
    log = registry.operational.event_log
    value = summarize_pack_value(log, days=30)
    yield_report = summarize_memory_yield(
        registry.knowledge.document_store,
        log,
        trace_store=registry.operational.trace_store,
        days=30,
        capture_breakdown=True,
    )
    out: dict[str, Any] = {
        "value": value.model_dump(),
        "memory_yield": yield_report.dump(),
    }
    for group_by in ("intent", "domain", "family"):
        out[f"unanswered_{group_by}"] = summarize_unanswered_intents(
            log, days=30, min_unanswered=0, group_by=group_by
        ).model_dump()
    return out


def canonical(report: Any, extra: frozenset[str] = frozenset()) -> str:
    """One report, stripped, as sorted-key JSON."""
    return json.dumps(strip(report, extra), sort_keys=True, indent=1)
