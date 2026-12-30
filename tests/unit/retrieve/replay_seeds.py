"""Seeds shared by the replay tests and the golden capture.

Imports only what ``origin/main`` already has, so the golden file can be
captured by running these builders against a ``git archive`` of ``main`` and
read back by a test on the branch. Keep it that way: a seed that reaches for a
branch-only symbol cannot be captured from the code it is meant to pin.
"""

from __future__ import annotations

import copy
import random
from typing import Any

from trellis.stores.base.event_log import EventType

AXES = ("keyword", "semantic", "graph")
FORMS = (None, None, "conversation", "note", "runbook")
ITEM_TYPES = ("document", "vector", "entity", "observation", "trace", "")


def _emit_pack(
    log: Any,
    pack_id: str,
    rows: list[dict[str, Any]],
    *,
    helpful: list[str],
    unhelpful: list[str],
    rejected: list[dict[str, Any]] | None = None,
) -> None:
    payload: dict[str, Any] = {"pack_id": pack_id, "injected_items": rows}
    if rejected:
        payload["rejected_items"] = rejected
    log.emit(
        EventType.PACK_ASSEMBLED,
        source="pack_builder",
        entity_id=pack_id,
        entity_type="pack",
        payload=payload,
    )
    log.emit(
        EventType.FEEDBACK_RECORDED,
        source="mcp",
        entity_id=pack_id,
        payload={
            "pack_id": pack_id,
            "helpful_item_ids": helpful,
            "unhelpful_item_ids": unhelpful,
            "rating": 0.5,
            "success": True,
        },
    )


def _row(
    item_id: str,
    axis: str,
    tokens: int,
    *,
    item_type: str = "document",
    form: str | None = None,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "item_id": item_id,
        "item_type": item_type,
        "rank": 1,
        "estimated_tokens": tokens,
        "strategy_source": axis,
    }
    if form is not None:
        row["document_form"] = form
    return row


def seed_class_prior_edges(log: Any, docs: Any) -> None:
    """Two paths ``replay_class_prior`` has that a plain seed never reaches.

    * a ``dedup`` rejection whose losing copy is on an axis outside the
      configured ones (the id is still served by that axis, so it is not
      removed), beside the cases that must NOT count that way: a ``dedup``
      loser inside the axes, and a rejection for another reason;
    * a chunk-scope parent lookup: chunks whose own row carries no form, whose
      parent holds one, holds none, or is gone.
    """
    docs.put("conv_p", "parent of a conversation", {"document_form": "conversation"})
    docs.put("conv_p#chunk-0", "first chunk", {"parent_doc_id": "conv_p"})
    docs.put("conv_p#chunk-1", "second chunk", {"parent_doc_id": "conv_p"})
    docs.put("note_p", "parent of a note", {"document_form": "note"})
    docs.put("note_p#chunk-0", "note chunk", {"parent_doc_id": "note_p"})
    docs.put("plain_p", "parent with no form", {})
    docs.put("plain_p#chunk-0", "plain chunk", {"parent_doc_id": "plain_p"})
    docs.put("gone_p#chunk-0", "orphan chunk", {"parent_doc_id": "gone_p"})

    _emit_pack(
        log,
        "pack-chunks",
        [
            _row("conv_p#chunk-0", "semantic", 30, item_type="vector"),
            _row("conv_p#chunk-1", "keyword", 20),
            _row("note_p#chunk-0", "semantic", 25, item_type="vector"),
            _row("plain_p#chunk-0", "semantic", 15, item_type="vector"),
            _row("gone_p#chunk-0", "semantic", 10, item_type="vector"),
            _row("conv_p#chunk-0x", "graph", 5, item_type="vector"),
        ],
        helpful=["conv_p#chunk-0", "plain_p#chunk-0"],
        unhelpful=["conv_p#chunk-1", "gone_p#chunk-0"],
    )
    _emit_pack(
        log,
        "pack-dedup",
        [
            _row("dup_other_axis", "keyword", 40, form="conversation"),
            _row("dup_same_axis", "keyword", 35, form="conversation"),
            _row("dup_budget", "keyword", 30, form="conversation"),
            _row("dup_semantic_win", "semantic", 22, form="conversation"),
            _row("plain_doc", "keyword", 12, form="note"),
        ],
        helpful=["dup_other_axis", "plain_doc"],
        unhelpful=["dup_same_axis", "dup_budget", "dup_semantic_win"],
        rejected=[
            # keyword won, a semantic copy lost: withholding keyword lets the
            # semantic copy through when only keyword is configured.
            {
                "item_id": "dup_other_axis",
                "reason": "dedup",
                "strategy_source": "semantic",
            },
            # the loser is on the configured axis too: nothing survives.
            {
                "item_id": "dup_same_axis",
                "reason": "dedup",
                "strategy_source": "keyword",
            },
            # not a dedup loss: says nothing about what withholding would do.
            {
                "item_id": "dup_budget",
                "reason": "budget",
                "strategy_source": "semantic",
            },
            {
                "item_id": "dup_semantic_win",
                "reason": "dedup",
                "strategy_source": "keyword",
            },
        ],
    )


# -- randomised packs, for the property and oracle tests ----------------------


def random_payload(rng: random.Random, pack_id: str) -> dict[str, Any]:
    """One ``PACK_ASSEMBLED`` payload with every shape the readers meet.

    Mixed item types, forms and axes; chunk ids; occasional duplicate rows,
    rejected ``dedup`` copies, a held-out flag and unknown token counts.
    """
    pool = [f"d{i}" for i in range(12)] + [f"e{i}" for i in range(8)]
    pool += [f"p{i}#chunk-{j}" for i in range(4) for j in range(3)]
    items = rng.sample(pool, rng.randint(0, 9))
    if items and rng.random() < 0.15:
        items.append(items[0])
    rows: list[dict[str, Any]] = []
    for rank, item_id in enumerate(items, 1):
        row: dict[str, Any] = {
            "item_id": item_id,
            "item_type": (
                "entity"
                if item_id.startswith("e") and rng.random() < 0.8
                else rng.choice(ITEM_TYPES)
            ),
            "rank": rank,
            "strategy_source": rng.choice(AXES),
        }
        draw = rng.random()
        row["estimated_tokens"] = (
            rng.randint(1, 400)
            if draw < 0.8
            else (rng.random() * 50 if draw < 0.9 else None)
        )
        form = rng.choice(FORMS)
        if form is not None:
            row["document_form"] = form
        rows.append(row)
    payload: dict[str, Any] = {"pack_id": pack_id, "injected_items": rows}
    rejected = [
        {
            "item_id": item_id,
            "reason": rng.choice(["dedup", "budget", "noise"]),
            "strategy_source": rng.choice(AXES),
        }
        for item_id in items
        if rng.random() < 0.3
    ]
    if rejected:
        payload["rejected_items"] = rejected
    if rng.random() < 0.1:
        payload["holdout"] = True
    return payload


def random_parent_docs(docs: Any, rng: random.Random) -> None:
    """Parents (some missing, some form-less) and chunks for ``random_payload``."""
    for i in range(4):
        if rng.random() < 0.8:
            docs.put(f"p{i}", "parent body", {"document_form": rng.choice(FORMS[2:])})
        for j in range(3):
            if rng.random() < 0.7:
                docs.put(
                    f"p{i}#chunk-{j}",
                    "chunk body words here",
                    {"parent_doc_id": f"p{i}"},
                )


# -- the golden arm set --------------------------------------------------------


def class_prior_edge_dump(log: Any, docs: Any) -> dict[str, Any]:
    """``replay_class_prior`` under four configs, as plain dicts.

    Imported lazily so this module loads on ``origin/main`` too. The configs
    reach the dedup-loser path (1, 4), the chunk-scope parent lookup (2) and
    its no-store fallback (3).
    """
    from trellis.retrieve.class_prior import ClassPriorConfig
    from trellis.retrieve.pack_replay import replay_class_prior

    def cfg(forms: set[str], axes: set[str], scope: str) -> ClassPriorConfig:
        return ClassPriorConfig(
            mode="withhold",
            forms=frozenset(forms),
            axes=frozenset(axes),
            scope=scope,
        )

    return {
        "keyword_conversation": replay_class_prior(
            log, config=cfg({"conversation"}, {"keyword"}, "parents")
        ).model_dump(),
        "chunks_with_store": replay_class_prior(
            log,
            config=cfg(
                {"conversation", "note"},
                {"semantic", "keyword"},
                "parents_and_chunks",
            ),
            document_store=docs,
        ).model_dump(),
        "chunks_without_store": replay_class_prior(
            log,
            config=cfg({"conversation"}, {"semantic"}, "parents_and_chunks"),
        ).model_dump(),
        "two_axes_conversation": replay_class_prior(
            log, config=cfg({"conversation"}, {"keyword", "semantic"}, "parents")
        ).model_dump(),
    }


def authority_rank_strategies() -> list[Any]:
    """Two axes whose second-ranked semantic item is the only curated node.

    Long excerpts, so graduated disclosure makes real pointers past the
    first body item; ``s2`` is a pointer as built and a body once boosted.
    """
    from unittest.mock import MagicMock

    from trellis.retrieve.strategies import SearchStrategy
    from trellis.schemas.pack import PackItem

    def item(item_id: str, score: float, axis: str, **meta: Any) -> PackItem:
        return PackItem(
            item_id=item_id,
            item_type="document",
            excerpt=f"distinct body text about {item_id} and more " * 12,
            relevance_score=score,
            strategy_source=axis,
            metadata=meta,
        )

    def strategy(name: str, items: list[PackItem]) -> Any:
        mock = MagicMock(spec=SearchStrategy)
        mock.name = name
        mock.search.return_value = items
        return mock

    return [
        strategy("keyword", [item("k1", 0.9, "keyword"), item("k2", 0.8, "keyword")]),
        strategy(
            "semantic",
            [
                item("s1", 0.99, "semantic"),
                item("s2", 0.1, "semantic", node_role="curated"),
            ],
        ),
    ]


def seed_authority_rank(log: Any) -> str:
    """One real default-built flat pack, graded, in ``log``; returns its id.

    Built by ``PackBuilder`` itself (boost off, the default), so the replay
    reads the ``budget_trace``, ``rejected_items`` and ``disclosure`` blocks
    serving writes, not a hand-written imitation of them. ``s2`` is cited
    helpful and ``k1`` unhelpful.
    """
    from trellis.retrieve.disclosure import DisclosureConfig
    from trellis.retrieve.excerpts import ContentFloorConfig
    from trellis.retrieve.pack_builder import PackBuilder
    from trellis.retrieve.rerankers.rrf import RRFReranker

    pack = PackBuilder(
        strategies=authority_rank_strategies(),
        reranker=RRFReranker(),
        content_floor=ContentFloorConfig(mode="off"),
        disclosure=DisclosureConfig(mode="graduated", body_items=1),
        event_log=log,
    ).build("q", clearance="restricted")
    log.emit(
        EventType.FEEDBACK_RECORDED,
        source="mcp",
        entity_id=pack.pack_id,
        payload={
            "pack_id": pack.pack_id,
            "helpful_item_ids": ["s2"],
            "unhelpful_item_ids": ["k1"],
            "rating": 0.5,
            "success": True,
        },
    )
    return pack.pack_id


def seed_feedback_prior(log: Any) -> tuple[str, str]:
    """Two real default-built flat packs over one pool, each graded.

    Both cite ``s2`` helpful and ``k1`` unhelpful. Only the second pack has
    evidence recorded before it (the first pack's grades), so a replay that
    honours "strictly before, never its own" re-orders the second pack alone.
    Returns ``(first_pack_id, second_pack_id)``.
    """
    from trellis.retrieve.disclosure import DisclosureConfig
    from trellis.retrieve.excerpts import ContentFloorConfig
    from trellis.retrieve.pack_builder import PackBuilder
    from trellis.retrieve.rerankers.rrf import RRFReranker

    ids: list[str] = []
    for _ in range(2):
        pack = PackBuilder(
            strategies=authority_rank_strategies(),
            reranker=RRFReranker(),
            content_floor=ContentFloorConfig(mode="off"),
            disclosure=DisclosureConfig(mode="graduated", body_items=1),
            event_log=log,
        ).build("q", clearance="restricted")
        log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id=pack.pack_id,
            payload={
                "pack_id": pack.pack_id,
                "helpful_item_ids": ["s2"],
                "unhelpful_item_ids": ["k1"],
                "rating": 0.5,
                "success": True,
            },
        )
        ids.append(pack.pack_id)
    return ids[0], ids[1]


def dedup_row(item_id: str, reason: str = "session_dedup") -> dict[str, Any]:
    """A ``rejected_items[]`` row recording that session dedup withheld ``item_id``."""
    return {
        "item_id": item_id,
        "item_type": "document",
        "relevance_score": 0.1,
        "reason": reason,
        "strategy_source": "keyword",
        "estimated_tokens": 50,
    }


def copy_with_dedup_rows(source: Any, target: Any) -> None:
    """Re-emit ``source`` in order, adding a session-dedup row to every pack."""
    for event in source.get_events(limit=1000, order="asc"):
        payload = copy.deepcopy(event.payload or {})
        if event.event_type == EventType.PACK_ASSEMBLED:
            payload["rejected_items"] = [
                *payload.get("rejected_items", []),
                dedup_row("seen-earlier"),
            ]
        target.emit(
            event.event_type,
            source=event.source,
            entity_id=event.entity_id,
            entity_type=event.entity_type,
            payload=payload,
        )


#: Session captures for :func:`seed_affinity`: ``(doc_id, session, project)``.
AFFINITY_CAPTURES = (
    ("capture:claude-code:00000000000000a1", "sess-own", "widget"),
    ("capture:claude-code:00000000000000b2", "sess-other", "widget"),
    ("capture:claude-code:00000000000000c3", "sess-third", "gadget"),
)


def affinity_capture_row(session: str, project: str | None) -> dict[str, Any]:
    """The metadata the sweep writes on a capture row, project record included."""
    row: dict[str, Any] = {
        "session_id": session,
        "source_system": "claude-code",
        "source_path": f"session/{session}#0",
    }
    if project is not None:
        row["domain_resolution"] = {
            "raw": project,
            "resolved": project,
            "how": "exact",
        }
    return row


def seed_affinity(
    log: Any,
    docs: Any,
    *,
    session_id: str | None = "sess-own",
    project: str | None = "widget",
    store_captures: bool = True,
    disclosure: Any = None,
    **builder_kwargs: Any,
) -> str:
    """One real flat pack whose budget cuts every session capture; graded.

    One keyword list ranks ``k1``, ``k2``, ``k3`` above the three captures of
    :data:`AFFINITY_CAPTURES`, each item the same size, and the budget fits
    three. ``k1`` is cited helpful and ``k2`` unhelpful. Returns the pack id.
    """
    from unittest.mock import MagicMock

    from trellis.retrieve.disclosure import DISCLOSURE_OFF
    from trellis.retrieve.excerpts import ContentFloorConfig
    from trellis.retrieve.pack_builder import PackBuilder
    from trellis.retrieve.rerankers.rrf import RRFReranker
    from trellis.retrieve.strategies import SearchStrategy
    from trellis.schemas.pack import PackBudget, PackItem

    if store_captures:
        for doc_id, session, doc_project in AFFINITY_CAPTURES:
            docs.put(
                doc_id, "a captured memory", affinity_capture_row(session, doc_project)
            )
    ids = ["k1", "k2", "k3", *(doc_id for doc_id, _, _ in AFFINITY_CAPTURES)]
    items = [
        PackItem(
            item_id=item_id,
            item_type="document",
            excerpt="x" * 396,
            relevance_score=1.0 - n / 10,
            strategy_source="keyword",
        )
        for n, item_id in enumerate(ids)
    ]
    strategy = MagicMock(spec=SearchStrategy)
    strategy.name = "keyword"
    strategy.search.return_value = items
    pack = PackBuilder(
        strategies=[strategy],
        reranker=RRFReranker(),
        content_floor=ContentFloorConfig(mode="off"),
        disclosure=DISCLOSURE_OFF if disclosure is None else disclosure,
        event_log=log,
        project=project,
        **builder_kwargs,
    ).build(
        "q",
        budget=PackBudget(max_items=50, max_tokens=330),
        session_id=session_id,
        clearance="restricted",
    )
    log.emit(
        EventType.FEEDBACK_RECORDED,
        source="mcp",
        entity_id=pack.pack_id,
        payload={
            "pack_id": pack.pack_id,
            "helpful_item_ids": ["k1"],
            "unhelpful_item_ids": ["k2"],
            "rating": 0.5,
            "success": True,
        },
    )
    return pack.pack_id
