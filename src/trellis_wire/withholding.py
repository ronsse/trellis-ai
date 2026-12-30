"""Pure withholding payload parsing and markdown rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

#: ``trellis.retrieve.disclosure.SESSION_DEDUP_POINTER_REPEAT_REASON``, spelled
#: out because this package does not import the core (a test pins the two).
POINTER_REPEAT_REASON = "session_dedup_pointer_repeat"

#: What a reader of the note does about that reason (#1426).
POINTER_REPEAT_HINT = (
    "`session_dedup_pointer_repeat` items were shown earlier in this session "
    "as one-line pointers: fetch one with `get_items` using its id from that "
    "pack, or pass `refresh=True` to re-serve everything."
)


@dataclass(frozen=True)
class WithheldGroup:
    """One reason and the number of distinct items withheld under it."""

    reason: str
    count: int


@dataclass(frozen=True)
class ClassPriorDetail:
    """One (document form, retrieval axis) pair the class-prior gate withheld.

    Breaks down the ``class_prior`` row in :attr:`WithholdingSummary.groups`
    — a reason code alone cannot say *which* imported class or axis was
    involved, and :mod:`trellis.retrieve.class_prior` is explicitly scoped
    to a configured subset of each. Counts only, same as every other field
    here: never an item id or excerpt.
    """

    form: str
    axis: str
    count: int


@dataclass(frozen=True)
class WithholdingSummary:
    """What one pack build withheld, grouped by reason."""

    groups: tuple[WithheldGroup, ...] = ()
    withheld_item_ids: tuple[str, ...] = ()
    non_absence_reasons: tuple[str, ...] = ()
    section_filtered: int = 0
    served_count: int = 0
    class_prior_detail: tuple[ClassPriorDetail, ...] = ()

    @property
    def total(self) -> int:
        """Distinct items absent from the pack that a gate removed."""
        return sum(group.count for group in self.groups)

    @property
    def section_note_applies(self) -> bool:
        """Whether the caller-facing section-routing sentence should render."""
        return self.section_filtered > 0 and self.served_count == 0

    def as_telemetry(self) -> dict[str, Any]:
        """Serialize the summary for pack metadata and events.

        ``class_prior_detail`` is always present (an empty list when the
        gate withheld nothing), the same "ran, found nothing" posture
        ``content_floor`` already takes elsewhere in the pack payload.
        """
        return {
            "total": self.total,
            "by_reason": {group.reason: group.count for group in self.groups},
            "withheld_item_ids": list(self.withheld_item_ids),
            "non_absence_reasons": list(self.non_absence_reasons),
            "section_filtered": self.section_filtered,
            "served_count": self.served_count,
            "class_prior_detail": [
                {"form": d.form, "axis": d.axis, "count": d.count}
                for d in self.class_prior_detail
            ],
        }


def _keys(payload: Any) -> list[str]:
    """Return field names from an unreadable payload, never its values."""
    return sorted(str(key) for key in payload) if isinstance(payload, dict) else []


def _str_list(value: Any) -> list[str]:
    """Coerce a telemetry list field, tolerating absence."""
    return [str(item) for item in value] if isinstance(value, list) else []


def _count(payload: dict[str, Any], key: str) -> int:
    """Read a telemetry counter and warn when its value is unusable."""
    value = payload.get(key)
    if value is None:
        return 0
    if isinstance(value, bool) or not isinstance(value, int):
        logger.warning(
            "withholding_payload_unreadable",
            payload_keys=_keys(payload),
            field=key,
        )
        return 0
    return value


def _class_prior_detail_list(value: Any) -> tuple[ClassPriorDetail, ...]:
    """Parse ``class_prior_detail`` rows, tolerating absence or garbage.

    Mirrors ``_count``/``_str_list`` above: an unreadable row is dropped
    rather than raised, and the whole field defaults to empty on a payload
    from a server that never emitted it.
    """
    if not isinstance(value, list):
        return ()
    details: list[ClassPriorDetail] = []
    for row in value:
        if not isinstance(row, dict):
            continue
        form, axis, count = row.get("form"), row.get("axis"), row.get("count")
        if (
            isinstance(form, str)
            and isinstance(axis, str)
            and isinstance(count, int)
            and not isinstance(count, bool)
        ):
            details.append(ClassPriorDetail(form=form, axis=axis, count=count))
    return tuple(details)


def withholding_from_payload(
    payload: dict[str, Any] | None,
) -> WithholdingSummary | None:
    """Rebuild a summary from a serialized withholding payload."""
    if payload is None:
        return None
    by_reason = payload.get("by_reason") if isinstance(payload, dict) else None
    if not isinstance(by_reason, dict):
        logger.warning("withholding_payload_unreadable", payload_keys=_keys(payload))
        return None
    try:
        groups = tuple(
            WithheldGroup(reason=str(reason), count=int(count))
            for reason, count in by_reason.items()
        )
    except (TypeError, ValueError):
        logger.warning("withholding_payload_unreadable", payload_keys=_keys(payload))
        return None
    return WithholdingSummary(
        groups=groups,
        withheld_item_ids=tuple(_str_list(payload.get("withheld_item_ids"))),
        non_absence_reasons=tuple(_str_list(payload.get("non_absence_reasons"))),
        section_filtered=_count(payload, "section_filtered"),
        served_count=_count(payload, "served_count"),
        class_prior_detail=_class_prior_detail_list(payload.get("class_prior_detail")),
    )


def _class_prior_fragment(detail: ClassPriorDetail) -> str:
    """``"2 conversation documents on keyword (class prior)"``."""
    noun = "document" if detail.count == 1 else "documents"
    return f"{detail.count} {detail.form} {noun} on {detail.axis} (class prior)"


def format_withholding_note(summary: WithholdingSummary | None) -> str:
    """Render counts and reasons without exposing withheld ids or content.

    The ``class_prior`` reason renders as one fragment per (form, axis)
    pair from :attr:`WithholdingSummary.class_prior_detail` instead of a
    bare reason code — a reader cannot tell which imported class or axis
    was withheld from ``class_prior 2`` alone.
    """
    if summary is None:
        return ""
    sentences: list[str] = []
    if summary.groups:
        fragments: list[str] = []
        for group in summary.groups:
            if group.reason == "class_prior" and summary.class_prior_detail:
                fragments.extend(
                    _class_prior_fragment(d) for d in summary.class_prior_detail
                )
            else:
                fragments.append(f"{group.reason} {group.count}")
        detail = ", ".join(fragments)
        singular = summary.total == 1
        noun = "item" if singular else "items"
        verb = "was" if singular else "were"
        sentences.append(
            f"**Withheld:** {summary.total} {noun} matched this intent but {verb} "
            f"not served ({detail}). Counts only — no ids or content."
        )
        if any(g.reason == POINTER_REPEAT_REASON for g in summary.groups):
            sentences.append(POINTER_REPEAT_HINT)
    if summary.section_note_applies:
        count = summary.section_filtered
        noun = "item" if count == 1 else "items"
        sentences.append(
            f"**Section routing:** this pack is empty because {count} {noun} "
            "matched this intent but none of the sections you requested — "
            "not because nothing was found. Counts only — no ids or content."
        )
    return "\n".join(sentences)


__all__ = [
    "ClassPriorDetail",
    "WithheldGroup",
    "WithholdingSummary",
    "format_withholding_note",
    "withholding_from_payload",
]
