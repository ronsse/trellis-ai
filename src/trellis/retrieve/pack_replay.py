"""Counterfactual replay of pack policy over a window that already happened.

``trellis analyze value`` (#353) measures what the served packs delivered.
This module answers the next question — *what would a different serving
policy have delivered on the same packs?* — and it exists because the
obvious way to answer it is wrong.

**The trap.** A trimming change only affects future packs, so a naive
before/after compares two different populations of packs, graded by
different callers on different work, and attributes the whole difference
to the change. Everything about a window can move except the policy.

**The replay.** Take the same ``PACK_ASSEMBLED`` events, the same
``FEEDBACK_RECORDED`` citations, and re-run the budget arithmetic under a
different policy. Same packs, same verdicts, different rules. The delta is
then attributable, because nothing else varied.

What makes this possible is that ``PACK_ASSEMBLED`` already carries the
whole walk: ``budget_trace[]`` lists every candidate that reached the token
budget *including the ones it rejected*, with the tokens each was charged.
So the counterfactual is not a model of the walk, it is the walk, re-run.

Four limits, none of them hideable:

1. **Excerpt text is not in the event.** Only ``estimated_tokens``, which
   is ``len(excerpt) // 4 + 1`` — invertible to within four characters.
   Every character count here is that inversion, so a replayed saving is
   accurate to ±1 token per item and not to the character.
2. **A newly-admitted item has no verdict.** When a policy makes items
   cheaper and the greedy refills, it admits items the original pack never
   served, which therefore nobody graded. They enter the denominator as
   unjudged and can only push the fraction down.
   :attr:`ReplayReport.admitted_ungraded_items` reports how many, so a
   fraction that fell because of them is not read as a fraction that fell
   because of the policy.
3. **A pointer is not a body.** When graduated disclosure demotes an item
   the caller cited helpful, this counts *zero* helpful tokens for it —
   the id was served, the substance was not. That makes the replayed
   fraction a lower bound on the policy, and it makes
   :attr:`ReplayReport.helpful_bodies_withheld` the number to read against
   the saving: it is the recall the policy costs, counted against the
   baseline, so a body the pack never served is not a body the policy took.
4. **Rank order is held fixed.** A width policy changes what the content
   floor measures and could in principle reorder a pack. The replay does
   not model that; it re-prices and re-admits, it does not re-rank. The
   one exception is :func:`replay_authority_rank`, which re-ranks served
   rows by a multiplier read from their own recorded fields and holds every
   unserved candidate's score fixed.

The verdict join is :func:`~trellis.retrieve.pack_value.collect_pack_verdicts`
and the event join is
:func:`~trellis.learning.pack_observations.join_pack_feedback` — the same
two functions ``analyze value`` uses, so both commands judge the same
servings. They do not price them alike: this baseline counts a disclosure
pointer, and every row of an index pack, as a pointer that delivers no
helpful tokens, while ``analyze value`` credits a cited pointer at its
pointer cost.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import structlog
from pydantic import Field

from trellis.classify.domain_resolution import normalise_domain
from trellis.core.base import TrellisModel
from trellis.core.reserved_doc_ids import is_capture_doc_id, is_sweep_shaped_capture
from trellis.feedback.attribution import is_sectioned_payload
from trellis.feedback.pack_rows import has_served_rows, served_rows_from_payload
from trellis.learning.pack_observations import (
    join_pack_events_with_coverage,
    join_pack_feedback,
)
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.retrieve.authority_rank import (
    AUTHORITY_BOOST_KEY,
    AuthorityRankConfig,
    multiplier_for,
    signals_of,
)
from trellis.retrieve.class_prior import (
    DEFAULT_SCOPE,
    PARENTS_AND_CHUNKS_SCOPE,
    ClassPriorConfig,
)
from trellis.retrieve.concentration import parent_id_of
from trellis.retrieve.disclosure import (
    POINTER_LABEL_MAX_CHARS,
    SESSION_DEDUP_POINTER_REPEAT_REASON,
)
from trellis.retrieve.effectiveness import _project_keys
from trellis.retrieve.excerpts import (
    DEFAULT_FLOOR_EXEMPT_ITEM_TYPES,
    EXCERPT_MAX_CHARS,
    count_substance_words,
    truncate_excerpt,
)
from trellis.retrieve.feedback_prior import (
    FEEDBACK_PRIOR_KEY,
    FeedbackPriorConfig,
    ItemEvidence,
    build_ledger,
    factor_for,
)
from trellis.retrieve.pack_value import MIN_ATTRIBUTED_PACKS, collect_pack_verdicts
from trellis.retrieve.strategies import GRAPH_STRATEGY_NAME
from trellis.schemas.document_metadata import document_form_of
from trellis.stores.base.event_log import EventType, scan_events
from trellis.stores.base.trace import as_utc

if TYPE_CHECKING:
    from trellis.stores.base.document import DocumentStore
    from trellis.stores.base.event_log import EventLog, ScanCoverage
    from trellis.stores.base.graph import GraphStore

logger = structlog.get_logger(__name__)

_DEFAULT_EVENT_LIMIT = 5000

#: Fixed characters a pointer spends beyond its label — the ellipsis, the
#: withheld-size note and the fetch hint, at the widest plausible size
#: rendering. Kept as a constant rather than re-deriving
#: :func:`~trellis.retrieve.disclosure.pointer_excerpt` because the replay
#: has no excerpt text to derive a label from (limit 1 above).
_POINTER_SCAFFOLD_CHARS = len(
    " … [+999.9k chars withheld — get_items fetches the source]"
)


def _chars_from_tokens(tokens: int) -> int:
    """Invert ``estimate_tokens``: ``len // 4 + 1`` back to a length.

    Returns the midpoint of the four-character bucket a token count came
    from, so the round trip is exact for the cap-bound items that dominate
    the corpus and off by at most two characters for the rest.
    """
    return max(0, tokens - 1) * 4 + 2


def _tokens_from_chars(chars: int) -> int:
    return chars // 4 + 1


@dataclass(frozen=True)
class ReplayPolicy:
    """A serving policy to price the window against.

    ``excerpt_max_chars``
        Uniform excerpt cap, the width lever. ``None`` leaves widths as
        served.
    ``body_items``
        Graduated-disclosure cut — items past this rank are priced as
        pointers. ``None`` disables graduation.
    ``max_items``
        Hard item ceiling. Items past it are *dropped*, not demoted, which
        is why :attr:`ReplayReport.helpful_items_dropped` is reported
        separately from ``helpful_bodies_withheld``.
    ``refill``
        Whether the greedy walk re-fills budget the policy freed. ``True``
        is what the shipped walk does and is therefore the honest default:
        a policy that makes items cheaper without an item ceiling does not
        produce a cheaper pack, it produces a wider one. Set ``False`` only
        to isolate the pricing effect from the admission effect.
    ``entity_requires_description``
        Substance arm: withhold a served graph entity whose stored node has
        no (or only a blank) ``description``. Priced by
        :func:`replay_substance`, never by :func:`replay_pack_value`.
    ``min_distinct_words``
        Substance arm: withhold a served item whose served text has fewer
        than this many distinct words
        (:func:`~trellis.retrieve.excerpts.count_substance_words`, the
        content floor's own measure). Priced by :func:`replay_substance`.

    The two substance arms are removal-only: they take servings out of a
    pack and never admit or re-rank anything, so they do not combine with
    the walk-re-running levers above.
    """

    excerpt_max_chars: int | None = None
    body_items: int | None = None
    max_items: int | None = None
    refill: bool = True
    entity_requires_description: bool = False
    min_distinct_words: int | None = None

    def __post_init__(self) -> None:
        if self.excerpt_max_chars is not None and self.excerpt_max_chars < 1:
            msg = f"excerpt_max_chars must be >= 1; got {self.excerpt_max_chars!r}"
            raise ValueError(msg)
        if self.body_items is not None and self.body_items < 1:
            msg = f"body_items must be >= 1; got {self.body_items!r}"
            raise ValueError(msg)
        if self.max_items is not None and self.max_items < 1:
            msg = f"max_items must be >= 1; got {self.max_items!r}"
            raise ValueError(msg)
        if self.min_distinct_words is not None and self.min_distinct_words < 1:
            msg = f"min_distinct_words must be >= 1; got {self.min_distinct_words!r}"
            raise ValueError(msg)
        if self.has_substance_arms:
            walk_levers = [
                name
                for name, given in (
                    ("excerpt_max_chars", self.excerpt_max_chars is not None),
                    ("body_items", self.body_items is not None),
                    ("max_items", self.max_items is not None),
                    ("no-refill", not self.refill),
                )
                if given
            ]
            if walk_levers:
                msg = (
                    "the substance arms (entity_requires_description, "
                    "min_distinct_words) are removal-only and cannot be "
                    f"combined with {', '.join(walk_levers)}, which re-run "
                    "the token walk"
                )
                raise ValueError(msg)

    @property
    def has_substance_arms(self) -> bool:
        """Whether either removal-only substance arm is set."""
        return self.entity_requires_description or self.min_distinct_words is not None

    def describe(self) -> str:
        """One-line rendering, for the report and the CLI header."""
        parts: list[str] = []
        if self.excerpt_max_chars is not None:
            parts.append(f"excerpt_max_chars={self.excerpt_max_chars}")
        if self.body_items is not None:
            parts.append(f"body_items={self.body_items}")
        if self.max_items is not None:
            parts.append(f"max_items={self.max_items}")
        if self.has_substance_arms:
            if self.entity_requires_description:
                parts.append("entity_requires_description")
            if self.min_distinct_words is not None:
                parts.append(f"min_distinct_words={self.min_distinct_words}")
            return ", ".join(parts)
        parts.append(f"refill={'on' if self.refill else 'off'}")
        return ", ".join(parts)


class ReplayArm(TrellisModel):
    """One priced arm of the replay — the window as served, or as it would be."""

    label: str = ""
    items: int = 0
    injected_tokens: int = 0
    helpful_tokens: int = 0
    unhelpful_tokens: int = 0
    unjudged_tokens: int = 0
    useful_token_fraction: float | None = None
    #: Items served with a full excerpt (equals ``items`` whenever
    #: graduation is off; on the baseline arm, ``items`` less the rows the
    #: event recorded in ``disclosure.pointer_item_ids``).
    body_items_served: int = 0
    #: Items served as a one-line pointer instead of an excerpt.
    pointer_items_served: int = 0


class ReplayReport(TrellisModel):
    """Baseline and counterfactual for one window, plus what the change costs.

    Read :attr:`counterfactual` only next to :attr:`helpful_bodies_withheld`
    and :attr:`helpful_items_dropped`. A policy can always raise the
    fraction by serving less; those two say what serving less lost. Both are
    deltas against :attr:`baseline`: replaying a pack under the policy it was
    served with reads zero for each.
    """

    window_days: int
    policy: str = ""
    #: **The ``n``.** Distinct flat packs that both joined a feedback event
    #: and were cited. Every ratio below is computed over exactly these.
    attributed_packs: int = 0
    min_attributed_packs: int = MIN_ATTRIBUTED_PACKS
    suppressed: bool = False
    suppressed_reason: str = ""

    baseline: ReplayArm = Field(default_factory=ReplayArm)
    counterfactual: ReplayArm = Field(default_factory=ReplayArm)

    #: ``counterfactual.injected_tokens / baseline.injected_tokens - 1``.
    token_delta: float | None = None
    #: Relative change in ``useful_token_fraction``. ``None`` when either
    #: arm is suppressed.
    fraction_delta: float | None = None

    # -- what the change cost ------------------------------------------
    #: Cited-helpful *servings* the as-served pack delivered as a body and
    #: the policy replaced with a pointer. A **delta against the baseline**:
    #: a serving the baseline already carried as a pointer (graduated
    #: disclosure, or an index-mode pack) had no body to lose and is not
    #: counted, so replaying a disclosed pack under the policy it was served
    #: with reads zero. The id stayed addressable; the substance did not
    #: arrive unfetched. Read it against :attr:`helpful_bodies_served`.
    helpful_bodies_withheld: int = 0
    #: Cited-helpful servings the as-served pack carried (body or pointer)
    #: and the policy removed from their pack entirely. A pointer counts: a
    #: dropped pointer is an id that is no longer addressable.
    helpful_items_dropped: int = 0
    #: Cited-helpful servings the as-served pack delivered as a body — the
    #: denominator for :attr:`helpful_bodies_withheld`. Smaller than
    #: :attr:`helpful_items_total` by the helpful servings the baseline
    #: already carried as pointers.
    helpful_bodies_served: int = 0
    #: Cited-helpful ``(pack, item)`` servings in the window, as a body or a
    #: pointer — the denominator for :attr:`helpful_items_dropped`.
    #:
    #: **Servings, not distinct items**, deliberately. One memory can be
    #: cited helpful in two packs and sit at rank 4 in one and rank 16 in
    #: the other; counting distinct ids would let the pack that served its
    #: body mask the pack that withheld it, and the cost column would read
    #: zero for a policy that had really withheld a body from a caller who
    #: wanted it. The question this answers is per delivery: in the pack
    #: that served it, did the caller get the substance?
    helpful_items_total: int = 0
    #: Items the counterfactual admitted that the original pack never
    #: served, and which therefore carry no verdict. They enter the
    #: denominator as unjudged and can only lower the fraction.
    admitted_ungraded_items: int = 0

    #: Packs the replay could not price — no ``budget_trace``, so the walk
    #: cannot be re-run. Excluded from both arms.
    packs_without_budget_trace: int = 0

    notes: list[str] = Field(default_factory=list)

    #: Non-empty only when both hold: the policy changes the form of at least
    #: one serving (a body the pack served is a pointer under the policy, or a
    #: pointer it served gets a body), and at least one replayed
    #: pack withheld items by session dedup (``rejected_items`` with a
    #: :data:`_SESSION_DEDUP_REASONS` reason). Replay cannot rebuild a
    #: session's dedup state, so for those sessions the counterfactual is
    #: not exact; see :func:`_session_dedup_note`. Kept apart from
    #: :attr:`notes` so that list is unchanged.
    session_dedup_note: str = ""

    estimator: str = "estimate_4_chars_per_token"


#: ``rejected_items[].reason`` values that mean session dedup withheld the
#: row: ``session_dedup`` (before the walk) and
#: ``session_dedup_pointer_repeat`` (after disclosure, written by builds that
#: withhold an unchanged item a session saw only as a pointer, #1426).
_SESSION_DEDUP_REASONS = frozenset({"session_dedup", "session_dedup_pointer_repeat"})


def _has_session_dedup(payload: Mapping[str, Any]) -> bool:
    """Whether this pack's own ``rejected_items`` records a session-dedup row."""
    rows = payload.get("rejected_items")
    if not isinstance(rows, list):
        return False
    return any(
        isinstance(row, Mapping) and row.get("reason") in _SESSION_DEDUP_REASONS
        for row in rows
    )


def _session_dedup_note(
    *, dedup_packs: int, newly_pointer: int, newly_body: int
) -> str:
    """The caveat for a form-changing policy over session-deduped packs.

    Whether a later pack in a session withholds an unchanged item depends on
    the form an earlier pack in that session served it in. The hash recorded
    is the content's in either form (#1426); what differs is the rule. Seen
    with a body, the item is suppressed from then on (``session_dedup``).
    Seen only as a pointer, it is served once more if it gets a body, and
    withheld if it would be a pointer again
    (``session_dedup_pointer_repeat``). The replay re-prices each pack
    against what the session actually served, so a policy that changes an
    earlier serving's form leaves it unable to say what a later pack would
    have withheld. The error has no fixed sign, and the second direction can
    err both ways by itself:

    - A served pointer the policy gives a body would be suppressed in later
      packs, which the replay counts as served (over-count).
    - A served body the policy makes a pointer would no longer be
      suppressed later: it comes back with a body where it lands in the
      bodies (under-count; the recorded pack withheld it, so the replay has
      no row to serve). And a later serving the policy makes a pointer, of
      an item the session saw only as a pointer, would be withheld while the
      replay counts it as served (over-count).

    A serving the policy drops or newly admits changes no served form and
    does not set the note.

    An empty note is not proof the count is exact. The trigger reads only
    the replayed packs' own ``rejected_items``, so two sessions leave it
    unset: one whose pack session dedup emptied (it served nothing, earned
    no verdict and is not replayed), and one whose only dedup effect was a
    pointer upgraded to a body, which writes no rejected row.
    """
    if not (dedup_packs and (newly_pointer or newly_body)):
        return ""
    return (
        f"{newly_pointer} serving(s) the packs served with a body are pointers "
        f"under this policy, {newly_body} serving(s) they served as a pointer "
        f"get a body, and {dedup_packs} replayed pack(s) withheld items "
        "by session dedup. Replay cannot rebuild a session's dedup state: what "
        "a later pack in the session withholds depends on the form earlier "
        "packs served each item in, which this policy changes. For those "
        "sessions the counterfactual's items and tokens are an estimate, not "
        "a count, and may be off in either direction."
    )


def _pointer_chars(title: str | None) -> int:
    """Characters a pointer for an item with this title would occupy.

    An item with no recorded ``title`` falls back to the first clause of
    its excerpt, which fills the label budget for any excerpt longer than
    it — the overwhelming majority (the corpus median excerpt is 432
    characters). Assuming a full label there is therefore accurate rather
    than merely conservative, and where it is not, it over-states the
    pointer's cost and under-states the saving.

    Only for a row the pack did not serve as a pointer: one it did is priced
    at its recorded charge (:attr:`_Candidate.served_as_pointer`).
    """
    label = (
        min(len(title.strip()), POINTER_LABEL_MAX_CHARS)
        if isinstance(title, str) and title.strip()
        else POINTER_LABEL_MAX_CHARS
    )
    return label + _POINTER_SCAFFOLD_CHARS


@dataclass(frozen=True)
class _Candidate:
    item_id: str
    #: What the pack paid for the item: ``budget_trace[].item_tokens``, which
    #: graduated disclosure re-prices to the pointer after the walk.
    served_tokens: int
    #: What the walk charged it (``budget_trace[].walk_tokens`` when the
    #: builder recorded one, else ``item_tokens``). Every counterfactual that
    #: re-runs the walk sums this, because a ``max_items``-cut candidate is
    #: priced at the walk's charge too and the two must not be mixed.
    walk_tokens: int
    included: bool
    verdict: str
    title: str | None
    #: The pack served this row as a graduated-disclosure pointer, so
    #: ``served_tokens`` is the pointer's exact cost rather than a body's.
    served_as_pointer: bool = False
    #: The walk admitted and charged this row, then a later gate withheld it
    #: (``budget_trace[].withheld``, #1426: an unchanged item the session had
    #: only as a pointer, about to be a pointer again). Every re-run of the
    #: walk spends its ``walk_tokens``; it is served only where the
    #: counterfactual would give it a body (:func:`_graduate`).
    withheld_after_walk: bool = False


def _candidates(
    payload: Mapping[str, Any], verdicts: tuple[set[str], set[str]]
) -> list[_Candidate] | str:
    """Every candidate that reached the token walk, in walk order.

    The ``_UNMODELLED_REASONS`` tag instead when the walk cannot be re-run
    from the event: ``no_budget_trace`` when it recorded none, or
    ``trace_unreadable`` when a step's token charge is missing, fractional,
    ``nan`` or ``inf``. A corrupt charge refuses the pack rather than
    aborting the replay (``int()`` of ``inf`` raises) or being replayed as a
    different number.
    """
    trace = payload.get("budget_trace")
    if not isinstance(trace, list) or not trace:
        return "no_budget_trace"
    helpful, unhelpful = verdicts
    pointer_ids = _served_pointer_ids(payload)
    # The caller passes a flat pack it already screened for sectioned and
    # withheld packs, so this read applies neither policy again.
    meta = {
        served.item_id: served.row
        for served in served_rows_from_payload(
            "", payload, include_sectioned=True, include_holdout=True
        )
        if served.item_id
    }
    out: list[_Candidate] = []
    for step in trace:
        if not isinstance(step, Mapping):
            continue
        item_id = step.get("item_id")
        if not isinstance(item_id, str) or not item_id:
            continue
        tokens = _int_or_none(step.get("item_tokens"))
        # ``walk_tokens`` is absent unless the builder re-priced the step, and
        # then the walk charged ``item_tokens``; present-but-unreadable is
        # refused, not read as absent.
        raw_walk = step.get("walk_tokens")
        walk = tokens if raw_walk is None else _int_or_none(raw_walk)
        if tokens is None or walk is None:
            return "trace_unreadable"
        # A step a post-walk gate withheld (#1426) names its reason; one that
        # carries the key with anything but a reason is refused, not guessed.
        withheld_reason = step.get("withheld")
        if withheld_reason is not None and (
            not isinstance(withheld_reason, str) or not withheld_reason
        ):
            return "trace_unreadable"
        title = meta.get(item_id, {}).get("title")
        out.append(
            _Candidate(
                item_id=item_id,
                served_tokens=tokens,
                walk_tokens=walk,
                included=bool(step.get("included")),
                verdict=(
                    "helpful"
                    if item_id in helpful
                    else "unhelpful"
                    if item_id in unhelpful
                    else "unjudged"
                ),
                title=title if isinstance(title, str) else None,
                served_as_pointer=(
                    item_id in pointer_ids and bool(step.get("included"))
                ),
                withheld_after_walk=(
                    withheld_reason is not None and not step.get("included")
                ),
            )
        )
    return out


def _price(
    candidates: list[_Candidate],
    *,
    max_tokens: int,
    policy: ReplayPolicy,
    index_pack: bool = False,
) -> tuple[list[tuple[_Candidate, int, bool]], int]:
    """Re-run the walk under ``policy``.

    Returns ``(served, admitted_ungraded)`` where each served entry is
    ``(candidate, tokens_charged, is_pointer)``. An ``index_pack`` is all
    pointers by construction and exempt from graduation, as the builder
    exempts it: every admitted row stays a pointer at its recorded charge, so
    the counterfactual and the baseline agree on what the pack served.
    """
    pool = candidates
    if policy.max_items is not None:
        pool = pool[: policy.max_items]

    def body_tokens(candidate: _Candidate) -> int:
        chars = _chars_from_tokens(candidate.walk_tokens)
        # An index line carries no excerpt, so a width cap has nothing to cut.
        if policy.excerpt_max_chars is not None and not index_pack:
            chars = min(chars, policy.excerpt_max_chars)
        return _tokens_from_chars(chars)

    # Admission. With refill on, the greedy re-runs against the new prices
    # and takes whatever fits; with it off, the pack keeps exactly the
    # items it originally served, so the pricing effect is isolated.
    admitted: list[_Candidate] = []
    if policy.refill:
        total = 0
        for candidate in pool:
            tokens = body_tokens(candidate)
            if total + tokens > max_tokens:
                break
            total += tokens
            admitted.append(candidate)
    else:
        admitted = [candidate for candidate in pool if candidate.included]

    # Graduation is priced after admission, exactly as the builder applies
    # it after the walk — see :mod:`trellis.retrieve.disclosure`. A row the
    # walk charged and a post-walk gate withheld (#1426) is withheld again
    # where graduation makes it a pointer, and graduation then re-runs
    # without it, as the builder re-runs disclosure; where the policy gives
    # it a body it is served, as the builder would have served it.
    served = _graduate(admitted, policy, body_tokens, index_pack=index_pack)
    if any(candidate.withheld_after_walk for candidate in admitted):
        admitted = [
            candidate
            for candidate, _, is_pointer in served
            if not (candidate.withheld_after_walk and is_pointer)
        ]
        served = _graduate(admitted, policy, body_tokens, index_pack=index_pack)

    admitted_ungraded = sum(1 for c, _, _ in served if not c.included)
    return served, admitted_ungraded


def _graduate(
    admitted: list[_Candidate],
    policy: ReplayPolicy,
    body_tokens: Callable[[_Candidate], int],
    *,
    index_pack: bool,
) -> list[tuple[_Candidate, int, bool]]:
    """Price ``admitted`` under ``policy``'s graduated-disclosure cut."""
    served: list[tuple[_Candidate, int, bool]] = []
    for index, candidate in enumerate(admitted):
        tokens = body_tokens(candidate)
        if index_pack:
            served.append((candidate, tokens, True))
            continue
        if policy.body_items is not None and index >= policy.body_items:
            if candidate.withheld_after_walk:
                # The builder withheld it because disclosure made it a
                # pointer, so its pointer is shorter than its body; the
                # estimate below cannot see that (it has no served title).
                served.append((candidate, 0, True))
                continue
            # A row the pack itself served as a pointer is priced at what it
            # paid: the replay has no excerpt to rebuild the label from, and
            # the estimate runs about two tokens over, which would make a
            # policy the pack was served with read as a saving. Only a row the
            # policy newly demotes is estimated, and so is a pointer whose
            # record shows no saving (charged at its body price, as a pack
            # that carries no ``walk_tokens`` or a hand-built one does).
            pointer = (
                candidate.served_tokens
                if candidate.served_as_pointer
                and candidate.served_tokens < candidate.walk_tokens
                else _tokens_from_chars(_pointer_chars(candidate.title))
            )
            if pointer < tokens:
                served.append((candidate, pointer, True))
                continue
        served.append((candidate, tokens, False))
    return served


def _arm(label: str, served: list[tuple[_Candidate, int, bool]]) -> ReplayArm:
    injected = sum(tokens for _, tokens, _ in served)
    # A pointer delivers an id, not substance: a cited-helpful item served
    # as a pointer contributes nothing to the numerator. That makes the
    # arm a lower bound on the policy rather than a flattering estimate.
    helpful = sum(
        tokens
        for candidate, tokens, is_pointer in served
        if candidate.verdict == "helpful" and not is_pointer
    )
    unhelpful = sum(
        tokens
        for candidate, tokens, is_pointer in served
        if candidate.verdict == "unhelpful" and not is_pointer
    )
    return ReplayArm(
        label=label,
        items=len(served),
        injected_tokens=injected,
        helpful_tokens=helpful,
        unhelpful_tokens=unhelpful,
        unjudged_tokens=injected - helpful - unhelpful,
        useful_token_fraction=(round(helpful / injected, 4) if injected else None),
        body_items_served=sum(1 for _, _, is_pointer in served if not is_pointer),
        pointer_items_served=sum(1 for _, _, is_pointer in served if is_pointer),
    )


def replay_pack_value(  # noqa: PLR0915 - one pass over the packs, one tally
    event_log: EventLog,
    *,
    policy: ReplayPolicy,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
) -> ReplayReport:
    """Price one window as served and as ``policy`` would have served it.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``.
        policy: The counterfactual serving policy.
        days: Look-back window, matching ``trellis analyze value``.
        limit: Per-event-type scan limit.

    Returns:
        A :class:`ReplayReport`. Ratios are ``None`` — never ``0.0`` — when
        the attributed sample is below
        :data:`~trellis.retrieve.pack_value.MIN_ATTRIBUTED_PACKS`, so a
        refused ratio cannot be read as a measured zero.

    Raises:
        ValueError: ``policy`` sets a substance arm. They are removal-only
            and are priced by :func:`replay_substance`; ignoring them here
            would report a policy that removed nothing.
    """
    if policy.has_substance_arms:
        msg = "substance arms are priced by replay_substance, not replay_pack_value"
        raise ValueError(msg)
    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload) and not is_sectioned_payload(payload)
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    baseline_served: list[tuple[_Candidate, int, bool]] = []
    counter_served: list[tuple[_Candidate, int, bool]] = []
    admitted_ungraded = 0
    no_trace = 0
    # Keyed by ``(pack_id, item_id)`` — see ``helpful_items_total``.
    helpful_servings: set[tuple[str, str]] = set()
    # The subset the as-served pack delivered as a body: what a policy can
    # withhold. A pointer the baseline already carried has no body to lose.
    helpful_body_servings: set[tuple[str, str]] = set()
    counter_body_servings: set[tuple[str, str]] = set()
    counter_served_servings: set[tuple[str, str]] = set()
    # Every verdict, not only helpful: what ``session_dedup_note`` checks.
    baseline_body_servings: set[tuple[str, str]] = set()
    baseline_pointer_servings: set[tuple[str, str]] = set()
    counter_pointer_servings: set[tuple[str, str]] = set()
    dedup_packs = 0

    for pack_id in attributed:
        payload = flat_packs[pack_id]
        pack_verdicts = (
            helpful_by_pack.get(pack_id, set()),
            unhelpful_by_pack.get(pack_id, set()),
        )
        candidates = _candidates(payload, pack_verdicts)
        if isinstance(candidates, str):
            no_trace += 1
            continue
        # A refilling policy walks the recorded budget, so a pack whose budget
        # is absent or unreadable is refused like one with no trace. Walking 0
        # instead would empty the pack and read as a policy that serves
        # nothing. Without refill the budget is never consulted.
        max_tokens = _walk_budget(payload)
        if max_tokens is None and policy.refill:
            no_trace += 1
            continue
        helpful_servings |= {
            (pack_id, c.item_id)
            for c in candidates
            if c.included and c.verdict == "helpful"
        }
        # What was served as a pointer delivered an id, not substance, so the
        # baseline marks it the way ``_price`` marks the counterfactual's.
        index_pack = _is_index_pack(payload)
        as_pointer = (
            frozenset(c.item_id for c in candidates if c.included)
            if index_pack
            else _served_pointer_ids(payload)
        )
        baseline_served.extend(
            (c, c.served_tokens, c.item_id in as_pointer)
            for c in candidates
            if c.included
        )
        helpful_body_servings |= {
            (pack_id, c.item_id)
            for c in candidates
            if c.included and c.verdict == "helpful" and c.item_id not in as_pointer
        }
        baseline_body_servings |= {
            (pack_id, c.item_id)
            for c in candidates
            if c.included and c.item_id not in as_pointer
        }
        baseline_pointer_servings |= {
            (pack_id, c.item_id)
            for c in candidates
            if c.included and c.item_id in as_pointer
        }
        dedup_packs += _has_session_dedup(payload)
        served, ungraded = _price(
            candidates, max_tokens=max_tokens or 0, policy=policy, index_pack=index_pack
        )
        counter_served.extend(served)
        admitted_ungraded += ungraded
        counter_served_servings |= {(pack_id, c.item_id) for c, _, _ in served}
        counter_body_servings |= {
            (pack_id, c.item_id) for c, _, is_pointer in served if not is_pointer
        }
        counter_pointer_servings |= {
            (pack_id, c.item_id) for c, _, is_pointer in served if is_pointer
        }

    attributed_packs = len(attributed) - no_trace
    thin = attributed_packs < MIN_ATTRIBUTED_PACKS
    baseline = _arm("as served", baseline_served)
    counterfactual = _arm(policy.describe(), counter_served)
    if thin:
        baseline.useful_token_fraction = None
        counterfactual.useful_token_fraction = None

    withheld = len(
        (helpful_body_servings & counter_served_servings) - counter_body_servings
    )
    dropped = len(helpful_servings - counter_served_servings)

    report = ReplayReport(
        window_days=days,
        policy=policy.describe(),
        attributed_packs=attributed_packs,
        suppressed=thin,
        suppressed_reason="below_min_attributed_packs" if thin else "",
        baseline=baseline,
        counterfactual=counterfactual,
        token_delta=(
            round(counterfactual.injected_tokens / baseline.injected_tokens - 1.0, 4)
            if baseline.injected_tokens
            else None
        ),
        fraction_delta=(
            round(
                counterfactual.useful_token_fraction / baseline.useful_token_fraction
                - 1.0,
                4,
            )
            if baseline.useful_token_fraction and counterfactual.useful_token_fraction
            else None
        ),
        helpful_bodies_withheld=withheld,
        helpful_items_dropped=dropped,
        helpful_bodies_served=len(helpful_body_servings),
        helpful_items_total=len(helpful_servings),
        admitted_ungraded_items=admitted_ungraded,
        packs_without_budget_trace=no_trace,
        notes=_notes(
            thin=thin,
            attributed_packs=attributed_packs,
            admitted_ungraded=admitted_ungraded,
            withheld=withheld,
            dropped=dropped,
            no_trace=no_trace,
        ),
        session_dedup_note=_session_dedup_note(
            dedup_packs=dedup_packs,
            # A body the pack served that the policy serves as a pointer.
            newly_pointer=len(counter_pointer_servings & baseline_body_servings),
            # A pointer the pack served that the policy serves with a body.
            newly_body=len(counter_body_servings & baseline_pointer_servings),
        ),
    )
    logger.debug(
        "pack_value_replayed",
        window_days=days,
        policy=policy.describe(),
        attributed_packs=attributed_packs,
        token_delta=report.token_delta,
        fraction_delta=report.fraction_delta,
    )
    return report


def _notes(
    *,
    thin: bool,
    attributed_packs: int,
    admitted_ungraded: int,
    withheld: int,
    dropped: int,
    no_trace: int,
) -> list[str]:
    """Caveats that travel with the numbers, in both output formats."""
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations: only "
            "the serving policy differs. Excerpt lengths are inverted from "
            "estimated_tokens (~4 chars/token), so per-item costs are accurate "
            "to about one token."
        ),
    ]
    if thin:
        notes.append(
            f"Ratios suppressed: {attributed_packs} attributed pack(s) is "
            f"below the {MIN_ATTRIBUTED_PACKS}-pack minimum."
        )
    if admitted_ungraded:
        notes.append(
            f"{admitted_ungraded} item(s) the counterfactual admitted were "
            "never served originally, so nobody graded them; they enter as "
            "unjudged and can only lower the counterfactual fraction."
        )
    if withheld:
        notes.append(
            f"{withheld} cited-helpful serving(s) were served as a body and "
            "would be a pointer under this policy. Their id stays "
            "addressable via get_items; their substance would not arrive "
            "unfetched, and they contribute zero helpful tokens in the "
            "counterfactual."
        )
    if dropped:
        notes.append(
            f"{dropped} cited-helpful serving(s) were removed from the pack "
            "entirely by the item ceiling — not demoted, dropped."
        )
    if no_trace:
        notes.append(
            f"{no_trace} attributed pack(s) carry no usable budget_trace or "
            "token budget and could not be re-priced; they are excluded from "
            "both arms."
        )
    return notes


class ClassPriorReplayReport(TrellisModel):
    """What :mod:`trellis.retrieve.class_prior` would have cost or saved,
    replayed over packs already served.

    Unlike :class:`ReplayReport`, this never re-runs the token-budget walk.
    ``PACK_ASSEMBLED.budget_trace[]`` records a tokens-and-``included``
    triple for *every* candidate the walk saw, served or not, but only a
    served item's ``injected_items[]`` row carries the ``document_form``
    and ``strategy_source`` this rule matches on — a candidate the walk
    rejected on tokens alone leaves no trace of either. So the population
    here is servings the original pack actually served, counted per
    ``(pack_id, item_id)``, the same convention
    :attr:`ReplayReport.helpful_items_total` uses; see ``notes`` for what
    that forecloses.
    """

    window_days: int
    #: ``mode=... forms=... axes=...``, from the
    #: :class:`~trellis.retrieve.class_prior.ClassPriorConfig` replayed.
    applied_config: str = ""
    attributed_packs: int = 0
    #: Servings whose ``document_form`` and axis (``strategy_source``) both
    #: matched ``config`` — the population every count below is drawn from,
    #: including the ``still_served_by_other_axis`` subset that withhold
    #: would not actually remove.
    matched_servings: int = 0
    #: Matched servings cited helpful whose id carries no dedup copy on an
    #: axis outside ``config.axes`` — these would no longer be served.
    #: Excludes ``still_served_by_other_axis``.
    helpful_lost: int = 0
    #: Matched servings cited unhelpful under the same exclusion — the
    #: removals the rule is for. Excludes ``still_served_by_other_axis``.
    unhelpful_removed: int = 0
    #: The gross token cost of every matched serving counted in
    #: ``helpful_lost`` or ``unhelpful_removed``, summed. Not a repriced
    #: pack — see ``notes``. A serving in ``still_served_by_other_axis``
    #: contributes nothing here: withhold frees none of its tokens.
    tokens_freed: int = 0
    #: Matched servings for which the off pack's own ``rejected_items`` has
    #: a dedup row for a copy of the same id on an axis outside
    #: ``config.axes`` (the shape :mod:`trellis.retrieve.withholding` calls
    #: a non-absence). The gate is axis-scoped: withholding the
    #: configured-axis copy lets that other copy win dedup and may still
    #: serve the id, so none of these count as removed, as a token saving,
    #: or as a helpful/unhelpful loss. Under budget pressure that other
    #: copy can still miss the cut, so this count is an upper bound on
    #: survivals, not a tally of them.
    still_served_by_other_axis: int = 0
    #: How many ``matched_servings`` matched only through their *parent's*
    #: form (``scope="parents_and_chunks"``): the chunk's own row carried no
    #: ``document_form``. Zero under the default scope.
    matched_via_parent: int = 0
    #: Servings on a configured axis with no ``document_form`` of their own
    #: whose id is a chunk id, looked up in the document store to find a
    #: parent form — every serving the chunk scope had to resolve. A
    #: non-chunk id is never looked up (serving does not resolve one through
    #: a parent either). Zero under the default scope, which never looks
    #: anything up.
    parent_lookups: int = 0
    #: Lookups that reached a parent carrying a ``document_form`` (any form,
    #: whether or not it is in ``config.forms``).
    parent_form_resolved: int = 0
    #: Lookups that could not be answered: the parent's row is no longer in
    #: the store (a chunk whose own row is gone is still looked up through
    #: its id's prefix), the store raised, or no store was supplied. Not
    #: matched; ``matched_servings`` is a floor by this much.
    #: The remainder of ``parent_lookups`` reached a parent with no form.
    parent_form_unresolved: int = 0

    notes: list[str] = Field(default_factory=list)


def _is_chunk_id(item_id: str) -> bool:
    """Whether ``item_id`` is a ``<parent>#chunk-N`` row id.

    Deferred import, as in
    :func:`trellis.retrieve.concentration.parent_id_of`: ``trellis.ingest_corpus``
    imports back into ``trellis.retrieve``.
    """
    from trellis.ingest_corpus.models import is_chunk_doc_id  # noqa: PLC0415

    return is_chunk_doc_id(item_id)


class _ParentFormLookup:
    """Resolve a served chunk's parent form through the document store.

    ``PACK_ASSEMBLED.injected_items[]`` rows carry the item's own
    ``document_form`` but never its parent's, so a historical chunk serving
    has to be looked up: the stored row's parent id, then that parent row's
    ``document_form``. The parent id is read as serving reads it
    (:func:`trellis.retrieve.concentration.parent_id_of`, behind
    :func:`trellis.retrieve.parent_verdicts.parent_document_form`): the row's
    ``parent_doc_id``, else the chunk id's own prefix, which is also all a
    chunk whose own row is gone has left. The caller looks up
    only chunk ids, the same guard serving's cache applies. One ``get`` per
    distinct item and one per distinct parent, memoized, so a chunk served in
    forty packs costs the same as one served once. A store that raises is
    caught whole, as the serve-time cache does: one unreadable row must not
    abort a measurement, and the miss is counted as unresolved rather than
    hidden.
    """

    RESOLVED = "resolved"
    UNRESOLVED = "unresolved"
    NO_FORM = "no_form"

    def __init__(self, document_store: DocumentStore | None) -> None:
        self._store = document_store
        self._by_item: dict[str, tuple[str, str | None]] = {}
        self._parent_form: dict[str, str | None] = {}

    def lookup(self, item_id: str) -> tuple[str, str | None]:
        """``(outcome, parent_form)`` for one served chunk id."""
        if self._store is None:
            return self.UNRESOLVED, None
        if item_id not in self._by_item:
            try:
                self._by_item[item_id] = self._resolve(self._store, item_id)
            except Exception:
                logger.warning("class_prior_replay_parent_lookup_failed")
                self._by_item[item_id] = (self.UNRESOLVED, None)
        return self._by_item[item_id]

    def _resolve(self, store: DocumentStore, item_id: str) -> tuple[str, str | None]:
        doc = store.get(item_id)
        # A chunk row since deleted still names its parent through its id, the
        # fallback serving takes for a row with no ``parent_doc_id``: serving
        # never needed the chunk's own row, only the parent's.
        metadata = doc.get("metadata") if doc is not None else None
        parent_id = parent_id_of(
            item_id, metadata if isinstance(metadata, dict) else None
        )
        if parent_id == item_id:
            return (self.UNRESOLVED if doc is None else self.NO_FORM), None
        if parent_id not in self._parent_form:
            parent = store.get(parent_id)
            if parent is None:
                return self.UNRESOLVED, None
            parent_meta = parent.get("metadata")
            self._parent_form[parent_id] = document_form_of(
                parent_meta if isinstance(parent_meta, dict) else None
            )
        form = self._parent_form[parent_id]
        if form is None:
            return self.NO_FORM, None
        return self.RESOLVED, form


def _class_prior_notes(
    *,
    matched_servings: int,
    mode_is_off: bool,
    saw_document_form: bool,
    still_served_by_other_axis: int,
    chunk_scope: bool = False,
    has_document_store: bool = True,
    matched_via_parent: int = 0,
    parent_lookups: int = 0,
    parent_form_resolved: int = 0,
    parent_form_unresolved: int = 0,
) -> list[str]:
    """Caveats that travel with the class-prior counts."""
    if mode_is_off:
        return [
            (
                'mode is "off": the counterfactual is identical to the '
                "baseline by construction, so every count above is zero."
            ),
        ]
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations. "
            "This arm classifies and counts already-served items; it does "
            "not re-run the token-budget walk, so tokens_freed is the "
            "gross cost of the matched servings, not a repriced pack. It "
            "cannot say which item the freed budget would have admitted "
            "instead, and it cannot grade one, because that item was "
            "never served and nobody rated it."
        ),
    ]
    if matched_servings == 0:
        if not saw_document_form:
            notes.append(
                "No served item in the window carries a document_form at "
                "all, so every count above is zero because there is no "
                "history yet for this rule to grade, not because the rule "
                "found nothing to do."
            )
        else:
            notes.append(
                "No served item in the window matched config.forms on an "
                "axis in config.axes, so every count above is zero because "
                "nothing was eligible, not because the rule found nothing "
                "to do."
            )
    if still_served_by_other_axis:
        notes.append(
            f"{still_served_by_other_axis} matched serving(s) are not "
            "counted as removed, as freed tokens, or as a helpful/unhelpful "
            "loss: the gate is axis-scoped, and the off pack's own "
            "rejected_items has a dedup row for a copy of the same id on "
            "an axis outside config.axes, which withhold may still serve. "
            "Under budget pressure that copy can miss the cut, so this "
            "count is an upper bound on survivals, not a tally of them. "
            "See still_served_by_other_axis."
        )
    if chunk_scope:
        if not has_document_store:
            notes.append(
                'scope is "parents_and_chunks" but no document store was '
                "supplied, so no chunk's parent could be looked up: "
                f"{parent_form_unresolved} chunk serving(s) with no form of "
                "their own were left unresolved and counted as not matched. "
                "The counts above are parents only."
            )
        else:
            notes.append(
                'scope is "parents_and_chunks". Historical PACK_ASSEMBLED '
                "rows carry no chunk form, so each chunk-id serving on a "
                "configured axis with no document_form of its own was "
                "resolved through the document store: the stored row's "
                "parent_doc_id (else the chunk id's own prefix, as serving "
                "reads it), then that parent's document_form. This reads the "
                "store as it is now, not as it was at serving time. "
                f"{parent_lookups} serving(s) were looked up; "
                f"{parent_form_resolved} reached a parent with a form and "
                f"{parent_form_unresolved} could not be resolved (parent "
                "no longer stored, or a store error), counted as not "
                f"matched; {matched_via_parent} of the matched servings "
                "matched only through their parent. The rest of the lookups "
                "reached a parent with no form."
            )
    return notes


def _dedup_copy_outside_axes(
    item_id: str,
    rejected_rows: list[Mapping[str, Any]],
    axes: frozenset[str] | set[str],
) -> bool:
    """``True`` when the pack's own dedup shows another axis's copy of
    ``item_id`` losing to the copy on one of ``axes``.

    Withholding the ``axes`` copy removes it from dedup's contest, so that
    losing copy — on an axis outside ``axes`` — would win instead and the id
    would still be served. A gate scoped to some axes therefore cannot count
    such an id as removed (see ``trellis.retrieve.withholding``'s
    ``NON_ABSENCE_REASONS`` treatment of the same ``dedup`` row): only a
    ``dedup`` rejection on an axis the gate does not touch means the id
    survives; any other reason, or a loser inside ``axes``, says nothing
    about what withhold would do.
    """
    return any(
        r.get("item_id") == item_id
        and r.get("reason") == "dedup"
        and isinstance(r.get("strategy_source"), str)
        and r["strategy_source"] not in axes
        for r in rejected_rows
    )


@dataclass
class _ClassPriorTally:
    """Running counts for one :func:`replay_class_prior` pass."""

    matched_servings: int = 0
    helpful_lost: int = 0
    unhelpful_removed: int = 0
    tokens_freed: int = 0
    still_served_by_other_axis: int = 0
    matched_via_parent: int = 0
    parent_lookups: int = 0
    parent_form_resolved: int = 0
    parent_form_unresolved: int = 0
    saw_document_form: bool = False


def _tally_class_prior_pack(
    rows: list[Mapping[str, Any]],
    *,
    rejected_rows: list[Mapping[str, Any]],
    helpful: set[str],
    unhelpful: set[str],
    config: ClassPriorConfig,
    lookup: _ParentFormLookup,
    tally: _ClassPriorTally,
    removed_ids: set[str] | None = None,
) -> None:
    """Fold one attributed pack's served rows into ``tally``.

    ``removed_ids``, when given, also receives the id of every serving the
    rule would remove (a match with no copy surviving on another axis), so a
    caller combining this rule with another counts a serving both remove
    once. Counting is unchanged whether or not it is given.

    A row is judged under its own ``document_form``; only when it has none,
    ``config.scope`` is ``"parents_and_chunks"``, the row is on a configured
    axis and its id is a chunk id is its parent's form looked up (see
    :class:`_ParentFormLookup`). The default scope never reaches ``lookup``.
    """
    chunk_scope = config.scope == PARENTS_AND_CHUNKS_SCOPE
    for row in rows:
        item_id = row["item_id"]
        form = row.get("document_form")
        axis = row.get("strategy_source")
        on_axis = isinstance(axis, str) and axis in config.axes
        via_parent = False
        if isinstance(form, str):
            tally.saw_document_form = True
        elif chunk_scope and on_axis and _is_chunk_id(item_id):
            # Only a chunk id resolves through a parent, whatever axis or
            # item_type served it (the semantic axis writes "vector" rows):
            # serving's rule, so replay prices what serving would withhold.
            tally.parent_lookups += 1
            outcome, parent_form = lookup.lookup(item_id)
            if outcome == _ParentFormLookup.RESOLVED:
                tally.parent_form_resolved += 1
                tally.saw_document_form = True
                form, via_parent = parent_form, True
            elif outcome == _ParentFormLookup.UNRESOLVED:
                tally.parent_form_unresolved += 1
        if not (on_axis and isinstance(form, str) and form in config.forms):
            continue
        tally.matched_servings += 1
        if via_parent:
            tally.matched_via_parent += 1
        if _dedup_copy_outside_axes(item_id, rejected_rows, config.axes):
            tally.still_served_by_other_axis += 1
            continue
        if removed_ids is not None:
            removed_ids.add(item_id)
        raw_tokens = row.get("estimated_tokens")
        if isinstance(raw_tokens, int | float):
            tally.tokens_freed += int(raw_tokens)
        if item_id in helpful:
            tally.helpful_lost += 1
        elif item_id in unhelpful:
            tally.unhelpful_removed += 1


def replay_class_prior(
    event_log: EventLog,
    *,
    config: ClassPriorConfig,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    document_store: DocumentStore | None = None,
) -> ClassPriorReplayReport:
    """Price :mod:`trellis.retrieve.class_prior` over a window already served.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``.
        config: The :class:`~trellis.retrieve.class_prior.ClassPriorConfig`
            to replay — typically
            :func:`~trellis.retrieve.class_prior.resolve_class_prior_config`'s
            result, so the arm matches whatever the gate would actually do.
        days: Look-back window, matching ``trellis analyze value``.
        limit: Per-event-type scan limit.
        document_store: Read only under ``config.scope ==
            "parents_and_chunks"``, to find the parent form of a served
            item whose row carries none (historical events record no chunk
            form). Without one, those servings are counted as unresolved.

    Returns:
        A :class:`ClassPriorReplayReport`. See its docstring and ``notes``
        for what this arm cannot measure.
    """
    mode_is_off = config.mode == "off" or not config.forms or not config.axes
    chunk_scope = config.scope == PARENTS_AND_CHUNKS_SCOPE
    applied_config = (
        f"mode={config.mode} forms={sorted(config.forms)} axes={sorted(config.axes)}"
    )
    if config.scope != DEFAULT_SCOPE:
        applied_config += f" scope={config.scope}"
    parent_lookup = _ParentFormLookup(document_store)
    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload) and not is_sectioned_payload(payload)
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    tally = _ClassPriorTally()
    if not mode_is_off:
        for pack_id in attributed:
            payload = flat_packs[pack_id]
            rows = [
                served.row
                for served in served_rows_from_payload(
                    pack_id, payload, include_sectioned=False, include_holdout=True
                )
                if served.item_id is not None
            ]
            if not rows:
                continue
            _tally_class_prior_pack(
                rows,
                rejected_rows=[
                    r
                    for r in (payload.get("rejected_items") or [])
                    if isinstance(r, Mapping)
                ],
                helpful=helpful_by_pack.get(pack_id, set()),
                unhelpful=unhelpful_by_pack.get(pack_id, set()),
                config=config,
                lookup=parent_lookup,
                tally=tally,
            )

    report = ClassPriorReplayReport(
        window_days=days,
        applied_config=applied_config,
        attributed_packs=len(attributed),
        matched_servings=tally.matched_servings,
        helpful_lost=tally.helpful_lost,
        unhelpful_removed=tally.unhelpful_removed,
        tokens_freed=tally.tokens_freed,
        still_served_by_other_axis=tally.still_served_by_other_axis,
        matched_via_parent=tally.matched_via_parent,
        parent_lookups=tally.parent_lookups,
        parent_form_resolved=tally.parent_form_resolved,
        parent_form_unresolved=tally.parent_form_unresolved,
        notes=_class_prior_notes(
            matched_servings=tally.matched_servings,
            mode_is_off=mode_is_off,
            still_served_by_other_axis=tally.still_served_by_other_axis,
            saw_document_form=tally.saw_document_form,
            chunk_scope=chunk_scope,
            has_document_store=document_store is not None,
            matched_via_parent=tally.matched_via_parent,
            parent_lookups=tally.parent_lookups,
            parent_form_resolved=tally.parent_form_resolved,
            parent_form_unresolved=tally.parent_form_unresolved,
        ),
    )
    logger.debug(
        "pack_value_class_prior_replayed",
        window_days=days,
        applied_config=applied_config,
        attributed_packs=report.attributed_packs,
        matched_servings=tally.matched_servings,
    )
    return report


# ---------------------------------------------------------------------------
# Substance arms: withhold stubs, price what that loses
# ---------------------------------------------------------------------------

#: Where a substance predicate read its input. Neither predicate can be judged
#: from ``PACK_ASSEMBLED.injected_items[]``: the row carries ``item_type``,
#: ``estimated_tokens`` and a ``title`` that graph entities mostly lack (the
#: graph strategy folds the name into the excerpt), but neither a description
#: flag nor the served text, only a content hash of it. The stores answer
#: instead, on two bases:
#:
#: * **as served**, for a graph entity. The graph keeps SCD history, so the
#:   node is read at the pack's ``PACK_ASSEMBLED.occurred_at``
#:   (``get_node(..., as_of=...)``) and a stub that gained a description
#:   afterwards is judged as the stub it was.
#: * **current state**, for a document. The document store keeps no history, so
#:   a document edited or removed since the serving answers for a different
#:   row, and the report says so rather than presenting the count as an
#:   as-served measurement.
SUBSTANCE_BASIS_AS_SERVED = "as_served"
SUBSTANCE_BASIS_CURRENT_STATE = "current_state"

_RULE_ENTITY_DESCRIPTION = "entity_requires_description"
_RULE_MIN_WORDS = "min_distinct_words"
_RULE_CLASS_PRIOR = "class_prior"

#: ``item_type`` the graph strategy stamps on a served entity.
_ENTITY_ITEM_TYPE = "entity"


class SubstanceTally(TrellisModel):
    """Servings and their tokens, split by the verdict the caller gave them.

    Counts are per ``(pack_id, item_id)`` serving, the convention every other
    replay arm uses. ``tokens`` is the row's recorded ``estimated_tokens``.
    """

    items: int = 0
    tokens: int = 0
    helpful_items: int = 0
    helpful_tokens: int = 0
    unhelpful_items: int = 0
    unhelpful_tokens: int = 0
    unjudged_items: int = 0
    unjudged_tokens: int = 0


class SubstanceReplayReport(TrellisModel):
    """What the substance arms would have removed from packs already served.

    Like :class:`ClassPriorReplayReport` this never re-runs the token walk: it
    counts servings the original pack actually served and cannot say what the
    freed budget would have admitted, nor grade it. Read ``removed`` next to
    ``served``: an arm can always raise a fraction by serving less, and
    ``removed.helpful_*`` is what serving less lost.

    A serving is exactly one of removed (some active rule judged it and
    removes it), unresolved (no rule removed it and at least one active rule
    could not be judged) or kept (the rest). ``unresolved`` is never folded
    into either of the others.
    """

    window_days: int
    #: The :meth:`ReplayPolicy.describe` of the arms replayed.
    policy: str = ""
    #: ``mode=... forms=... axes=...`` when ``--class-prior`` was combined, else empty.
    class_prior: str = ""
    attributed_packs: int = 0
    #: Rule (and, for the word arm, the kind of item it read) to where its
    #: input came from: ``"as_served"`` for a graph entity, read from the
    #: graph's history at the pack's time, ``"current_state"`` for a document;
    #: see :data:`SUBSTANCE_BASIS_AS_SERVED`.
    judged_on: dict[str, str] = Field(default_factory=dict)
    #: Every serving in the attributed packs.
    served: SubstanceTally = Field(default_factory=SubstanceTally)
    #: Servings at least one active rule removes, counted once however many do.
    removed: SubstanceTally = Field(default_factory=SubstanceTally)
    #: Servings no rule removed and at least one active rule could not judge.
    unresolved: SubstanceTally = Field(default_factory=SubstanceTally)
    #: Servings each rule removes on its own, so two rules' counts can sum
    #: past ``removed.items``; ``removed_by_several_rules`` is the overlap.
    removed_by_entity_description: int = 0
    removed_by_min_distinct_words: int = 0
    removed_by_class_prior: int = 0
    removed_by_several_rules: int = 0
    #: Servings a rule could not judge (node or document unreadable now), each
    #: rule counted alone, so a serving removed by the other rule still shows here.
    unresolved_entity_description: int = 0
    unresolved_min_distinct_words: int = 0
    #: Servings of an item type the content floor exempts, which the
    #: word-count arm never withholds (structured text, not prose).
    exempt_from_min_distinct_words: int = 0
    notes: list[str] = Field(default_factory=list)


@dataclass
class _VerdictTally:
    items: int = 0
    tokens: int = 0
    by_verdict: dict[str, list[int]] = field(
        default_factory=lambda: {
            "helpful": [0, 0],
            "unhelpful": [0, 0],
            "unjudged": [0, 0],
        }
    )

    def add(self, verdict: str, tokens: int) -> None:
        self.items += 1
        self.tokens += tokens
        self.by_verdict[verdict][0] += 1
        self.by_verdict[verdict][1] += tokens

    def model(self) -> SubstanceTally:
        h, u, j = (self.by_verdict[v] for v in ("helpful", "unhelpful", "unjudged"))
        return SubstanceTally(
            items=self.items,
            tokens=self.tokens,
            helpful_items=h[0],
            helpful_tokens=h[1],
            unhelpful_items=u[0],
            unhelpful_tokens=u[1],
            unjudged_items=j[0],
            unjudged_tokens=j[1],
        )


class _SubstanceReader:
    """Read the graph and document stores for the substance predicates.

    A graph node is read **as of the pack's time**, so the cache is keyed on
    ``(item_id, served_at)``: the same node served in two packs may have been a
    stub in one and described in the other. A document has no history and is
    read once per id, as it is now. A missing row, a missing store and a store
    that raises all read as ``None``: the caller counts that as unresolved,
    never as a verdict. A raising store is caught whole, as
    :class:`_ParentFormLookup` does, because one unreadable row must not abort
    a measurement.

    A node hard-deleted since the serving has no history left to read
    (``delete_node`` purges every version), and one minted after it had none at
    that time: both read as ``None``, never as the current node.
    """

    def __init__(
        self, graph_store: GraphStore | None, document_store: DocumentStore | None
    ) -> None:
        self._graph = graph_store
        self._documents = document_store
        self._nodes: dict[tuple[str, datetime], Mapping[str, Any] | None] = {}
        self._docs: dict[str, Mapping[str, Any] | None] = {}

    def node_properties(
        self, item_id: str, served_at: datetime
    ) -> Mapping[str, Any] | None:
        """The node's properties as of ``served_at`` (aware UTC), or ``None``."""
        key = (item_id, served_at)
        if key not in self._nodes:
            node: Mapping[str, Any] | None = None
            if self._graph is not None:
                try:
                    node = self._graph.get_node(item_id, as_of=served_at)
                except Exception:
                    logger.warning("substance_replay_node_read_failed")
            self._nodes[key] = node
        node = self._nodes[key]
        if node is None:
            return None
        props = node.get("properties")
        return props if isinstance(props, Mapping) else {}

    def document_content(self, item_id: str) -> str | None:
        if item_id not in self._docs:
            doc: Mapping[str, Any] | None = None
            if self._documents is not None:
                try:
                    doc = self._documents.get(item_id)
                except Exception:
                    logger.warning("substance_replay_document_read_failed")
            self._docs[item_id] = doc
        doc = self._docs[item_id]
        if doc is None:
            return None
        content = doc.get("content")
        return content if isinstance(content, str) else ""


def _has_description(props: Mapping[str, Any]) -> bool:
    """Whether a node's ``description`` property holds anything but whitespace.

    Only ``description``: it is the one property whose text becomes the
    served excerpt (``comment`` earns the score boost but never reaches the
    excerpt), and the arm judges what was served. A ``None`` description
    counts as none; any other value is read as the strategy reads it, through
    ``str()``.
    """
    description = props.get("description")
    return description is not None and bool(str(description).strip())


def _entity_served_text(props: Mapping[str, Any]) -> str:
    """The text ``GraphSearch`` serves for a node: its description, else its
    name, else its title.

    Mirrors the fallback in ``trellis.retrieve.strategies.GraphSearch``
    (``props.get("description", props.get("name", props.get("title", "")))``).
    That is a ``dict.get`` default, so a *present* blank description wins over
    the name and serves as empty text, exactly as it was served.
    ``tests/unit/retrieve/test_pack_replay_substance.py`` checks the two agree
    on a store the real strategy reads.
    """
    return str(props.get("description", props.get("name", props.get("title", ""))))


def _served_word_count(text: str) -> int:
    """Distinct words in ``text`` as the content floor counts the served excerpt.

    The text is cut as a pack cuts it at the default excerpt width first, so a
    long document is judged on what it served, not on words past the cut. A
    deployment that serves a narrower excerpt would count fewer.
    """
    return count_substance_words(truncate_excerpt(text, limit=EXCERPT_MAX_CHARS))


def _substance_notes(
    *,
    policy: ReplayPolicy,
    report: SubstanceReplayReport,
    class_prior_off: bool,
    coverage: ScanCoverage,
) -> list[str]:
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations. This "
            "arm counts already-served items; it does not re-run the "
            "token-budget walk, so tokens are the gross cost of the removed "
            "servings, not a repriced pack. It cannot say what the freed "
            "budget would have admitted instead, and cannot grade it."
        ),
        (
            "Graph entities are judged as served: PACK_ASSEMBLED records no "
            "description flag and no served text, so each node is read from "
            "the graph's version history at the pack's PACK_ASSEMBLED time, "
            "and a stub that gained a description afterwards is judged as the "
            "stub it was. A node with no version at that time (minted later, "
            "or hard-deleted, which purges its history) cannot be judged and "
            "is counted as unresolved, neither removed nor kept."
        ),
    ]
    if policy.min_distinct_words is not None:
        notes.append(
            "Documents are judged on current state, not as served: the "
            "document store keeps no history, so min_distinct_words reads a "
            "document's content as it is now. A document edited since the "
            "serving answers for a different row; one removed since is "
            "unresolved."
        )
        notes.append(
            "min_distinct_words counts distinct case-folded words as the "
            "content floor does (a path or URL is one word; punctuation is "
            "not a word), over the text cut to the default excerpt width. "
            "Item types the content floor exempts are never withheld."
        )
    if class_prior_off:
        notes.append(
            'class prior is combined but its mode is "off" (or it has no '
            "forms or axes), so it removes nothing here."
        )
    elif report.class_prior:
        notes.append(
            "class prior was judged as `analyze replay --class-prior` judges "
            "it; run that alone for its parent-lookup counts."
        )
    if report.removed_by_several_rules:
        notes.append(
            f"{report.removed_by_several_rules} serving(s) are removed by more "
            "than one rule and are counted once in `removed`."
        )
    if report.unresolved.items:
        notes.append(
            f"{report.unresolved.items} serving(s) could not be judged "
            "(no graph version at the serving time, or a document unreadable "
            "now) and are in `unresolved`, not in `removed`."
        )
    if coverage.truncated:
        # The window held more events than the scan limit, so the oldest packs
        # and feedback fell outside every count in this report.
        notes.append(
            (coverage.note or "TRUNCATED: the event scan hit its cap.")
            + " Every count in this report covers the newer part of the window only."
        )
    return notes


def replay_substance(  # noqa: PLR0912, PLR0915 - one pass over the rows, one tally
    event_log: EventLog,
    *,
    policy: ReplayPolicy,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    graph_store: GraphStore | None = None,
    document_store: DocumentStore | None = None,
    class_prior_config: ClassPriorConfig | None = None,
) -> SubstanceReplayReport:
    """Price the substance arms of ``policy`` over a window already served.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``. Held-out packs and the feedback naming them
            are dropped by the join, so the blind arm is never read.
        policy: Sets ``entity_requires_description`` and/or
            ``min_distinct_words``.
        days: Look-back window.
        limit: Per-event-type scan limit.
        graph_store: Read for an entity's description and served text, **as
            of each pack's ``PACK_ASSEMBLED.occurred_at``** (``get_node(...,
            as_of=...)``), so an entity is judged as it was served.
        document_store: Read for a document's served text (as it is now: a
            document store keeps no history), and for a chunk's
            parent under a chunk-scope ``class_prior_config``. A missing
            store makes every serving that needs it unresolved.
        class_prior_config: When given, the class-prior rule is judged beside
            the substance arms and a serving both remove counts once.

    Raises:
        ValueError: ``policy`` sets no substance arm.
    """
    if not policy.has_substance_arms:
        msg = "replay_substance needs entity_requires_description or min_distinct_words"
        raise ValueError(msg)
    class_prior_active = (
        class_prior_config is not None
        and class_prior_config.mode != "off"
        and bool(class_prior_config.forms)
        and bool(class_prior_config.axes)
    )
    since = datetime.now(tz=UTC) - timedelta(days=days)
    # The pack events, not only their payloads: an entity is judged as the
    # graph held it when the pack was assembled.
    feedback_events, pack_events, _, coverage = join_pack_events_with_coverage(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: event.payload or {}
        for pack_id, event in pack_events.items()
        if has_served_rows(event.payload or {})
        and not is_sectioned_payload(event.payload or {})
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    reader = _SubstanceReader(graph_store, document_store)
    parent_lookup = _ParentFormLookup(document_store)
    served = _VerdictTally()
    removed = _VerdictTally()
    unresolved = _VerdictTally()
    by_rule = {_RULE_ENTITY_DESCRIPTION: 0, _RULE_MIN_WORDS: 0, _RULE_CLASS_PRIOR: 0}
    several = 0
    unresolved_by_rule = {_RULE_ENTITY_DESCRIPTION: 0, _RULE_MIN_WORDS: 0}
    exempt = 0

    for pack_id in attributed:
        payload = flat_packs[pack_id]
        # SQLite hands back an ``occurred_at`` naive or aware by build; the
        # graph stores compare instants, so settle it before it is a key.
        served_at = as_utc(pack_events[pack_id].occurred_at)
        rows = [
            s.row
            for s in served_rows_from_payload(
                pack_id, payload, include_sectioned=False, include_holdout=True
            )
            if s.item_id is not None
        ]
        helpful = helpful_by_pack.get(pack_id, set())
        unhelpful = unhelpful_by_pack.get(pack_id, set())
        class_removed: set[str] = set()
        if class_prior_active and class_prior_config is not None:
            _tally_class_prior_pack(
                rows,
                rejected_rows=[
                    r
                    for r in (payload.get("rejected_items") or [])
                    if isinstance(r, Mapping)
                ],
                helpful=helpful,
                unhelpful=unhelpful,
                config=class_prior_config,
                lookup=parent_lookup,
                tally=_ClassPriorTally(),
                removed_ids=class_removed,
            )
        seen: set[str] = set()
        for row in rows:
            item_id = row["item_id"]
            if item_id in seen:
                continue
            seen.add(item_id)
            raw_tokens = row.get("estimated_tokens")
            tokens = int(raw_tokens) if isinstance(raw_tokens, int | float) else 0
            verdict = (
                "helpful"
                if item_id in helpful
                else "unhelpful"
                if item_id in unhelpful
                else "unjudged"
            )
            raw_type = row.get("item_type")
            item_type = raw_type if isinstance(raw_type, str) else ""
            is_entity = item_type == _ENTITY_ITEM_TYPE
            fired: list[str] = []
            could_not_judge = False
            if item_id in class_removed:
                fired.append(_RULE_CLASS_PRIOR)
            if policy.entity_requires_description and is_entity:
                props = reader.node_properties(item_id, served_at)
                if props is None:
                    unresolved_by_rule[_RULE_ENTITY_DESCRIPTION] += 1
                    could_not_judge = True
                elif not _has_description(props):
                    fired.append(_RULE_ENTITY_DESCRIPTION)
            if policy.min_distinct_words is not None:
                if item_type in DEFAULT_FLOOR_EXEMPT_ITEM_TYPES:
                    exempt += 1
                else:
                    text: str | None
                    if is_entity:
                        props = reader.node_properties(item_id, served_at)
                        text = None if props is None else _entity_served_text(props)
                    else:
                        text = reader.document_content(item_id)
                    if text is None:
                        unresolved_by_rule[_RULE_MIN_WORDS] += 1
                        could_not_judge = True
                    elif _served_word_count(text) < policy.min_distinct_words:
                        fired.append(_RULE_MIN_WORDS)
            served.add(verdict, tokens)
            for rule in fired:
                by_rule[rule] += 1
            if len(fired) > 1:
                several += 1
            if fired:
                removed.add(verdict, tokens)
            elif could_not_judge:
                unresolved.add(verdict, tokens)

    report = SubstanceReplayReport(
        window_days=days,
        policy=policy.describe(),
        class_prior=(
            f"mode={class_prior_config.mode} forms="
            f"{sorted(class_prior_config.forms)} axes="
            f"{sorted(class_prior_config.axes)}"
            if class_prior_config is not None
            else ""
        ),
        attributed_packs=len(attributed),
        judged_on={
            basis_key: basis
            for basis_key, basis, active in (
                (
                    _RULE_ENTITY_DESCRIPTION,
                    SUBSTANCE_BASIS_AS_SERVED,
                    policy.entity_requires_description,
                ),
                (
                    f"{_RULE_MIN_WORDS}.entity",
                    SUBSTANCE_BASIS_AS_SERVED,
                    policy.min_distinct_words is not None,
                ),
                (
                    f"{_RULE_MIN_WORDS}.document",
                    SUBSTANCE_BASIS_CURRENT_STATE,
                    policy.min_distinct_words is not None,
                ),
            )
            if active
        },
        served=served.model(),
        removed=removed.model(),
        unresolved=unresolved.model(),
        removed_by_entity_description=by_rule[_RULE_ENTITY_DESCRIPTION],
        removed_by_min_distinct_words=by_rule[_RULE_MIN_WORDS],
        removed_by_class_prior=by_rule[_RULE_CLASS_PRIOR],
        removed_by_several_rules=several,
        unresolved_entity_description=unresolved_by_rule[_RULE_ENTITY_DESCRIPTION],
        unresolved_min_distinct_words=unresolved_by_rule[_RULE_MIN_WORDS],
        exempt_from_min_distinct_words=exempt,
    )
    report.notes = _substance_notes(
        policy=policy,
        report=report,
        class_prior_off=class_prior_config is not None and not class_prior_active,
        coverage=coverage,
    )
    logger.debug(
        "pack_value_substance_replayed",
        window_days=days,
        policy=report.policy,
        attributed_packs=report.attributed_packs,
        removed_servings=report.removed.items,
    )
    return report


class GraphSelectionReplayReport(TrellisModel):
    """What withholding one ``graph_selection`` value would have cost, and
    what the freed budget would have served instead (#961).

    Same population and unit as :class:`ClassPriorReplayReport`: servings
    the original pack actually served, counted per ``(pack_id, item_id)``,
    over attributed packs. It adds what that arm says it cannot: a pack's
    ``budget_trace[]`` lists the candidates the token walk turned away, so
    the walk is re-run without the withheld servings and whatever it now
    admits is the freed budget's replacement. Those replacements were never
    served, so nobody graded them; they are counted and attributed to an
    axis, never scored.
    """

    window_days: int
    #: The ``graph_selection`` value withheld.
    graph_selection: str
    attributed_packs: int = 0
    #: Packs holding at least one matched serving.
    affected_packs: int = 0
    #: Servings stamped with the value, including the
    #: ``still_served_by_other_axis`` subset withhold would not remove.
    matched_servings: int = 0
    #: Withheld servings cited helpful: the recall this arm costs.
    helpful_lost: int = 0
    #: Withheld servings cited unhelpful: what the arm is for.
    unhelpful_removed: int = 0
    #: Withheld servings no grader named. ``helpful_lost +
    #: unhelpful_removed + unjudged_removed + still_served_by_other_axis ==
    #: matched_servings``.
    unjudged_removed: int = 0
    #: Gross ``estimated_tokens`` of the withheld servings, as
    #: :attr:`ClassPriorReplayReport.tokens_freed` counts it.
    tokens_freed: int = 0
    #: Matched servings whose id the pack's own ``rejected_items`` shows a
    #: dedup copy of on a non-graph axis, which withhold would let win; as
    #: in :class:`ClassPriorReplayReport`, none counts as removed or freed.
    still_served_by_other_axis: int = 0

    # -- the freed budget ------------------------------------------------
    #: Affected packs whose token walk was re-run. The re-run reproduced the
    #: recorded decisions before the servings were removed, so it is the
    #: walk and not a model of it.
    refilled_packs: int = 0
    #: Affected packs that could not be re-run: no ``budget_trace`` or token
    #: budget, the re-run did not reproduce what was recorded (index mode,
    #: graduated disclosure), or the pack lost candidates at the ``max_items``
    #: cut whose cost the event does not record. ``notes`` says which. Their
    #: withheld servings are still counted above; their freed budget is not.
    unmodelled_packs: int = 0
    #: Candidates the original build rejected, on ``max_items`` or on tokens,
    #: that the freed slots and tokens would admit. Never served, so ungraded.
    replacement_servings: int = 0
    replacement_tokens: int = 0
    #: ``replacement_servings`` by the axis that collected each, from the
    #: pack's ``rejected_items``; ``(unknown)`` when it names none.
    replacement_by_strategy: dict[str, int] = Field(default_factory=dict)
    #: Graph-axis candidates the walk rejected whose selection no served row
    #: of that pack settles; left out of the re-run rather than guessed at.
    unclassified_graph_candidates: int = 0

    notes: list[str] = Field(default_factory=list)


def _walk(
    candidates: list[_Candidate], max_tokens: int, max_items: int | None = None
) -> set[str]:
    """The builder's two-stage budget: the item cut, then the token walk.

    Mirrors ``PackBuilder.build``: only the first ``max_items`` candidates
    reach ``PackBuilder._apply_token_budget_tracked``, whose
    ``budget_exceeded`` latch means a small candidate behind an overflow is
    never admitted. ``max_items=None`` leaves the item cut off.

    A candidate a post-walk gate withheld (:attr:`_Candidate.withheld_after_walk`)
    is charged where it fits and never returned: the walk spent its tokens and
    the pack served nothing for them. A re-run that moves it into the bodies
    would serve it; this set does not model that.

    What a replay cannot know about session dedup: the payload records the
    pointer-repeat status only of rows the pack actually withheld. A
    counterfactual that turns some other item into a pointer (a lower
    ``body_items``, a re-rank, a refill into the tail) may put an item the
    session has already seen as a pointer there; the builder would withhold
    it and the replay counts it as served. That mechanism only over-counts,
    but it is not the only one: the same policy can turn a body an earlier
    pack served into a pointer, and the builder would then serve with a body
    an item the recorded later pack suppressed, which the replay has no row
    for. Such figures are therefore not bounds in either direction; see
    :func:`_session_dedup_note`.
    """
    admitted: set[str] = set()
    total = 0
    for candidate in candidates[:max_items]:
        if total + candidate.walk_tokens > max_tokens:
            break
        total += candidate.walk_tokens
        if not candidate.withheld_after_walk:
            admitted.add(candidate.item_id)
    return admitted


#: Why an affected pack's walk could not be re-run, keyed by the tag
#: :func:`_refill_pack` records and worded for the note that reports it.
_UNMODELLED_REASONS = {
    "no_budget_trace": "recorded no budget_trace",
    "no_token_budget": "recorded no token budget",
    "trace_incomplete": ("had an empty budget_trace or one missing a withheld item"),
    "walk_not_reproduced": "did not reproduce the recorded walk",
    "trace_unreadable": "recorded a budget_trace with an unreadable token charge",
    "disclosure_repriced": (
        "were served under graduated disclosure, which re-priced the trace "
        "after the walk, and were written before the event kept the walk's "
        "charge (walk_tokens)"
    ),
    "max_items_unbounded": (
        "lost candidates at the max_items cut but recorded no budget_max_items"
    ),
    "max_items_unpriced": (
        "lost candidates at the max_items cut whose token cost the event "
        "does not record (written before the builder priced the cut)"
    ),
}


def _graph_selection_notes(
    *,
    graph_selection: str,
    attributed_packs: int,
    matched_servings: int,
    saw_stamp: bool,
    still_served_by_other_axis: int,
    unmodelled_reasons: Mapping[str, int],
    unclassified: int,
) -> list[str]:
    """Caveats that travel with the graph-selection counts."""
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations. The "
            "freed budget is re-spent by re-running the pack's two-stage "
            "budget without the withheld servings: the max_items cut, then "
            "the token walk against the effective budget. What it admits was "
            "never served, so nobody graded it and it is counted, not "
            "scored. Rank order is held fixed, and a withheld item's absence "
            "is not re-ranked."
        ),
    ]
    if attributed_packs < MIN_ATTRIBUTED_PACKS:
        notes.append(
            f"{attributed_packs} attributed pack(s) is below the "
            f"{MIN_ATTRIBUTED_PACKS}-pack minimum every other ratio in "
            "`analyze value` is held to; read these counts as raw tallies, "
            "not as a measurement."
        )
    if matched_servings == 0:
        if saw_stamp:
            notes.append(
                f"No serving in the window carries graph_selection="
                f"{graph_selection!r}, so every count above is zero because "
                "nothing was eligible, not because the arm found nothing to do."
            )
        else:
            notes.append(
                "No served item in the window carries a graph_selection stamp "
                "at all, so every count above is zero because there is no "
                "history yet for this arm to grade."
            )
    if still_served_by_other_axis:
        notes.append(
            f"{still_served_by_other_axis} matched serving(s) are not counted "
            "as removed or freed: the pack's own rejected_items has a dedup "
            "row for a copy of the same id on a non-graph axis, which "
            "withhold would let win. Under budget pressure that copy can miss "
            "the cut, so this is an upper bound on survivals."
        )
    if unmodelled_reasons:
        why = "; ".join(
            f"{count} {_UNMODELLED_REASONS.get(reason, reason)}"
            for reason, count in sorted(unmodelled_reasons.items())
        )
        notes.append(
            f"{sum(unmodelled_reasons.values())} affected pack(s) could not "
            f"have their two-stage budget (item cut, then token walk) re-run "
            f"({why}). Their withheld servings are counted; their freed "
            "budget is not."
        )
    if unclassified:
        notes.append(
            f"{unclassified} rejected graph-axis candidate(s) were left out "
            "of the re-run: only served items record graph_selection, and the "
            "pack's served graph rows do not agree on one value, so whether "
            "withhold would also have dropped them is unknown."
        )
    return notes


@dataclass
class _GraphSelectionTally:
    """Running counts for :func:`replay_graph_selection`."""

    matched: int = 0
    helpful: int = 0
    unhelpful: int = 0
    unjudged: int = 0
    tokens_freed: int = 0
    other_axis: int = 0
    affected: int = 0
    refilled: int = 0
    unmodelled: int = 0
    unmodelled_reasons: dict[str, int] = field(default_factory=dict)
    replacement_tokens: int = 0
    unclassified: int = 0
    saw_stamp: bool = False
    replacement_by_strategy: dict[str, int] = field(default_factory=dict)


def _stamp_of(row: Mapping[str, Any]) -> str:
    """The row's ``graph_selection``, or ``""`` when it carries none."""
    stamp = row.get("graph_selection")
    return stamp.strip() if isinstance(stamp, str) else ""


def _withhold_pack(
    rows: list[Mapping[str, Any]],
    rejected_rows: list[Mapping[str, Any]],
    value: str,
    *,
    helpful: set[str],
    unhelpful: set[str],
    tally: _GraphSelectionTally,
) -> set[str]:
    """Count one pack's servings stamped ``value``; return the ids withhold removes."""
    withheld: set[str] = set()
    seen: set[str] = set()
    matched = 0
    for row in rows:
        stamp = _stamp_of(row)
        tally.saw_stamp = tally.saw_stamp or bool(stamp)
        item_id = row["item_id"]
        # One serving per ``(pack, item)``; a pack dedups by id, so a repeat
        # is not expected, and skipping it keeps the unit true.
        if item_id in seen:
            continue
        seen.add(item_id)
        if stamp != value:
            continue
        matched += 1
        if _dedup_copy_outside_axes(
            item_id, rejected_rows, frozenset({GRAPH_STRATEGY_NAME})
        ):
            tally.other_axis += 1
            continue
        withheld.add(item_id)
        raw_tokens = row.get("estimated_tokens")
        if isinstance(raw_tokens, int | float):
            tally.tokens_freed += int(raw_tokens)
        if item_id in helpful:
            tally.helpful += 1
        elif item_id in unhelpful:
            tally.unhelpful += 1
        else:
            tally.unjudged += 1
    tally.matched += matched
    tally.affected += 1 if matched else 0
    return withheld


def _unmodelled(tally: _GraphSelectionTally, reason: str) -> None:
    """Count one affected pack whose walk could not be re-run, and say why."""
    tally.unmodelled += 1
    tally.unmodelled_reasons[reason] = tally.unmodelled_reasons.get(reason, 0) + 1


def _int_or_none(raw: object) -> int | None:
    """``raw`` as an ``int`` when it is a whole number, else ``None``.

    A float is accepted only when it is integral (``8000.0``, which some JSON
    writers emit for an int). A fractional one is refused rather than
    truncated: no token count or budget the builder writes is fractional, so
    ``7999.5`` is a corrupted field, and quietly replaying it as ``7999``
    would model a budget the pack never had. ``nan`` and ``inf`` are refused
    too (``int()`` of either raises, which would abort the whole replay).
    """
    if isinstance(raw, bool) or not isinstance(raw, int | float):
        return None
    if isinstance(raw, float) and not (math.isfinite(raw) and raw.is_integer()):
        return None
    return int(raw)


def _walk_budget(payload: Mapping[str, Any]) -> int | None:
    """The token budget the pack's walk ran against, or ``None`` if unrecorded.

    The builder walks ``_effective_token_budget`` (the safety margin applied),
    which it records as ``token_budget_effective`` beside the nominal
    ``budget_max_tokens``. Events from before that key fall back to the
    nominal budget, but only when the key is *absent*: an effective budget
    that is present and unreadable is refused, because the nominal one is the
    larger whenever a margin applied and would walk a budget the pack never
    had. **Every replay arm reads its budget here**, so two arms of one
    replay cannot disagree about what a pack was allowed to spend.
    """
    raw = payload.get("token_budget_effective")
    if raw is None:
        raw = payload.get("budget_max_tokens")
    return _int_or_none(raw)


def _is_index_pack(payload: Mapping[str, Any]) -> bool:
    """True for an index-mode pack, by the rule ``feedback.attribution`` reads.

    Such a pack is all pointers by construction and exempt from graduation, so
    its ``disclosure`` block reads ``mode='off'`` with no ``pointer_item_ids``
    and :func:`_served_pointer_ids` alone would count every row a body. The
    strict ``is True`` matches ``lookup_pack_bodied_item_ids``, so the replay
    and attribution cannot disagree on what an index pack served.
    """
    return payload.get("index_mode") is True


def _served_pointer_ids(payload: Mapping[str, Any]) -> frozenset[str]:
    """Ids this pack served as one-line pointers, from ``disclosure.pointer_item_ids``.

    The as-served arm is read from the event, not re-run, so the event is its
    only record of which rows carried a body. An absent or ``{}`` block means
    graduation never ran; a block whose ``pointer_item_ids`` is not a list is
    not recognised and reads as no pointers, which is how the baseline was
    priced before the key was read at all.
    """
    disclosure = payload.get("disclosure")
    raw = (
        disclosure.get("pointer_item_ids") if isinstance(disclosure, Mapping) else None
    )
    if not isinstance(raw, list):
        return frozenset()
    return frozenset(p for p in raw if isinstance(p, str) and p)


def _disclosure_repriced(payload: Mapping[str, Any]) -> bool:
    """True when the trace's served prices are pointers the walk never charged.

    Graduated disclosure runs after the token walk and the builder then
    re-prices the demoted steps in ``budget_trace`` to the pointer, while a
    ``max_items``-cut row stays priced at the walk's charge. Re-spending freed
    budget over that mix frees more than the pack ever paid, so the refill
    needs the walk's own charge, which the builder keeps as ``walk_tokens``
    on every included step of such a pack. An event that names demoted ids in
    ``disclosure.pointer_item_ids`` and lacks it on one of their steps was
    written before that, and its walk cannot be reconstructed. A ``disclosure``
    block whose ``pointer_item_ids`` is not a list is refused too: this
    cannot tell it from the case above.
    """
    disclosure = payload.get("disclosure")
    if not disclosure:
        # Absent or ``{}``: graduation never ran, so nothing was re-priced.
        return False
    pointers = (
        disclosure.get("pointer_item_ids") if isinstance(disclosure, Mapping) else None
    )
    if not isinstance(pointers, list):
        return True
    demoted = {p for p in pointers if isinstance(p, str)}
    return any(
        isinstance(step, Mapping)
        and step.get("included")
        and isinstance(step.get("item_id"), str)
        and step["item_id"] in demoted
        and step.get("walk_tokens") is None
        for step in payload.get("budget_trace") or []
    )


def _max_items_cut(
    rejected_rows: list[Mapping[str, Any]], max_items: int | None
) -> list[_Candidate] | str:
    """The candidates the ``max_items`` cut turned away, in rank order.

    ``[]`` when it turned none away; otherwise the ``_UNMODELLED_REASONS``
    tag when the cut cannot be re-run: no ``budget_max_items`` to re-apply, or
    a row with no ``estimated_tokens``. The cut runs before the token walk, so
    ``budget_trace`` never lists these items and the row's own
    ``estimated_tokens`` (written by the builder since #970) is the only
    record of their cost; an older event has none and stays unpriced.
    """
    cut_rows = [r for r in rejected_rows if r.get("reason") == "max_items"]
    if not cut_rows:
        return []
    if max_items is None:
        return "max_items_unbounded"
    cut: list[_Candidate] = []
    for row in cut_rows:
        item_id = row.get("item_id")
        tokens = _int_or_none(row.get("estimated_tokens"))
        if not isinstance(item_id, str) or not item_id or tokens is None or tokens < 0:
            return "max_items_unpriced"
        cut.append(
            _Candidate(
                item_id=item_id,
                served_tokens=tokens,
                walk_tokens=tokens,
                included=False,
                verdict="unjudged",
                title=None,
            )
        )
    return cut


@dataclass(frozen=True)
class _RefillPlan:
    """What a pack's two-stage budget is re-run over."""

    #: The walk's candidates, in walk order, as ``budget_trace`` records them.
    candidates: list[_Candidate]
    #: The candidates the ``max_items`` cut turned away, in rank order.
    cut: list[_Candidate]
    #: The budget the builder walked against, safety margin applied.
    budget: int
    max_items: int | None


def _unreproducible(
    payload: Mapping[str, Any],
    candidates: list[_Candidate],
    withheld: set[str],
    budget: int,
    max_items: int | None,
) -> str | None:
    """The ``_UNMODELLED_REASONS`` tag if the recorded walk cannot be re-run."""
    if not candidates or not withheld <= {c.item_id for c in candidates}:
        # A re-run that cannot even see what it removes proves nothing.
        return "trace_incomplete"
    if _disclosure_repriced(payload):
        return "disclosure_repriced"
    if _walk(candidates, budget, max_items) != {
        c.item_id for c in candidates if c.included
    }:
        return "walk_not_reproduced"
    return None


def _plan_refill(
    payload: Mapping[str, Any],
    rejected_rows: list[Mapping[str, Any]],
    withheld: set[str],
    verdicts: tuple[set[str], set[str]],
) -> _RefillPlan | str:
    """The inputs of the re-run, or the ``_UNMODELLED_REASONS`` tag saying why not.

    The re-run is trusted only if, before anything is removed, it reproduces
    the walk the pack recorded.
    """
    candidates = _candidates(payload, verdicts)
    if isinstance(candidates, str):
        return candidates
    budget = _walk_budget(payload)
    if budget is None:
        return "no_token_budget"
    max_items = _int_or_none(payload.get("budget_max_items"))
    if max_items is not None and max_items < 1:
        max_items = None
    flaw = _unreproducible(payload, candidates, withheld, budget, max_items)
    if flaw:
        return flaw
    cut = _max_items_cut(rejected_rows, max_items)
    if isinstance(cut, str):
        return cut
    return _RefillPlan(candidates, cut, budget, max_items)


def _refill_pack(
    payload: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    rejected_rows: list[Mapping[str, Any]],
    value: str,
    *,
    withheld: set[str],
    verdicts: tuple[set[str], set[str]],
    tally: _GraphSelectionTally,
) -> None:
    """Re-run one pack's two-stage budget without ``withheld``; tally what it admits.

    The builder cuts to ``max_items`` first and walks tokens second, so a
    withheld serving frees an item slot as well as tokens: the candidates the
    cut turned away join the pool behind the trace, in rank order, and the
    walk runs against the effective budget the builder used. A pack that
    :func:`_plan_refill` cannot vouch for counts as unmodelled.
    """
    plan = _plan_refill(payload, rejected_rows, withheld, verdicts)
    if isinstance(plan, str):
        _unmodelled(tally, plan)
        return
    budget, max_items = plan.budget, plan.max_items
    strategy_by_rejected = {
        r["item_id"]: r.get("strategy_source")
        for r in rejected_rows
        if r.get("reason")
        in ("token_budget", "max_items", SESSION_DEDUP_POINTER_REPEAT_REASON)
        and isinstance(r.get("item_id"), str)
    }
    # A graph row withheld as a session pointer repeat was walked and charged,
    # so it is classified like a cut graph row: withholding its stamp removes
    # it before the walk and frees its charge.
    # Only served rows record ``graph_selection``, but one graph search stamps
    # every item it returns alike, so a pack whose served graph rows agree on
    # one value settles the candidates the budget turned away.
    served_stamps = {
        _stamp_of(row)
        for row in rows
        if row.get("strategy_source") == GRAPH_STRATEGY_NAME and _stamp_of(row)
    }
    pack_selection = next(iter(served_stamps)) if len(served_stamps) == 1 else None

    pool: list[_Candidate] = []
    for candidate in [*plan.candidates, *plan.cut]:
        if candidate.item_id in withheld:
            continue
        if (
            not candidate.included
            and strategy_by_rejected.get(candidate.item_id) == GRAPH_STRATEGY_NAME
        ):
            if pack_selection is None:
                tally.unclassified += 1
                continue
            if pack_selection == value:
                # Withhold would drop it too; it was never served.
                continue
        pool.append(candidate)

    tally.refilled += 1
    admitted = _walk(pool, budget, max_items)
    for candidate in pool:
        if candidate.included or candidate.item_id not in admitted:
            continue
        tally.replacement_tokens += candidate.walk_tokens
        axis = strategy_by_rejected.get(candidate.item_id)
        label = axis if isinstance(axis, str) and axis else "(unknown)"
        tally.replacement_by_strategy[label] = (
            tally.replacement_by_strategy.get(label, 0) + 1
        )


def replay_graph_selection(
    event_log: EventLog,
    *,
    graph_selection: str,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
) -> GraphSelectionReplayReport:
    """Price withholding every serving whose ``graph_selection`` equals a value.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``. Read only; holdout packs and the
            feedback naming them are dropped by the join.
        graph_selection: The ``injected_items[].graph_selection`` value to
            withhold, e.g. ``"recency_window"``.
        days: Look-back window, matching ``trellis analyze value``.
        limit: Per-event-type scan limit.

    Returns:
        A :class:`GraphSelectionReplayReport`. See its docstring and
        ``notes`` for what this arm cannot measure.

    Raises:
        ValueError: ``graph_selection`` is empty.
    """
    value = graph_selection.strip()
    if not value:
        msg = "graph_selection must be a non-empty string"
        raise ValueError(msg)

    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload) and not is_sectioned_payload(payload)
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    tally = _GraphSelectionTally()
    for pack_id in attributed:
        payload = flat_packs[pack_id]
        helpful = helpful_by_pack.get(pack_id, set())
        unhelpful = unhelpful_by_pack.get(pack_id, set())
        rows = [
            served.row
            for served in served_rows_from_payload(
                pack_id, payload, include_sectioned=False, include_holdout=True
            )
            if served.item_id is not None
        ]
        rejected_rows = [
            r for r in (payload.get("rejected_items") or []) if isinstance(r, Mapping)
        ]
        withheld = _withhold_pack(
            rows,
            rejected_rows,
            value,
            helpful=helpful,
            unhelpful=unhelpful,
            tally=tally,
        )
        if withheld:
            _refill_pack(
                payload,
                rows,
                rejected_rows,
                value,
                withheld=withheld,
                verdicts=(helpful, unhelpful),
                tally=tally,
            )

    report = GraphSelectionReplayReport(
        window_days=days,
        graph_selection=value,
        attributed_packs=len(attributed),
        affected_packs=tally.affected,
        matched_servings=tally.matched,
        helpful_lost=tally.helpful,
        unhelpful_removed=tally.unhelpful,
        unjudged_removed=tally.unjudged,
        tokens_freed=tally.tokens_freed,
        still_served_by_other_axis=tally.other_axis,
        refilled_packs=tally.refilled,
        unmodelled_packs=tally.unmodelled,
        replacement_servings=sum(tally.replacement_by_strategy.values()),
        replacement_tokens=tally.replacement_tokens,
        replacement_by_strategy=dict(sorted(tally.replacement_by_strategy.items())),
        unclassified_graph_candidates=tally.unclassified,
        notes=_graph_selection_notes(
            graph_selection=value,
            attributed_packs=len(attributed),
            matched_servings=tally.matched,
            saw_stamp=tally.saw_stamp,
            still_served_by_other_axis=tally.other_axis,
            unmodelled_reasons=tally.unmodelled_reasons,
            unclassified=tally.unclassified,
        ),
    )
    logger.debug(
        "pack_value_graph_selection_replayed",
        window_days=days,
        graph_selection=value,
        attributed_packs=report.attributed_packs,
        matched_servings=report.matched_servings,
    )
    return report


class AuthorityRankReplayReport(TrellisModel):
    """What the default-off authority boost would have reordered.

    Same population and unit as :class:`GraphSelectionReplayReport`: flat,
    attributed, non-holdout packs, counted per ``(pack_id, item_id)``
    serving. Each served row is re-scored as ``rrf_total`` (times its
    ``content_floor_penalty``, if any) times the multiplier
    :func:`trellis.retrieve.authority_rank.signals_of` derives from the
    row's own recorded fields. Unserved candidates keep their recorded
    ``rejected_items[].relevance_score`` and a multiplier of ``1.0``: the
    event does not record their fields, so they cannot be boosted (status-quo
    bias). The pool is re-sorted, the ``max_items`` cut and the token walk
    are re-run, and the first ``disclosure.body_items`` admitted items are
    bodies. A pack is replayed only when, with every multiplier ``1.0``, that
    re-run reproduces the recorded order, admission and pointers.
    """

    window_days: int
    attributed_packs: int = 0
    #: Attributed packs the re-run reproduced and then re-ordered.
    replayed_packs: int = 0
    #: Attributed packs not re-run; ``unmodelled_reasons`` says why.
    unmodelled_packs: int = 0
    unmodelled_reasons: dict[str, int] = Field(default_factory=dict)
    #: Replayed packs in which no served row carries a signal: the boost
    #: cannot change them under this arm.
    packs_without_boost: int = 0
    #: Replayed packs whose admitted items, in order, differ.
    packs_order_changed: int = 0
    #: Servings in replayed packs that carry at least one signal.
    boosted_servings: int = 0
    #: Servings per signal; one serving can carry several.
    boosted_by_signal: dict[str, int] = Field(default_factory=dict)
    #: Servings that move across the body/pointer line, any verdict.
    body_to_pointer: int = 0
    pointer_to_body: int = 0
    #: Servings the re-run no longer admits at all.
    served_now_dropped: int = 0
    #: Candidates the re-run admits that were never served, so never judged.
    newly_served: int = 0
    #: Cited servings by direction, ordering dropped < pointer < body.
    helpful_up: int = 0
    helpful_down: int = 0
    unhelpful_up: int = 0
    unhelpful_down: int = 0

    notes: list[str] = Field(default_factory=list)

    #: See :attr:`ReplayReport.session_dedup_note`; counts this arm's
    #: ``body_to_pointer`` and ``pointer_to_body`` servings over the packs it
    #: replayed.
    session_dedup_note: str = ""


_AUTHORITY_UNMODELLED = {
    **_UNMODELLED_REASONS,
    "index_pack": "were index-mode packs (all pointers by construction)",
    "already_boosted": "were built with the boost on",
    "no_rrf_score": "carried a served row with no rrf_total",
    "candidate_unscored": "carried an unserved candidate with no relevance_score",
    "order_not_reproduced": (
        "did not reproduce their recorded order from the recorded scores"
    ),
    "pointers_not_reproduced": "did not reproduce their recorded pointers",
    "pointer_repeat_withheld": (
        "withheld a session pointer repeat after the walk, which depends on "
        "each item's form and so on the order a re-rank changes"
    ),
}

#: Body/pointer/dropped as a rank, so "up" and "down" are comparisons.
_DROPPED, _POINTER, _BODY = 0, 1, 2


def _served_base_score(row: Mapping[str, Any]) -> float | None:
    breakdown = row.get("score_breakdown")
    if not isinstance(breakdown, Mapping):
        return None
    total = breakdown.get("rrf_total")
    if not isinstance(total, int | float) or not math.isfinite(total):
        return None
    penalty = breakdown.get("content_floor_penalty")
    if isinstance(penalty, int | float) and math.isfinite(penalty):
        return float(total) * float(penalty)
    return float(total)


def _body_items(payload: Mapping[str, Any]) -> int | None:
    """``disclosure.body_items`` when graduation ran, else ``None`` (all bodies)."""
    disclosure = payload.get("disclosure")
    if not isinstance(disclosure, Mapping) or disclosure.get("mode") != "graduated":
        return None
    return _int_or_none(disclosure.get("body_items"))


def _states(
    order: list[str], admitted: set[str], body_items: int | None, exempt: set[str]
) -> dict[str, int]:
    """Each admitted id's state; past ``body_items`` it is a pointer unless exempt.

    ``exempt`` is the served rows the original pack kept as bodies past the
    line (a pointer no smaller than its body is not made), which the event
    shows only for servings, so a newly admitted item past the line is
    counted a pointer.
    """
    out: dict[str, int] = {}
    position = 0
    for item_id in order:
        if item_id not in admitted:
            continue
        past = body_items is not None and position >= body_items
        out[item_id] = _POINTER if past and item_id not in exempt else _BODY
        position += 1
    return out


@dataclass
class _AuthorityTally:
    replayed: int = 0
    unmodelled_reasons: dict[str, int] = field(default_factory=dict)
    without_boost: int = 0
    order_changed: int = 0
    boosted: int = 0
    by_signal: dict[str, int] = field(default_factory=dict)
    body_to_pointer: int = 0
    pointer_to_body: int = 0
    dropped: int = 0
    newly_served: int = 0
    moves: dict[tuple[str, str], int] = field(default_factory=dict)

    def unmodelled(self, reason: str) -> None:
        self.unmodelled_reasons[reason] = self.unmodelled_reasons.get(reason, 0) + 1


def _replay_authority_pack(  # noqa: PLR0911, PLR0912, PLR0915 - one guard per refusal
    payload: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    verdicts: tuple[set[str], set[str]],
    config: AuthorityRankConfig,
    tally: _AuthorityTally,
) -> None:
    if _is_index_pack(payload):
        tally.unmodelled("index_pack")
        return
    rejected_rows = [
        r for r in (payload.get("rejected_items") or []) if isinstance(r, Mapping)
    ]
    plan = _plan_refill(payload, rejected_rows, set(), verdicts)
    if isinstance(plan, str):
        tally.unmodelled(plan)
        return
    if any(c.withheld_after_walk for c in plan.candidates):
        tally.unmodelled("pointer_repeat_withheld")
        return
    row_by_id = {r["item_id"]: r for r in rows if isinstance(r.get("item_id"), str)}
    rejected_score = {
        r["item_id"]: r.get("relevance_score")
        for r in rejected_rows
        if isinstance(r.get("item_id"), str)
        and r.get("reason") in ("token_budget", "max_items")
    }
    pool = [*plan.candidates, *plan.cut]
    base: dict[str, float] = {}
    multiplier: dict[str, float] = {}
    signals_by_id: dict[str, frozenset[str]] = {}
    for candidate in pool:
        row = row_by_id.get(candidate.item_id) if candidate.included else None
        if row is not None:
            breakdown = row.get("score_breakdown")
            if isinstance(breakdown, Mapping) and AUTHORITY_BOOST_KEY in breakdown:
                tally.unmodelled("already_boosted")
                return
            score = _served_base_score(row)
            if score is None:
                tally.unmodelled("no_rrf_score")
                return
            signals = signals_of(
                candidate.item_id,
                document_form=row.get("document_form"),
                node_role=row.get("node_role"),
                signal_quality=row.get("signal_quality"),
            )
            # Serving's rule: a score not above 0 is never boosted.
            factor = multiplier_for(signals, config) if score > 0 else 1.0
            multiplier[candidate.item_id] = factor
            if factor > 1.0:
                # Only signals that carry weight boosted the item.
                signals_by_id[candidate.item_id] = frozenset(
                    name for name in signals if config.weights.get(name, 0.0) > 0
                )
        else:
            raw = rejected_score.get(candidate.item_id)
            if not isinstance(raw, int | float) or not math.isfinite(raw):
                tally.unmodelled("candidate_unscored")
                return
            score = float(raw)
            multiplier[candidate.item_id] = 1.0
        base[candidate.item_id] = score

    recorded = [c.item_id for c in pool]
    # A stable sort keeps the recorded order among ties, as the builder's does.
    if sorted(recorded, key=lambda i: -base[i]) != recorded:
        tally.unmodelled("order_not_reproduced")
        return
    body_items = _body_items(payload)
    old_admitted = {c.item_id for c in plan.candidates if c.included}
    pointers = _served_pointer_ids(payload)
    old_order_admitted = [i for i in recorded if i in old_admitted]
    exempt = {
        item_id
        for position, item_id in enumerate(old_order_admitted)
        if body_items is not None and position >= body_items and item_id not in pointers
    }
    old_states = _states(recorded, old_admitted, body_items, exempt)
    if {i for i, s in old_states.items() if s == _POINTER} != set(pointers):
        tally.unmodelled("pointers_not_reproduced")
        return

    tally.replayed += 1
    boosted_ids = list(signals_by_id)
    if not boosted_ids:
        tally.without_boost += 1
    tally.boosted += len(boosted_ids)
    for item_id in boosted_ids:
        for name in signals_by_id[item_id]:
            tally.by_signal[name] = tally.by_signal.get(name, 0) + 1

    by_id = {c.item_id: c for c in pool}
    new_order = sorted(recorded, key=lambda i: -(base[i] * multiplier[i]))
    new_admitted = _walk([by_id[i] for i in new_order], plan.budget, plan.max_items)
    new_states = _states(new_order, new_admitted, body_items, exempt)
    if [i for i in new_order if i in new_admitted] != old_order_admitted:
        tally.order_changed += 1
    tally.newly_served += len(new_admitted - old_admitted)
    for item_id, old in old_states.items():
        new = new_states.get(item_id, _DROPPED)
        if new == old:
            continue
        if new == _DROPPED:
            tally.dropped += 1
        elif old == _BODY:
            tally.body_to_pointer += 1
        else:
            tally.pointer_to_body += 1
        verdict = by_id[item_id].verdict
        if verdict in ("helpful", "unhelpful"):
            key = (verdict, "up" if new > old else "down")
            tally.moves[key] = tally.moves.get(key, 0) + 1


def _authority_rank_notes(
    *, attributed_packs: int, tally: _AuthorityTally, config: AuthorityRankConfig
) -> list[str]:
    weights = ", ".join(f"{k}={v}" for k, v in sorted(config.weights.items()))
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations, with "
            f"weights {weights} (multiplier 1 + the largest weight a row "
            "carries). Only served rows are re-scored: the event records no "
            "document_form, node_role or signal_quality for a candidate it did "
            "not serve, so every unserved candidate keeps a multiplier of 1.0. "
            "This is a status-quo bias: the arm can only lift what was already "
            "served, never a boosted candidate the original walk turned away."
        ),
        (
            f"{tally.newly_served} newly served candidate(s) were never shown, "
            "so nobody judged them; they are counted, not scored."
        ),
        (
            f"{tally.without_boost} of {tally.replayed} replayed pack(s) had no "
            "boosted served row, so the boost cannot change them here."
        ),
        (
            "A newly admitted item past disclosure.body_items is counted a "
            "pointer; a served row the original pack kept as a body past that "
            "line (its pointer was no smaller) stays a body. Served token cost "
            "after re-pricing is not reported."
        ),
        (
            "The precedent signal counts only ids in the reserved promoted-"
            "precedent namespace; curated_node reads a node role any entity "
            "create can name, and reference_form and high_signal carry no "
            "default weight. Only weighted signals are counted."
        ),
    ]
    if attributed_packs < MIN_ATTRIBUTED_PACKS:
        notes.append(
            f"{attributed_packs} attributed pack(s) is below the "
            f"{MIN_ATTRIBUTED_PACKS}-pack minimum every other ratio in "
            "`analyze value` is held to; read these counts as raw tallies."
        )
    for reason, count in sorted(tally.unmodelled_reasons.items()):
        notes.append(
            f"{count} pack(s) {_AUTHORITY_UNMODELLED.get(reason, reason)}; "
            "they are not re-run and count as unmodelled."
        )
    return notes


def replay_authority_rank(
    event_log: EventLog,
    *,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    config: AuthorityRankConfig | None = None,
) -> AuthorityRankReplayReport:
    """Price turning ``authority_rank_mode`` on over recorded flat packs.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``. Read only; holdout packs and the
            feedback naming them are dropped by the join.
        days: Look-back window, matching ``trellis analyze value``.
        limit: Per-event-type scan limit.
        config: Weights to price; defaults to ``mode="on"`` with
            :data:`~trellis.retrieve.authority_rank.DEFAULT_WEIGHTS`.

    Returns:
        An :class:`AuthorityRankReplayReport`; its ``notes`` say what this
        arm cannot measure.
    """
    config = config or AuthorityRankConfig(mode="on")
    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload) and not is_sectioned_payload(payload)
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    tally = _AuthorityTally()
    dedup_packs = 0
    for pack_id in attributed:
        payload = flat_packs[pack_id]
        rows = [
            served.row
            for served in served_rows_from_payload(
                pack_id, payload, include_sectioned=False, include_holdout=True
            )
            if served.item_id is not None
        ]
        replayed_before = tally.replayed
        _replay_authority_pack(
            payload,
            rows,
            (
                helpful_by_pack.get(pack_id, set()),
                unhelpful_by_pack.get(pack_id, set()),
            ),
            config,
            tally,
        )
        if tally.replayed > replayed_before and _has_session_dedup(payload):
            dedup_packs += 1

    report = AuthorityRankReplayReport(
        window_days=days,
        attributed_packs=len(attributed),
        replayed_packs=tally.replayed,
        unmodelled_packs=sum(tally.unmodelled_reasons.values()),
        unmodelled_reasons=dict(sorted(tally.unmodelled_reasons.items())),
        packs_without_boost=tally.without_boost,
        packs_order_changed=tally.order_changed,
        boosted_servings=tally.boosted,
        boosted_by_signal=dict(sorted(tally.by_signal.items())),
        body_to_pointer=tally.body_to_pointer,
        pointer_to_body=tally.pointer_to_body,
        served_now_dropped=tally.dropped,
        newly_served=tally.newly_served,
        helpful_up=tally.moves.get(("helpful", "up"), 0),
        helpful_down=tally.moves.get(("helpful", "down"), 0),
        unhelpful_up=tally.moves.get(("unhelpful", "up"), 0),
        unhelpful_down=tally.moves.get(("unhelpful", "down"), 0),
        notes=_authority_rank_notes(
            attributed_packs=len(attributed), tally=tally, config=config
        ),
        session_dedup_note=_session_dedup_note(
            dedup_packs=dedup_packs,
            newly_pointer=tally.body_to_pointer,
            newly_body=tally.pointer_to_body,
        ),
    )
    logger.debug(
        "pack_value_authority_rank_replayed",
        window_days=days,
        attributed_packs=report.attributed_packs,
        replayed_packs=report.replayed_packs,
    )
    return report


class FeedbackPriorReplayReport(TrellisModel):
    """What the default-off feedback prior would have reordered.

    Same population and unit as :class:`AuthorityRankReplayReport`: flat,
    attributed, non-holdout packs, counted per ``(pack_id, item_id)``.
    Unlike that arm, every candidate in the pool is re-scored, served or
    not, because the prior keys on ``item_id`` alone.

    **No leakage.** Each pack's evidence table is cut from a ledger of
    verdicts and fetches recorded strictly before that pack's own
    ``PACK_ASSEMBLED`` and inside the prior's window before it, and it never
    includes the pack's own grades or fetches. Scoring a prior on the grades
    that built it would be circular.
    """

    window_days: int
    #: The prior's own look-back, before each replayed pack.
    evidence_window_days: int
    attributed_packs: int = 0
    replayed_packs: int = 0
    unmodelled_packs: int = 0
    unmodelled_reasons: dict[str, int] = Field(default_factory=dict)
    #: Coverage: servings whose item had evidence at its pack's time.
    servings: int = 0
    servings_with_evidence: int = 0
    #: Replayed packs with at least one served item carrying evidence.
    packs_with_evidence: int = 0
    #: Unserved candidates with evidence (they can be lifted in).
    candidates_with_evidence: int = 0
    packs_order_changed: int = 0
    #: Servings whose position in the re-sorted pool rose / fell.
    servings_moved_up: int = 0
    servings_moved_down: int = 0
    #: Servings (per ``(pack_id, item_id)``) whose factor is below / above
    #: ``1.0``: the demote-to-promote ratio to read before enabling the flag.
    servings_demoted: int = 0
    servings_promoted: int = 0
    #: Served set and body set, split by the pack's verdict. Disjoint, as in
    #: :class:`AuthorityRankReplayReport`: ``<verdict>_lost_body`` counts a
    #: body that became a pointer, ``<verdict>_dropped`` a serving the re-run
    #: no longer admits at all (from a body or a pointer); a dropped body is
    #: in ``_dropped`` only.
    helpful_gained_body: int = 0
    helpful_lost_body: int = 0
    helpful_dropped: int = 0
    unhelpful_gained_body: int = 0
    unhelpful_lost_body: int = 0
    unhelpful_dropped: int = 0
    unjudged_dropped: int = 0
    #: Candidates the re-run admits that were never served, so never judged.
    newly_served: int = 0
    #: Estimated served tokens (bodies at their walk charge, pointers at
    #: their label cost) before and after, summed over replayed packs.
    tokens_before: int = 0
    tokens_after: int = 0
    token_delta: int = 0
    notes: list[str] = Field(default_factory=list)

    #: See :attr:`ReplayReport.session_dedup_note`; counts this arm's
    #: ``body_to_pointer`` and ``pointer_to_body`` servings over the packs it
    #: replayed.
    session_dedup_note: str = ""


_FEEDBACK_PRIOR_UNMODELLED = {
    **_AUTHORITY_UNMODELLED,
    "already_adjusted": (
        "were built with the feedback prior or the authority boost on"
    ),
}


@dataclass
class _FeedbackPriorTally:
    replayed: int = 0
    unmodelled_reasons: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def unmodelled(self, reason: str) -> None:
        self.unmodelled_reasons[reason] = self.unmodelled_reasons.get(reason, 0) + 1

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


def _adjusted_on_build(
    payload: Mapping[str, Any], rows: list[Mapping[str, Any]]
) -> bool:
    block = payload.get("feedback_prior")
    if isinstance(block, Mapping) and block.get("mode") == "on":
        return True
    if isinstance(payload.get("authority_rank"), Mapping):
        return True
    for row in rows:
        breakdown = row.get("score_breakdown")
        if isinstance(breakdown, Mapping) and (
            FEEDBACK_PRIOR_KEY in breakdown or AUTHORITY_BOOST_KEY in breakdown
        ):
            return True
    return False


def _state_tokens(candidate: _Candidate, state: int) -> int:
    if state == _BODY:
        return candidate.walk_tokens
    if state == _POINTER:
        if candidate.served_as_pointer:
            return candidate.served_tokens
        return _tokens_from_chars(_pointer_chars(candidate.title))
    return 0


def _replay_feedback_prior_pack(  # noqa: PLR0911, PLR0912, PLR0915 - one guard per refusal
    payload: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    verdicts: tuple[set[str], set[str]],
    table: Mapping[str, ItemEvidence],
    config: FeedbackPriorConfig,
    tally: _FeedbackPriorTally,
) -> None:
    if _is_index_pack(payload):
        tally.unmodelled("index_pack")
        return
    if _adjusted_on_build(payload, rows):
        tally.unmodelled("already_adjusted")
        return
    rejected_rows = [
        r for r in (payload.get("rejected_items") or []) if isinstance(r, Mapping)
    ]
    plan = _plan_refill(payload, rejected_rows, set(), verdicts)
    if isinstance(plan, str):
        tally.unmodelled(plan)
        return
    if any(c.withheld_after_walk for c in plan.candidates):
        tally.unmodelled("pointer_repeat_withheld")
        return
    row_by_id = {r["item_id"]: r for r in rows if isinstance(r.get("item_id"), str)}
    rejected_score = {
        r["item_id"]: r.get("relevance_score")
        for r in rejected_rows
        if isinstance(r.get("item_id"), str)
        and r.get("reason") in ("token_budget", "max_items")
    }
    pool = [*plan.candidates, *plan.cut]
    base: dict[str, float] = {}
    for candidate in pool:
        row = row_by_id.get(candidate.item_id) if candidate.included else None
        if row is not None:
            score = _served_base_score(row)
            if score is None:
                tally.unmodelled("no_rrf_score")
                return
        else:
            raw = rejected_score.get(candidate.item_id)
            if not isinstance(raw, int | float) or not math.isfinite(raw):
                tally.unmodelled("candidate_unscored")
                return
            score = float(raw)
        base[candidate.item_id] = score

    recorded = [c.item_id for c in pool]
    if sorted(recorded, key=lambda i: -base[i]) != recorded:
        tally.unmodelled("order_not_reproduced")
        return
    body_items = _body_items(payload)
    old_admitted = {c.item_id for c in plan.candidates if c.included}
    pointers = _served_pointer_ids(payload)
    old_order_admitted = [i for i in recorded if i in old_admitted]
    exempt = {
        item_id
        for position, item_id in enumerate(old_order_admitted)
        if body_items is not None and position >= body_items and item_id not in pointers
    }
    old_states = _states(recorded, old_admitted, body_items, exempt)
    if {i for i, s in old_states.items() if s == _POINTER} != set(pointers):
        tally.unmodelled("pointers_not_reproduced")
        return

    tally.replayed += 1
    # Serving's rule: a score not above 0 is never scaled.
    factor = {
        i: factor_for(table.get(i), config) if base[i] > 0 else 1.0 for i in recorded
    }
    with_evidence = {i for i in recorded if i in table and not table[i].empty}
    served_with = with_evidence & old_admitted
    tally.add("servings", len(old_admitted))
    tally.add("servings_with_evidence", len(served_with))
    tally.add("candidates_with_evidence", len(with_evidence - old_admitted))
    if served_with:
        tally.add("packs_with_evidence")

    by_id = {c.item_id: c for c in pool}
    new_order = sorted(recorded, key=lambda i: -(base[i] * factor[i]))
    old_pos = {i: n for n, i in enumerate(recorded)}
    new_pos = {i: n for n, i in enumerate(new_order)}
    for item_id in old_admitted:
        if new_pos[item_id] < old_pos[item_id]:
            tally.add("servings_moved_up")
        elif new_pos[item_id] > old_pos[item_id]:
            tally.add("servings_moved_down")
        if factor[item_id] < 1.0:
            tally.add("servings_demoted")
        elif factor[item_id] > 1.0:
            tally.add("servings_promoted")
    new_admitted = _walk([by_id[i] for i in new_order], plan.budget, plan.max_items)
    new_states = _states(new_order, new_admitted, body_items, exempt)
    if [i for i in new_order if i in new_admitted] != old_order_admitted:
        tally.add("order_changed")
    tally.add("newly_served", len(new_admitted - old_admitted))
    tally.add(
        "tokens_before", sum(_state_tokens(by_id[i], s) for i, s in old_states.items())
    )
    tally.add(
        "tokens_after", sum(_state_tokens(by_id[i], s) for i, s in new_states.items())
    )
    for item_id, old in old_states.items():
        new = new_states.get(item_id, _DROPPED)
        if new == old:
            continue
        verdict = by_id[item_id].verdict
        if new == _DROPPED:
            tally.add(f"{verdict}_dropped")
        elif old == _BODY:
            # Any verdict; read only by ``session_dedup_note``.
            tally.add("body_to_pointer")
            if verdict != "unjudged":
                tally.add(f"{verdict}_lost_body")
        elif new == _BODY:
            # Any verdict; read only by ``session_dedup_note``.
            tally.add("pointer_to_body")
            if verdict != "unjudged":
                tally.add(f"{verdict}_gained_body")


def _feedback_prior_notes(
    *,
    attributed_packs: int,
    tally: _FeedbackPriorTally,
    config: FeedbackPriorConfig,
    truncated: bool,
) -> list[str]:
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations, with "
            f"strength={config.strength}, k={config.k}, "
            f"fetch_weight={config.fetch_weight} and a "
            f"{config.window_days}-day evidence window. Each pack is scored "
            "only on verdicts and fetches recorded strictly before it was "
            "assembled, never on its own; the outcome counts use its own "
            "grades, so the prior is never judged on the evidence that built it."
        ),
        (
            "Every candidate in the recorded pool is re-scored, served or not; "
            "a candidate the original walk never reached is not in the pool."
        ),
        (
            f"{tally.counts.get('newly_served', 0)} newly served candidate(s) "
            "were never shown, so nobody judged them; they are counted, not scored."
        ),
        (
            "Tokens are estimates: a body at its recorded walk charge, a "
            "pointer at its recorded cost or, if newly made, its label cost."
        ),
    ]
    if truncated:
        notes.append(
            "The evidence scan hit its cap, so the oldest evidence is missing "
            "and coverage is understated."
        )
    if attributed_packs < MIN_ATTRIBUTED_PACKS:
        notes.append(
            f"{attributed_packs} attributed pack(s) is below the "
            f"{MIN_ATTRIBUTED_PACKS}-pack minimum every other ratio in "
            "`analyze value` is held to; read these counts as raw tallies."
        )
    for reason, count in sorted(tally.unmodelled_reasons.items()):
        notes.append(
            f"{count} pack(s) {_FEEDBACK_PRIOR_UNMODELLED.get(reason, reason)}; "
            "they are not re-run and count as unmodelled."
        )
    return notes


def replay_feedback_prior(
    event_log: EventLog,
    *,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    config: FeedbackPriorConfig | None = None,
) -> FeedbackPriorReplayReport:
    """Price turning ``feedback_prior_mode`` on over recorded flat packs.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED``,
            ``FEEDBACK_RECORDED`` and ``PACK_ITEMS_FETCHED``. Read only;
            holdout packs and the feedback naming them are dropped by the join.
        days: Look-back window of replayed packs.
        limit: Per-event-type scan limit.
        config: Prior to price; defaults to ``mode="on"`` with the code
            defaults. Its ``window_days`` reaches back before ``days``.

    Returns:
        A :class:`FeedbackPriorReplayReport`; its ``notes`` say what this
        arm cannot measure.
    """
    config = config or FeedbackPriorConfig(mode="on")
    now = datetime.now(tz=UTC)
    since = now - timedelta(days=days)
    evidence_since = since - timedelta(days=config.window_days)
    feedback_events, pack_events, _, coverage = join_pack_events_with_coverage(
        event_log, since=evidence_since, limit=limit
    )
    fetch_scan = scan_events(
        event_log,
        event_type=EventType.PACK_ITEMS_FETCHED,
        since=evidence_since,
        limit=limit,
    )
    ledger = build_ledger(pack_events, feedback_events, fetch_scan.events)
    flat_packs = {
        pack_id: event.payload or {}
        for pack_id, event in pack_events.items()
        if as_utc(event.occurred_at) >= since
        and has_served_rows(event.payload or {})
        and not is_sectioned_payload(event.payload or {})
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    tally = _FeedbackPriorTally()
    dedup_packs = 0
    for pack_id in attributed:
        payload = flat_packs[pack_id]
        assembled = as_utc(pack_events[pack_id].occurred_at)
        table = ledger.table(
            before=assembled,
            since=assembled - timedelta(days=config.window_days),
            exclude_pack=pack_id,
        )
        rows = [
            served.row
            for served in served_rows_from_payload(
                pack_id, payload, include_sectioned=False, include_holdout=True
            )
            if served.item_id is not None
        ]
        replayed_before = tally.replayed
        _replay_feedback_prior_pack(
            payload,
            rows,
            (
                helpful_by_pack.get(pack_id, set()),
                unhelpful_by_pack.get(pack_id, set()),
            ),
            table,
            config,
            tally,
        )
        if tally.replayed > replayed_before and _has_session_dedup(payload):
            dedup_packs += 1

    c = tally.counts
    truncated = bool(coverage.truncated or fetch_scan.coverage.truncated)
    report = FeedbackPriorReplayReport(
        window_days=days,
        evidence_window_days=config.window_days,
        attributed_packs=len(attributed),
        replayed_packs=tally.replayed,
        unmodelled_packs=sum(tally.unmodelled_reasons.values()),
        unmodelled_reasons=dict(sorted(tally.unmodelled_reasons.items())),
        servings=c.get("servings", 0),
        servings_with_evidence=c.get("servings_with_evidence", 0),
        packs_with_evidence=c.get("packs_with_evidence", 0),
        candidates_with_evidence=c.get("candidates_with_evidence", 0),
        packs_order_changed=c.get("order_changed", 0),
        servings_moved_up=c.get("servings_moved_up", 0),
        servings_moved_down=c.get("servings_moved_down", 0),
        servings_demoted=c.get("servings_demoted", 0),
        servings_promoted=c.get("servings_promoted", 0),
        helpful_gained_body=c.get("helpful_gained_body", 0),
        helpful_lost_body=c.get("helpful_lost_body", 0),
        helpful_dropped=c.get("helpful_dropped", 0),
        unhelpful_gained_body=c.get("unhelpful_gained_body", 0),
        unhelpful_lost_body=c.get("unhelpful_lost_body", 0),
        unhelpful_dropped=c.get("unhelpful_dropped", 0),
        unjudged_dropped=c.get("unjudged_dropped", 0),
        newly_served=c.get("newly_served", 0),
        tokens_before=c.get("tokens_before", 0),
        tokens_after=c.get("tokens_after", 0),
        token_delta=c.get("tokens_after", 0) - c.get("tokens_before", 0),
        notes=_feedback_prior_notes(
            attributed_packs=len(attributed),
            tally=tally,
            config=config,
            truncated=truncated,
        ),
        session_dedup_note=_session_dedup_note(
            dedup_packs=dedup_packs,
            newly_pointer=c.get("body_to_pointer", 0),
            newly_body=c.get("pointer_to_body", 0),
        ),
    )
    logger.debug(
        "pack_value_feedback_prior_replayed",
        window_days=days,
        attributed_packs=report.attributed_packs,
        replayed_packs=report.replayed_packs,
    )
    return report


#: Default multiplier for a capture from the pack's own session: the feedback
#: prior's ceiling (``1 + strength`` at its code default), the largest factor
#: any shipped ranking prior applies, so the arm prices an affinity prior no
#: stronger than one the code already carries.
DEFAULT_SESSION_BOOST = 1.5
#: Default multiplier for a capture from the pack's own project: one plus the
#: authority boost's default weight, the smaller of the two shipped priors,
#: because a project is a far coarser match than a session.
DEFAULT_PROJECT_BOOST = 1.15


class AffinityArm(TrellisModel):
    """One side of the affinity replay, summed over the replayed packs.

    Counts are servings per ``(pack_id, item_id)``. Tokens are estimates: a
    body at its walk charge, a pointer at its recorded or label cost. As in
    :class:`ReplayArm`, a pointer delivers an id and no substance, so a
    cited item served as a pointer adds to its verdict's count but its
    tokens count under ``unjudged_tokens``, never ``helpful_tokens``.
    """

    items: int = 0
    body_items: int = 0
    pointer_items: int = 0
    tokens: int = 0
    helpful_items: int = 0
    helpful_tokens: int = 0
    unhelpful_items: int = 0
    unhelpful_tokens: int = 0
    unjudged_items: int = 0
    unjudged_tokens: int = 0


class AffinityReplayReport(TrellisModel):
    """What ranking a caller's own-session and own-project captures higher would serve.

    Report-only: no serving flag exists for this. Same population, unit and
    reproduction checks as :class:`FeedbackPriorReplayReport`: flat,
    attributed, non-holdout packs, every recorded candidate (served, cut by
    the token walk or by ``max_items``) re-scored and the two-stage budget
    and graduated disclosure re-run.

    **Where each side comes from.** The pack's session is its recorded
    ``session_id``, which the *caller* chose (MCP ``get_context(session_id=)``
    and its REST and SDK twins); nothing records the Claude Code session the
    caller ran in, so a match is a plain string equality that holds only for
    callers who pass that id. The pack's project is the project its
    ``domain_resolution`` record names, else its ``project`` stamp (stdio MCP
    only). A capture's session is ``metadata.session_id``, trusted only on a
    row :func:`~trellis.core.reserved_doc_ids.is_sweep_shaped_capture`
    accepts, and its project the one its ``domain_resolution`` record names.
    Both are read from the document store **as it is now**: the store keeps
    no history and ``rejected_items`` records no metadata. Unknown on either
    side never counts as a match.
    """

    window_days: int
    session_boost: float
    project_boost: float
    attributed_packs: int = 0
    replayed_packs: int = 0
    unmodelled_packs: int = 0
    unmodelled_reasons: dict[str, int] = Field(default_factory=dict)

    #: Coverage, over replayed packs. Pack side.
    packs_with_session: int = 0
    packs_with_project: int = 0
    packs_project_from_domain_resolution: int = 0
    packs_project_from_stamp: int = 0
    #: Candidate side: every recorded candidate of a replayed pack.
    candidates: int = 0
    capture_candidates: int = 0
    #: Captures whose own row named a session / a project. A capture whose
    #: row is gone, fails the sweep-shape check or could not be read names
    #: neither and counts in ``capture_candidates_unresolved``.
    capture_candidates_with_session: int = 0
    capture_candidates_with_project: int = 0
    capture_candidates_unresolved: int = 0
    #: Candidates known on both sides and equal (each counts once per pack).
    own_session_candidates: int = 0
    own_project_candidates: int = 0
    #: Replayed packs with at least one own-session or own-project candidate.
    packs_with_match: int = 0

    baseline: AffinityArm = Field(default_factory=AffinityArm)
    counterfactual: AffinityArm = Field(default_factory=AffinityArm)
    packs_order_changed: int = 0
    #: Own-session / own-project captures the re-run admits that the pack cut
    #: (``cut_to_served``) and the reverse. A capture matching both counts in
    #: both pairs. A newly admitted capture was never shown, so it is unjudged.
    own_session_cut_to_served: int = 0
    own_session_served_to_cut: int = 0
    own_project_cut_to_served: int = 0
    own_project_served_to_cut: int = 0
    #: Candidates the re-run admits that were never served, so never judged.
    newly_served: int = 0
    #: Servings that cross the body/pointer line, any verdict.
    body_to_pointer: int = 0
    pointer_to_body: int = 0
    notes: list[str] = Field(default_factory=list)

    #: See :attr:`ReplayReport.session_dedup_note`.
    session_dedup_note: str = ""


@dataclass(frozen=True)
class _CaptureAffinity:
    """A capture candidate's own session and project, as its row records them."""

    session_id: str | None
    project: frozenset[str] | None


class _CaptureAffinityLookup:
    """Read each capture candidate's session and project, once per parent id.

    Only ``capture:`` ids are read; any other item is not a session capture
    and gets no factor. A chunk resolves to its parent through its id, the
    fallback :func:`~trellis.retrieve.concentration.parent_id_of` takes, so
    its own row is never read. A store that raises is caught whole and the
    capture counts as unresolved, never as a match.
    """

    def __init__(self, document_store: DocumentStore | None) -> None:
        self._store = document_store
        self._by_parent: dict[str, _CaptureAffinity | None] = {}

    @staticmethod
    def parent_of(item_id: str) -> str | None:
        """The capture parent id ``item_id`` serves, or ``None`` if not a capture."""
        parent = parent_id_of(item_id, None) if _is_chunk_id(item_id) else item_id
        return parent if is_capture_doc_id(parent) else None

    def lookup(self, parent_id: str) -> _CaptureAffinity | None:
        """The capture's affinity, or ``None`` when its row cannot say."""
        if parent_id not in self._by_parent:
            self._by_parent[parent_id] = self._resolve(parent_id)
        return self._by_parent[parent_id]

    def _resolve(self, parent_id: str) -> _CaptureAffinity | None:
        if self._store is None:
            return None
        try:
            doc = self._store.get(parent_id)
        except Exception:  # advisory; one unreadable row must not abort a replay
            logger.warning("affinity_replay_capture_read_failed")
            return None
        metadata = doc.get("metadata") if isinstance(doc, Mapping) else None
        if not isinstance(metadata, Mapping):
            return None
        session = (
            metadata.get("session_id")
            if is_sweep_shaped_capture(parent_id, metadata)
            else None
        )
        return _CaptureAffinity(
            session_id=session if isinstance(session, str) and session else None,
            project=_project_keys(metadata.get(DOMAIN_RESOLUTION_KEY)),
        )


def _pack_project(payload: Mapping[str, Any]) -> tuple[frozenset[str] | None, str]:
    """The pack's project keys and where they came from (``""`` when unknown)."""
    keys = _project_keys(payload.get(DOMAIN_RESOLUTION_KEY))
    if keys is not None:
        return keys, "domain_resolution"
    stamp = payload.get("project")
    if isinstance(stamp, str) and normalise_domain(stamp):
        return frozenset({normalise_domain(stamp)}), "stamp"
    return None, ""


def _tally_arm(
    arm: dict[str, int], by_id: Mapping[str, _Candidate], states: Mapping[str, int]
) -> None:
    for item_id, state in states.items():
        candidate = by_id[item_id]
        tokens = _state_tokens(candidate, state)
        body = state == _BODY
        arm["items"] = arm.get("items", 0) + 1
        arm["body_items" if body else "pointer_items"] = (
            arm.get("body_items" if body else "pointer_items", 0) + 1
        )
        arm["tokens"] = arm.get("tokens", 0) + tokens
        verdict = candidate.verdict
        arm[f"{verdict}_items"] = arm.get(f"{verdict}_items", 0) + 1
        bucket = verdict if body else "unjudged"
        arm[f"{bucket}_tokens"] = arm.get(f"{bucket}_tokens", 0) + tokens


@dataclass
class _AffinityTally:
    replayed: int = 0
    unmodelled_reasons: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    baseline: dict[str, int] = field(default_factory=dict)
    counterfactual: dict[str, int] = field(default_factory=dict)

    def unmodelled(self, reason: str) -> None:
        self.unmodelled_reasons[reason] = self.unmodelled_reasons.get(reason, 0) + 1

    def add(self, key: str, n: int = 1) -> None:
        self.counts[key] = self.counts.get(key, 0) + n


def _replay_affinity_pack(  # noqa: PLR0911, PLR0912, PLR0915 - one guard per refusal
    payload: Mapping[str, Any],
    rows: list[Mapping[str, Any]],
    verdicts: tuple[set[str], set[str]],
    lookup: _CaptureAffinityLookup,
    boosts: tuple[float, float],
    tally: _AffinityTally,
) -> None:
    if _is_index_pack(payload):
        tally.unmodelled("index_pack")
        return
    if _adjusted_on_build(payload, rows):
        tally.unmodelled("already_adjusted")
        return
    rejected_rows = [
        r for r in (payload.get("rejected_items") or []) if isinstance(r, Mapping)
    ]
    plan = _plan_refill(payload, rejected_rows, set(), verdicts)
    if isinstance(plan, str):
        tally.unmodelled(plan)
        return
    if any(c.withheld_after_walk for c in plan.candidates):
        tally.unmodelled("pointer_repeat_withheld")
        return
    row_by_id = {r["item_id"]: r for r in rows if isinstance(r.get("item_id"), str)}
    rejected_score = {
        r["item_id"]: r.get("relevance_score")
        for r in rejected_rows
        if isinstance(r.get("item_id"), str)
        and r.get("reason") in ("token_budget", "max_items")
    }
    pool = [*plan.candidates, *plan.cut]
    base: dict[str, float] = {}
    for candidate in pool:
        row = row_by_id.get(candidate.item_id) if candidate.included else None
        if row is not None:
            score = _served_base_score(row)
            if score is None:
                tally.unmodelled("no_rrf_score")
                return
        else:
            raw = rejected_score.get(candidate.item_id)
            if not isinstance(raw, int | float) or not math.isfinite(raw):
                tally.unmodelled("candidate_unscored")
                return
            score = float(raw)
        base[candidate.item_id] = score

    recorded = [c.item_id for c in pool]
    if sorted(recorded, key=lambda i: -base[i]) != recorded:
        tally.unmodelled("order_not_reproduced")
        return
    body_items = _body_items(payload)
    old_admitted = {c.item_id for c in plan.candidates if c.included}
    pointers = _served_pointer_ids(payload)
    old_order_admitted = [i for i in recorded if i in old_admitted]
    exempt = {
        item_id
        for position, item_id in enumerate(old_order_admitted)
        if body_items is not None and position >= body_items and item_id not in pointers
    }
    old_states = _states(recorded, old_admitted, body_items, exempt)
    if {i for i, s in old_states.items() if s == _POINTER} != set(pointers):
        tally.unmodelled("pointers_not_reproduced")
        return

    tally.replayed += 1
    raw_session = payload.get("session_id")
    pack_session = raw_session if isinstance(raw_session, str) and raw_session else None
    pack_project, project_source = _pack_project(payload)
    if pack_session is not None:
        tally.add("packs_with_session")
    if pack_project is not None:
        tally.add("packs_with_project")
        tally.add(f"packs_project_from_{project_source}")

    session_boost, project_boost = boosts
    own_session: set[str] = set()
    own_project: set[str] = set()
    tally.add("candidates", len(recorded))
    for item_id in recorded:
        parent = lookup.parent_of(item_id)
        if parent is None:
            continue
        tally.add("capture_candidates")
        affinity = lookup.lookup(parent)
        if affinity is None:
            tally.add("capture_candidates_unresolved")
            continue
        if affinity.session_id is not None:
            tally.add("capture_candidates_with_session")
            if affinity.session_id == pack_session:
                own_session.add(item_id)
        if affinity.project is not None:
            tally.add("capture_candidates_with_project")
            if pack_project is not None and not affinity.project.isdisjoint(
                pack_project
            ):
                own_project.add(item_id)
    tally.add("own_session_candidates", len(own_session))
    tally.add("own_project_candidates", len(own_project))
    if own_session or own_project:
        tally.add("packs_with_match")

    def factor(item_id: str) -> float:
        # Serving's rule for every shipped prior: a score not above 0 is
        # never scaled.
        if base[item_id] <= 0:
            return 1.0
        out = 1.0
        if item_id in own_session:
            out *= session_boost
        if item_id in own_project:
            out *= project_boost
        return out

    by_id = {c.item_id: c for c in pool}
    new_order = sorted(recorded, key=lambda i: -(base[i] * factor(i)))
    new_admitted = _walk([by_id[i] for i in new_order], plan.budget, plan.max_items)
    new_states = _states(new_order, new_admitted, body_items, exempt)
    if [i for i in new_order if i in new_admitted] != old_order_admitted:
        tally.add("order_changed")
    tally.add("newly_served", len(new_admitted - old_admitted))
    _tally_arm(tally.baseline, by_id, old_states)
    _tally_arm(tally.counterfactual, by_id, new_states)
    for label, matched in (("own_session", own_session), ("own_project", own_project)):
        for item_id in matched:
            was, now = item_id in old_admitted, item_id in new_admitted
            if now and not was:
                tally.add(f"{label}_cut_to_served")
            elif was and not now:
                tally.add(f"{label}_served_to_cut")
    for item_id, old in old_states.items():
        new = new_states.get(item_id, _DROPPED)
        if new in (old, _DROPPED):
            continue
        tally.add("body_to_pointer" if old == _BODY else "pointer_to_body")


def _affinity_notes(
    *,
    attributed_packs: int,
    tally: _AffinityTally,
    session_boost: float,
    project_boost: float,
    store_read: bool,
) -> list[str]:
    c = tally.counts
    notes = [
        (
            "Counterfactual over the SAME packs and the SAME citations: a "
            "session capture from the pack's own session is scored x"
            f"{session_boost}, one from its own project x{project_boost}, "
            "both when both hold. No serving flag exists for this; it is "
            "report-only."
        ),
        (
            "The pack's session is the session_id its caller passed, not the "
            "Claude Code session it ran in, which no event records: a capture "
            "matches only when a caller passed that same id. Unknown on either "
            "side never counts as a match."
        ),
        (
            "A capture's session and project are read from its document row "
            "as it is now (the store keeps no history; rejected_items records "
            "no metadata). Only candidates the walk or the max_items cut saw "
            "are in the pool: one withheld earlier (session dedup, noise, "
            "archived, superseded, class prior) cannot be replayed."
        ),
        (
            f"{c.get('newly_served', 0)} newly served candidate(s) were never "
            "shown, so nobody judged them: they are unjudged in the "
            "counterfactual, which is not a gain."
        ),
    ]
    if not store_read:
        notes.append(
            "No document store was given, so no capture's session or project "
            "is known and nothing can match."
        )
    if attributed_packs < MIN_ATTRIBUTED_PACKS:
        notes.append(
            f"{attributed_packs} attributed pack(s) is below the "
            f"{MIN_ATTRIBUTED_PACKS}-pack minimum every other ratio in "
            "`analyze value` is held to; read these counts as raw tallies."
        )
    for reason, count in sorted(tally.unmodelled_reasons.items()):
        notes.append(
            f"{count} pack(s) {_FEEDBACK_PRIOR_UNMODELLED.get(reason, reason)}; "
            "they are not re-run and count as unmodelled."
        )
    return notes


def replay_affinity(
    event_log: EventLog,
    *,
    document_store: DocumentStore | None,
    days: int = 30,
    limit: int = _DEFAULT_EVENT_LIMIT,
    session_boost: float = DEFAULT_SESSION_BOOST,
    project_boost: float = DEFAULT_PROJECT_BOOST,
) -> AffinityReplayReport:
    """Price ranking own-session and own-project session captures higher.

    Args:
        event_log: Operational log holding ``PACK_ASSEMBLED`` and
            ``FEEDBACK_RECORDED``. Read only; holdout packs and the feedback
            naming them are dropped by the join.
        document_store: Where each capture candidate's session and project
            are read. Read only. ``None`` reads nothing and matches nothing.
        days: Look-back window, matching ``trellis analyze value``.
        limit: Per-event-type scan limit.
        session_boost: Multiplier for an own-session capture.
        project_boost: Multiplier for an own-project capture.

    Returns:
        An :class:`AffinityReplayReport`; its ``notes`` say what this arm
        cannot measure.

    Raises:
        ValueError: when a boost is not a finite number above 0.
    """
    for name, value in (
        ("session_boost", session_boost),
        ("project_boost", project_boost),
    ):
        if not (math.isfinite(value) and value > 0):
            msg = f"{name} must be a finite number above 0, got {value!r}"
            raise ValueError(msg)
    since = datetime.now(tz=UTC) - timedelta(days=days)
    feedback_events, pack_payloads, _ = join_pack_feedback(
        event_log, since=since, limit=limit
    )
    flat_packs = {
        pack_id: payload
        for pack_id, payload in pack_payloads.items()
        if has_served_rows(payload) and not is_sectioned_payload(payload)
    }
    verdicts = collect_pack_verdicts(feedback_events, flat_packs)
    helpful_by_pack = verdicts["helpful"]
    unhelpful_by_pack = verdicts["unhelpful"]
    attributed = sorted(set(helpful_by_pack) | set(unhelpful_by_pack))

    lookup = _CaptureAffinityLookup(document_store)
    tally = _AffinityTally()
    dedup_packs = 0
    for pack_id in attributed:
        payload = flat_packs[pack_id]
        rows = [
            served.row
            for served in served_rows_from_payload(
                pack_id, payload, include_sectioned=False, include_holdout=True
            )
            if served.item_id is not None
        ]
        replayed_before = tally.replayed
        _replay_affinity_pack(
            payload,
            rows,
            (
                helpful_by_pack.get(pack_id, set()),
                unhelpful_by_pack.get(pack_id, set()),
            ),
            lookup,
            (session_boost, project_boost),
            tally,
        )
        if tally.replayed > replayed_before and _has_session_dedup(payload):
            dedup_packs += 1

    c = tally.counts
    report = AffinityReplayReport(
        window_days=days,
        session_boost=session_boost,
        project_boost=project_boost,
        attributed_packs=len(attributed),
        replayed_packs=tally.replayed,
        unmodelled_packs=sum(tally.unmodelled_reasons.values()),
        unmodelled_reasons=dict(sorted(tally.unmodelled_reasons.items())),
        packs_with_session=c.get("packs_with_session", 0),
        packs_with_project=c.get("packs_with_project", 0),
        packs_project_from_domain_resolution=c.get(
            "packs_project_from_domain_resolution", 0
        ),
        packs_project_from_stamp=c.get("packs_project_from_stamp", 0),
        candidates=c.get("candidates", 0),
        capture_candidates=c.get("capture_candidates", 0),
        capture_candidates_with_session=c.get("capture_candidates_with_session", 0),
        capture_candidates_with_project=c.get("capture_candidates_with_project", 0),
        capture_candidates_unresolved=c.get("capture_candidates_unresolved", 0),
        own_session_candidates=c.get("own_session_candidates", 0),
        own_project_candidates=c.get("own_project_candidates", 0),
        packs_with_match=c.get("packs_with_match", 0),
        baseline=AffinityArm(**tally.baseline),
        counterfactual=AffinityArm(**tally.counterfactual),
        packs_order_changed=c.get("order_changed", 0),
        own_session_cut_to_served=c.get("own_session_cut_to_served", 0),
        own_session_served_to_cut=c.get("own_session_served_to_cut", 0),
        own_project_cut_to_served=c.get("own_project_cut_to_served", 0),
        own_project_served_to_cut=c.get("own_project_served_to_cut", 0),
        newly_served=c.get("newly_served", 0),
        body_to_pointer=c.get("body_to_pointer", 0),
        pointer_to_body=c.get("pointer_to_body", 0),
        notes=_affinity_notes(
            attributed_packs=len(attributed),
            tally=tally,
            session_boost=session_boost,
            project_boost=project_boost,
            store_read=document_store is not None,
        ),
        session_dedup_note=_session_dedup_note(
            dedup_packs=dedup_packs,
            newly_pointer=c.get("body_to_pointer", 0),
            newly_body=c.get("pointer_to_body", 0),
        ),
    )
    logger.debug(
        "pack_value_affinity_replayed",
        window_days=days,
        attributed_packs=report.attributed_packs,
        replayed_packs=report.replayed_packs,
    )
    return report


__all__ = [
    "DEFAULT_PROJECT_BOOST",
    "DEFAULT_SESSION_BOOST",
    "EXCERPT_MAX_CHARS",
    "AffinityArm",
    "AffinityReplayReport",
    "AuthorityRankReplayReport",
    "SUBSTANCE_BASIS_AS_SERVED",
    "SUBSTANCE_BASIS_CURRENT_STATE",
    "ClassPriorReplayReport",
    "FeedbackPriorReplayReport",
    "GraphSelectionReplayReport",
    "ReplayArm",
    "ReplayPolicy",
    "ReplayReport",
    "SubstanceReplayReport",
    "SubstanceTally",
    "replay_affinity",
    "replay_authority_rank",
    "replay_class_prior",
    "replay_feedback_prior",
    "replay_graph_selection",
    "replay_pack_value",
    "replay_substance",
]
