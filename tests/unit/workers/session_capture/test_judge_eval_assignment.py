"""The judge eval's gold matcher: an optimal assignment, not a greedy pass.

The greedy matcher depended on the order of both lists: a candidate tying on
two gold rows took the earlier one, which a later candidate may have needed
(#1375). Every candidate and gold row here is synthetic.
"""

from __future__ import annotations

import itertools
from typing import Any

from trellis_workers.session_capture import judge_eval
from trellis_workers.session_capture.judge_eval import (
    GoldMemory,
    match_gold,
    match_gold_greedy,
)

_ID = "s1.jsonl"
_L_QUOTE = "the frobnicator lock must be released before the web restart"
_U_QUOTE = "quuxbar certificate expires in eighty seven days rotation open"


def _gold(text: str, evidence: str) -> GoldMemory:
    return GoldMemory(transcript_id=_ID, text=text, evidence=evidence)


def _cand(title: str, evidence: str) -> dict[str, Any]:
    return {
        "title": title,
        "memory": title,
        "evidence": evidence,
        "accepted": True,
        "transcript_id": _ID,
    }


# The issue's example: c1 scores 1.0 against located row L and unlocated row
# U; c2 matches only L.
_L = _gold("frobnicator lock release order", _L_QUOTE)
_U = _gold("quuxbar certificate expiry window", _U_QUOTE)
_C1 = _cand("both facts at once", f"{_L_QUOTE} and {_U_QUOTE}")
_C2 = _cand("the lock alone", _L_QUOTE)


def test_the_issue_example_scores_precision_one_in_both_orders() -> None:
    assert judge_eval._match_score(_C1, _L) == 1.0
    assert judge_eval._match_score(_C1, _U) == 1.0
    assert judge_eval._match_score(_C2, _L) == 1.0
    assert judge_eval._match_score(_C2, _U) is None
    for order in ([_C1, _C2], [_C2, _C1]):
        found = judge_eval._gold_match(order, {_ID: [_L]}, [_ID], {_ID: [_U]})
        # c1 -> U leaves precision, c2 -> L is the hit: 1 of 1.
        assert (found.matched, found.accepted, found.paired_with_excluded) == (
            1,
            1,
            1,
        )
        assert judge_eval._rate(found.matched, found.accepted) == 1.0


def test_the_greedy_figure_is_kept_beside_and_shows_the_order_dependence() -> None:
    forward = judge_eval._gold_match([_C1, _C2], {_ID: [_L]}, [_ID], {_ID: [_U]})
    reverse = judge_eval._gold_match([_C2, _C1], {_ID: [_L]}, [_ID], {_ID: [_U]})
    # Greedy, c1 first: c1 takes L on the tie, c2 is left, precision 0.5.
    assert (forward.greedy_matched, forward.greedy_accepted) == (1, 2)
    # Greedy, c2 first: c2 takes L, c1 takes U and leaves precision, 1.0.
    assert (reverse.greedy_matched, reverse.greedy_accepted) == (1, 1)
    assert reverse.greedy_paired_with_excluded == 1


# A full case: candidate A ties on gold rows G1 and G2; candidate B matches
# G1 only. The optimal assignment pairs both, whatever the gold order.
_G1 = _gold("frobnicator lock release order", _L_QUOTE)
_G2 = _gold("quuxbar certificate expiry window", _U_QUOTE)
_A = _cand("both facts at once", f"{_L_QUOTE} and {_U_QUOTE}")
_B = _cand("the lock alone", _L_QUOTE)


def test_a_full_case_tie_is_scored_the_same_in_either_gold_order() -> None:
    for gold in ([_G1, _G2], [_G2, _G1]):
        pairs, lone_c, lone_g = match_gold([_A, _B], gold)
        assert len(pairs) == 2
        assert (lone_c, lone_g) == ([], [])
        found = judge_eval._gold_match([_A, _B], {_ID: gold}, [_ID])
        assert (found.matched, found.accepted, found.gold_rows) == (2, 2, 2)


def test_the_greedy_matcher_gives_a_tie_to_the_earlier_gold_row() -> None:
    # Pins the comparison the greedy_* figures use: flipping its ``>`` to
    # ``>=`` hands the tie to the later row and fails here.
    pairs, _, _ = match_gold_greedy([_A], [_G1, _G2])
    assert pairs == [(0, 0)]
    pairs, _, _ = match_gold_greedy([_A], [_G2, _G1])
    assert pairs == [(0, 0)]
    # And the order dependence the optimal matcher removes.
    assert len(match_gold_greedy([_A, _B], [_G1, _G2])[0]) == 1
    assert len(match_gold_greedy([_A, _B], [_G2, _G1])[0]) == 2


def _pairs_by_content(
    candidates: list[dict[str, Any]], gold: list[GoldMemory]
) -> set[tuple[str, str]]:
    pairs, _, _ = match_gold(candidates, gold)
    return {(candidates[c]["title"], gold[g].text) for c, g in pairs}


def test_the_assignment_is_independent_of_both_orders() -> None:
    # Three candidates, three rows, with exact ties: a single candidate tie
    # (C ties on G1 and G2 and nothing else wants either) is broken by
    # content, so every permutation pairs the same contents.
    window = "the deploy window opens at noon on fridays"
    g3 = _gold("unrelated deploy window note", window)
    c = _cand("either fact will do", f"{_L_QUOTE} and {_U_QUOTE}")
    d = _cand("the deploy window", window)
    e = _cand("a fact nobody recorded", "a quote that no gold row contains at all")
    candidates = [c, d, e]
    gold = [_G1, _G2, g3]
    expected = _pairs_by_content(candidates, gold)
    assert len(expected) == 2
    for cand_order in itertools.permutations(candidates):
        for gold_order in itertools.permutations(gold):
            assert _pairs_by_content(list(cand_order), list(gold_order)) == expected


def test_unmatched_indexes_are_sorted_and_complete() -> None:
    e = _cand("a fact nobody recorded", "a quote that no gold row contains at all")
    pairs, lone_c, lone_g = match_gold([e, _B, e], [_G2, _G1])
    assert pairs == [(1, 1)]
    assert lone_c == [0, 2]
    assert lone_g == [0]
