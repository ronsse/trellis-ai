"""The judge eval's incremental case kind and its skip of over-window prompts.

Each measure here is also run against a deliberately defective subject, so a
guard that passes vacuously would show (docs/agent-guide/testing.md). Every
transcript, candidate and endpoint is synthetic; no client talks to a network.
"""

from __future__ import annotations

import ast
import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from trellis_workers.session_capture import distill, incremental, judge_eval
from trellis_workers.session_capture.__main__ import main as worker_main
from trellis_workers.session_capture.judge_eval import (
    CASE_KIND_FULL,
    CASE_KIND_INCREMENTAL,
    EvalConfigError,
    GoldMemory,
    repeat_check,
    run_eval,
    split_turn,
)
from trellis_workers.session_capture.transcripts import parse_session
from trellis_workers.session_capture.watermark import JudgeProgress

from .conftest import (
    assistant_turn,
    candidates_json,
    good_candidate,
    user_turn,
    write_transcript,
)
from .test_judge_eval import UsageClient, _arm, _dirs, _factory, _remote, _rows

# Two halves that share no long word, so where a fact came from is decidable.
_PRIOR_QUOTE = "the frobnicator schema migration must precede web boot"
_NEW_QUOTE = "rotate the quuxbar signing certificate every ninety days"


@pytest.fixture(autouse=True)
def _no_operator_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TRELLIS_CAPTURE_MAX_SALIENT_CHARS", raising=False)
    monkeypatch.delenv("TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS", raising=False)


def _two_part(session_id: str) -> list[dict[str, Any]]:
    """Four turns: the first two about one fact, the last two about another."""
    return [
        user_turn("why did the deploy fail on the web tier", session_id),
        assistant_turn(f"found it: {_PRIOR_QUOTE}", session_id=session_id),
        user_turn("separately, what about the signing certificate", session_id),
        assistant_turn(f"policy says: {_NEW_QUOTE}", session_id=session_id),
    ]


_PRIOR_CANDIDATE = good_candidate(
    title="Frobnicator schema migration precedes boot",
    memory=(
        "The frobnicator schema migration must precede the web boot, "
        "otherwise the boot probe fails on deploy."
    ),
    evidence=_PRIOR_QUOTE,
)
_NEW_CANDIDATE = good_candidate(
    title="Quuxbar signing certificate rotation",
    memory=(
        "Rotate the quuxbar signing certificate every ninety days, as the "
        "security policy requires for the release pipeline."
    ),
    evidence=_NEW_QUOTE,
)


# ---------------------------------------------------------------------------
# The split
# ---------------------------------------------------------------------------


def assert_split_is_on_a_boundary(
    split: Callable[[int, float], int | None],
) -> None:
    """Every split counts whole turns, leaves both parts non-empty, and is
    the documented ``floor(turns * fraction)`` wherever that is in range."""
    for turns_total in range(40):
        for fraction in (0.01, 0.25, 0.5, 0.6, 0.75, 0.99):
            got = split(turns_total, fraction)
            if turns_total < 2:
                assert got is None, (turns_total, fraction)
                continue
            assert isinstance(got, int), (turns_total, fraction, got)
            assert 1 <= got <= turns_total - 1, (turns_total, fraction, got)
            raw = math.floor(turns_total * fraction)
            if 1 <= raw <= turns_total - 1:
                assert got == raw, (turns_total, fraction, got)


def test_split_turn_is_deterministic_and_leaves_both_parts_non_empty() -> None:
    assert_split_is_on_a_boundary(split_turn)
    assert split_turn(4, 0.5) == 2
    assert split_turn(5, 0.5) == 2
    assert split_turn(2, 0.01) == 1
    assert split_turn(2, 0.99) == 1


@pytest.mark.parametrize(
    "defective",
    [
        # Unclamped: a small fraction leaves an empty prior part.
        lambda n, f: None if n < 2 else math.floor(n * f),
        # Rounds instead of flooring: not the documented rule.
        lambda n, f: None if n < 2 else min(n - 1, max(1, round(n * f))),
        # Splits a one-turn transcript, leaving an empty new part.
        lambda n, f: min(n - 1, max(1, math.floor(n * f))) if n else None,
    ],
)
def test_the_split_guard_catches_a_defective_split(
    defective: Callable[[int, float], int | None],
) -> None:
    with pytest.raises(AssertionError):
        assert_split_is_on_a_boundary(defective)


# ---------------------------------------------------------------------------
# The repeat measure
# ---------------------------------------------------------------------------

_PRIOR_TEXT = f"user: why did the deploy fail\nassistant: found it: {_PRIOR_QUOTE}"
_NEW_TEXT = f"user: what about the certificate\nassistant: policy says: {_NEW_QUOTE}"


def assert_repeat_measure(measure: Callable[..., Any]) -> None:
    """The repeat measure's contract, on fixed inputs."""

    def run(**kwargs: Any) -> Any:
        return measure(prior=_PRIOR_TEXT, new=_NEW_TEXT, **kwargs)

    # A memory grounded in the new part is not a repeat, even though the
    # judge was also shown the prior block.
    assert run(title="t", memory="m", evidence=_NEW_QUOTE).repeat is False
    # Grounded only in the prior block: a repeat.
    assert run(title="t", memory="m", evidence=_PRIOR_QUOTE).repeat is True
    # No usable quote: the wording decides. Words only the prior part has.
    assert (
        run(
            title="Frobnicator migration",
            memory="schema migration must precede boot",
            evidence="",
        ).repeat
        is True
    )
    # Words the new part has: not a repeat.
    assert (
        run(
            title="Quuxbar certificate",
            memory="rotate the signing certificate every ninety days",
            evidence="",
        ).repeat
        is False
    )
    # Too little wording to say anything: not measured, never guessed.
    assert run(title="a", memory="b c", evidence="").repeat is None


def test_repeat_check_meets_its_contract() -> None:
    assert_repeat_measure(repeat_check)
    lexical = repeat_check(
        title="Frobnicator migration",
        memory="schema migration must precede boot",
        evidence="",
        prior=_PRIOR_TEXT,
        new=_NEW_TEXT,
    )
    assert lexical.basis == judge_eval.REPEAT_BASIS_LEXICAL
    assert lexical.prior_only_share is not None
    assert lexical.prior_only_share >= judge_eval.REPEAT_PRIOR_ONLY_SHARE


def test_repeat_threshold_is_the_named_constant(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Five tokens, three of them prior-only: share 0.6.
    kwargs: dict[str, Any] = {
        "title": "frobnicator schema",
        "memory": "migration quuxbar certificate",
        "evidence": "",
        "prior": _PRIOR_TEXT,
        "new": _NEW_TEXT,
    }
    check = repeat_check(**kwargs)
    assert check.prior_only_share == pytest.approx(0.6)
    assert check.repeat is True
    monkeypatch.setattr(judge_eval, "REPEAT_PRIOR_ONLY_SHARE", 0.61)
    assert repeat_check(**kwargs).repeat is False


def _defective_against_whole_transcript(**kwargs: Any) -> Any:
    """Compares against prior + new: every grounded memory reads as a repeat."""
    whole = kwargs["prior"] + "\n" + kwargs["new"]
    return repeat_check(
        title=kwargs["title"],
        memory=kwargs["memory"],
        evidence=kwargs["evidence"],
        prior=whole,
        new="",
    )


def _defective_tokens_anywhere_in_prior(**kwargs: Any) -> Any:
    """Counts tokens in the prior block even when the new part has them too."""
    tokens = judge_eval._repeat_tokens(f"{kwargs['title']} {kwargs['memory']}")
    if len(tokens) < judge_eval.REPEAT_MIN_TOKENS:
        return judge_eval.RepeatCheck(repeat=None, basis="too_few_tokens")
    prior = judge_eval._repeat_tokens(kwargs["prior"] + " " + kwargs["new"])
    share = len(tokens & prior) / len(tokens)
    return judge_eval.RepeatCheck(repeat=share >= 0.5, basis="lexical")


@pytest.mark.parametrize(
    "defective",
    [_defective_against_whole_transcript, _defective_tokens_anywhere_in_prior],
)
def test_the_repeat_guard_catches_a_defective_measure(
    defective: Callable[..., Any],
) -> None:
    with pytest.raises(AssertionError):
        assert_repeat_measure(defective)


def test_the_elision_marker_is_not_read_as_prior_text() -> None:
    long_prior = "filler words " * 400 + _PRIOR_QUOTE
    tail = incremental._tail(long_prior, 200)
    assert tail.startswith("<elided ")
    stripped = judge_eval._strip_elision_marker(tail)
    assert "elided" not in stripped
    assert stripped.endswith(_PRIOR_QUOTE)
    assert judge_eval._strip_elision_marker("no marker here") == "no marker here"


# ---------------------------------------------------------------------------
# The incremental case, end to end
# ---------------------------------------------------------------------------


def test_incremental_case_judges_the_new_part_with_the_sweeps_prompt(
    tmp_path: Path,
) -> None:
    transcripts, out = _dirs(tmp_path)
    path = transcripts / "s1.jsonl"
    write_transcript(path, _two_part("sess-inc-1"))
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    arm = _arm("a")
    run_eval(
        transcripts,
        [arm],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    # The prompt is what the sweep builds for a session judged up to turn 2:
    # production's planner and prompt builder, nothing re-typed here.
    digest = parse_session(path)
    assert len(digest.turns) == 4
    plan = incremental.plan_judge(
        digest,
        JudgeProgress(
            turns=2, fingerprint=incremental.turns_fingerprint(digest.turns[:2])
        ),
        min_new_chars=0,
        idle=True,
    )
    expected = distill.build_distill_messages(
        incremental.slice_digest(digest, plan.start),
        salient_chars=arm.salient_chars,
        system_prompt=distill.PROMPT_VARIANTS[arm.prompt_variant],
        prior_context=plan.prior_context,
    )
    assert len(client.calls) == 1
    assert [m.content for m in client.calls[0]] == [m.content for m in expected]
    shown = client.calls[0][-1].content
    assert "<already_captured>" in shown
    assert _PRIOR_QUOTE in shown
    assert _NEW_QUOTE in shown

    (call,) = _rows(out / judge_eval.CALLS_FILE)
    assert call["transcript_id"] == "s1.jsonl" + judge_eval.INCREMENTAL_CASE_SUFFIX
    assert call["case_kind"] == CASE_KIND_INCREMENTAL
    assert call["source_transcript_id"] == "s1.jsonl"
    assert (call["split_turn"], call["turns_total"]) == (2, 4)
    assert call["prior_context_chars"] == len(plan.prior_context or "")
    (row,) = _rows(out / judge_eval.CANDIDATES_FILE)
    assert row["evidence_grounded"] is True
    assert (row["repeat"], row["repeat_basis"]) == (False, "evidence_in_new")


def test_full_and_incremental_results_are_never_blended(tmp_path: Path) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-inc-2"))
    # The full case (asked first) proposes the prior fact; the incremental
    # case proposes it again (a repeat) plus the new fact.
    client = UsageClient(
        [
            candidates_json(_PRIOR_CANDIDATE),
            candidates_json(_PRIOR_CANDIDATE, _NEW_CANDIDATE),
        ]
    )
    gold = {
        "s1.jsonl": [
            GoldMemory(
                transcript_id="s1.jsonl",
                text=_PRIOR_CANDIDATE["memory"],
                evidence=_PRIOR_QUOTE,
            ),
            GoldMemory(
                transcript_id="s1.jsonl",
                text=_NEW_CANDIDATE["memory"],
                evidence=_NEW_QUOTE,
            ),
        ]
    }
    report = run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        gold=gold,
        case_kinds=(CASE_KIND_FULL, CASE_KIND_INCREMENTAL),
    )
    summary = report["arms"]["a"]
    # Top level: the full case alone, as before case kinds existed.
    assert summary["case_kind"] == CASE_KIND_FULL
    assert (summary["transcripts"], summary["candidates_proposed"]) == (1, 1)
    assert summary["gold"]["gold_rows"] == 2
    assert summary["gold"]["precision"] == 1.0
    assert summary["gold"]["recall"] == 0.5
    assert "repeat_rate" not in summary
    # The incremental block: its own counts, the repeat rate, and gold for
    # the new part only (the prior-part row is the prior part's).
    block = summary[CASE_KIND_INCREMENTAL]
    assert block["case_kind"] == CASE_KIND_INCREMENTAL
    assert (block["transcripts"], block["candidates_proposed"]) == (1, 2)
    assert block["repeat_measured"] == 2
    assert block["repeat_rate"] == 0.5
    assert block["repeat_by_basis"] == {
        "evidence_in_new": 1,
        "evidence_in_prior_only": 1,
    }
    assert block["gold"]["gold_rows"] == 1
    assert block["gold"]["placement"]["gold_rows_prior_only_excluded"] == 1
    assert block["gold"]["matched"] == 1
    assert block["gold"]["precision"] == 0.5
    assert block["gold"]["recall"] == 1.0
    assert report["intersection"]["arms"]["a"]["gold_rows"] == 2
    assert report["incremental_intersection"]["arms"]["a"]["gold_rows"] == 1
    on_disk = json.loads((out / "summary-a.json").read_text())
    assert on_disk[CASE_KIND_INCREMENTAL]["repeat_rate"] == 0.5
    assert (out / "unmatched-candidates-a-incremental.jsonl").is_file()


def test_gold_is_kept_whole_when_the_transcript_cannot_be_reread(
    tmp_path: Path,
) -> None:
    gold = {
        "s1.jsonl": [
            GoldMemory(transcript_id="s1.jsonl", text="t", evidence=_PRIOR_QUOTE)
        ]
    }
    calls = [
        {
            "case_kind": CASE_KIND_INCREMENTAL,
            "source_transcript_id": "s1.jsonl",
            "split_turn": 2,
            "turns_total": 4,
        }
    ]
    derived, placement = judge_eval.incremental_gold(gold, calls, None)
    assert len(derived["s1.jsonl" + judge_eval.INCREMENTAL_CASE_SUFFIX]) == 1
    assert placement.transcripts_unavailable == 1
    # A transcript that changed since the run: the recorded split is stale.
    transcripts = tmp_path / "t"
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-inc-3")[:3])
    derived, placement = judge_eval.incremental_gold(gold, calls, transcripts)
    assert placement.transcripts_unavailable == 1
    assert placement.prior_only_excluded == 0


def test_a_transcript_too_short_to_split_is_skipped_unasked(tmp_path: Path) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(
        transcripts / "one.jsonl", [user_turn("a single long turn " * 40, "sess-1t")]
    )
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    report = run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    assert client.calls == []
    (call,) = _rows(out / judge_eval.CALLS_FILE)
    assert call["outcome"] == judge_eval.OUTCOME_SKIPPED_TOO_FEW_TURNS
    assert call["turns_total"] == 1
    block = report["arms"]["a"][CASE_KIND_INCREMENTAL]
    assert block["skipped_too_few_turns"] == 1
    assert block["judge_calls"] == 0


def test_a_changed_split_fraction_refuses_the_resume(tmp_path: Path) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-inc-4"))
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    kwargs: dict[str, Any] = {
        "client_factory": _factory(client),
        "local_of": _remote,
        "case_kinds": (CASE_KIND_INCREMENTAL,),
    }
    run_eval(transcripts, [_arm("a")], out, **kwargs)
    with pytest.raises(EvalConfigError):
        run_eval(transcripts, [_arm("a")], out, split_fraction=0.75, **kwargs)


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"case_kinds": ("partial",)}, "case kinds"),
        ({"case_kinds": ()}, "case kinds"),
        ({"split_fraction": 1.0}, "split fraction"),
        ({"split_fraction": 0.0}, "split fraction"),
    ],
)
def test_bad_case_settings_are_refused(
    tmp_path: Path, kwargs: dict[str, Any], match: str
) -> None:
    transcripts, out = _dirs(tmp_path)
    with pytest.raises(EvalConfigError, match=match):
        run_eval(
            transcripts,
            [_arm("a")],
            out,
            client_factory=_factory(UsageClient(["[]"])),
            local_of=_remote,
            **kwargs,
        )


def test_cli_runs_incremental_cases(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-inc-5"))
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm("a").model_dump()]}))
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    monkeypatch.setattr(judge_eval, "build_arm_client", lambda _arm: client)
    code = worker_main(
        [
            "eval-judge",
            "--transcripts",
            str(transcripts),
            "--arms",
            str(arms),
            "--output",
            str(out),
            "--case-kinds",
            "full,incremental",
            "--split-fraction",
            "0.5",
        ]
    )
    assert code == 0
    report = json.loads(capsys.readouterr().out)
    assert report["arms"]["a"]["transcripts"] == 1
    assert report["arms"]["a"][CASE_KIND_INCREMENTAL]["transcripts"] == 1


@pytest.mark.parametrize(
    "flags", [["--case-kinds", "partial"], ["--split-fraction", "1.5"]]
)
def test_cli_refuses_bad_case_flags(tmp_path: Path, flags: list[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        worker_main(
            [
                "eval-judge",
                "--transcripts",
                str(tmp_path),
                "--arms",
                str(tmp_path / "arms.json"),
                "--output",
                str(tmp_path / "out"),
                *flags,
            ]
        )
    assert exc.value.code == 2


# ---------------------------------------------------------------------------
# A prompt over the arm's declared context window (#1329 item 5)
# ---------------------------------------------------------------------------


def _long(session_id: str) -> list[dict[str, Any]]:
    records = _two_part(session_id)
    records[0] = user_turn("background " * 3000, session_id)
    return records


def assert_skip_is_counted_and_excluded(summary: dict[str, Any]) -> None:
    """One over-window transcript and one judged transcript, one gold row
    each, the judged one matched: the skip is counted by name, and neither
    gold denominator sees it."""
    assert summary["skipped_exceeds_context"] == 1
    assert summary["gold"]["gold_rows"] == 1
    assert summary["gold"]["gold_rows_excluded_not_judged"] == 1
    assert summary["gold"]["precision"] == 1.0
    assert summary["gold"]["recall"] == 1.0


def _skip_run(tmp_path: Path) -> tuple[dict[str, Any], UsageClient]:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "big.jsonl", _long("sess-big"))
    write_transcript(transcripts / "small.jsonl", _two_part("sess-small"))
    gold = {
        tid: [
            GoldMemory(
                transcript_id=tid,
                text=_NEW_CANDIDATE["memory"],
                evidence=_NEW_QUOTE,
            )
        ]
        for tid in ("big.jsonl", "small.jsonl")
    }
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    report = run_eval(
        transcripts,
        [_arm("tight", context_tokens=4096, salient_chars=200_000)],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        gold=gold,
    )
    return report["arms"]["tight"], client


def test_a_prompt_over_the_arms_window_is_skipped_counted_and_excluded(
    tmp_path: Path,
) -> None:
    summary, client = _skip_run(tmp_path)
    # Never sent: only the small transcript reached the client.
    assert len(client.calls) == 1
    assert summary["judge_calls"] == 1
    assert_skip_is_counted_and_excluded(summary)


def test_the_skip_guard_catches_a_skip_kept_in_the_denominator(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A defective scorer that treats an unavailable call as answered, so the
    # skipped transcript's gold row stays in the recall denominator, as if
    # the judge had read it and missed.
    monkeypatch.setattr(
        judge_eval,
        "_COMPLETED_OUTCOMES",
        judge_eval._COMPLETED_OUTCOMES | {distill.DistillOutcome.UNAVAILABLE.value},
    )
    summary, _ = _skip_run(tmp_path)
    assert summary["gold"]["gold_rows"] == 2
    with pytest.raises(AssertionError):
        assert_skip_is_counted_and_excluded(summary)


def test_the_skip_guard_catches_a_summary_that_never_names_the_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A defective summary that counts a reason the pre-flight never writes.
    monkeypatch.setattr(judge_eval, "UNAVAILABLE_PROMPT_TOO_LARGE", "never_written")
    summary, _ = _skip_run(tmp_path)
    assert summary["skipped_exceeds_context"] == 0
    with pytest.raises(AssertionError):
        assert_skip_is_counted_and_excluded(summary)


def test_skipped_exceeds_context_does_not_count_a_timeout(tmp_path: Path) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "big.jsonl", _long("sess-big-t"))
    write_transcript(transcripts / "small.jsonl", _two_part("sess-small-t"))
    slow = UsageClient([candidates_json(_NEW_CANDIDATE)], delay=1.0)
    report = run_eval(
        transcripts,
        [_arm("tight", context_tokens=4096, salient_chars=200_000)],
        out,
        timeout=0.05,
        client_factory=_factory(slow),
        local_of=_remote,
    )
    summary = report["arms"]["tight"]
    assert summary["timeouts"] == 1
    assert summary["skipped_exceeds_context"] == 1


_REASON_NAME = "UNAVAILABLE_PROMPT_TOO_LARGE"
# Import level kept: ``.distill`` is the sibling module, ``..distill`` is not.
_DISTILL_MODULES = {"distill", ".distill", "trellis_workers.session_capture.distill"}


def _folded_str(node: ast.AST) -> str | None:
    """The string *node* evaluates to when built only from string constants.

    Covers a plain constant (implicit concatenation is already one), ``+``
    and ``%`` over constants, f-string pieces made of constants, and ``"".join``
    of a literal list, so a literal split to dodge the guard still reads as
    the literal. Anything with a name or call in it is ``None``.
    """
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _folded_str(node.left), _folded_str(node.right)
        return None if left is None or right is None else left + right
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mod):
        return _folded_mod(node)
    if isinstance(node, ast.JoinedStr):
        pieces: list[str] = []
        for value in node.values:
            piece = _folded_str(
                value.value if isinstance(value, ast.FormattedValue) else value
            )
            if piece is None:
                return None
            pieces.append(piece)
        return "".join(pieces)
    return _folded_join(node)


def _folded_mod(node: ast.BinOp) -> str | None:
    """``"..." % arg`` or ``% (args, ...)`` over string constants, folded."""
    fmt = _folded_str(node.left)
    elts = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
    args = [_folded_str(element) for element in elts]
    if fmt is None or any(arg is None for arg in args):
        return None
    try:
        return fmt % tuple(args)
    except (TypeError, ValueError):
        return None


def _folded_join(node: ast.AST) -> str | None:
    """``sep.join([...])`` over string constants, folded; else ``None``."""
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "join"
        and len(node.args) == 1
        and isinstance(node.args[0], (ast.List, ast.Tuple))
        and not node.keywords
    ):
        sep = _folded_str(node.func.value)
        items: list[str] = []
        for element in node.args[0].elts:
            item = _folded_str(element)
            if item is None:
                return None
            items.append(item)
        return None if sep is None else sep.join(items)
    return None


def _annotated_reason(node: ast.AnnAssign) -> bool:
    return (
        isinstance(node.target, ast.Name)
        and node.target.id == _REASON_NAME
        and node.value is not None
    )


def _reason_bindings(tree: ast.Module) -> list[str]:
    """Each module-level binding of the reason name, as source text."""
    bound: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == _REASON_NAME for t in node.targets
        ):
            bound.append(ast.unparse(node.value))
        elif isinstance(node, ast.AnnAssign) and _annotated_reason(node):
            assert node.value is not None
            bound.append(ast.unparse(node.value))
        elif isinstance(node, ast.ImportFrom):
            bound.extend(
                f"{'.' * node.level}{node.module}.{alias.name}"
                for alias in node.names
                if (alias.asname or alias.name) == _REASON_NAME
            )
    return bound


def _is_distills_own(binding: str) -> bool:
    """*binding* reads the reason from distill, by attribute or import."""
    module, _, name = binding.rpartition(".")
    return name == _REASON_NAME and module in _DISTILL_MODULES


def assert_no_literal_copy(source: str) -> None:
    """*source* reads the too-large reason from distill and never spells it.

    An identity check (``is``) cannot see a literal copy: CPython interns
    short identifier-like strings, so a re-typed ``"prompt_too_large"`` is
    the same object as production's (#1356 N6). Read the source instead: no
    string expression built from constants may evaluate to the reason (a
    split literal included, #1375), and the name is bound exactly once, from
    distill, by assignment, annotated assignment or ``from ... import``.
    """
    tree = ast.parse(source)
    literal = distill.UNAVAILABLE_PROMPT_TOO_LARGE
    copies = sorted(
        {
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.expr) and _folded_str(node) == literal
        }
    )
    assert copies == [], f"a literal copy of {literal!r} on lines {copies}"
    bound = _reason_bindings(tree)
    assert len(bound) == 1, (
        f"{_REASON_NAME} must be bound exactly once at module level, from "
        f"distill; found {len(bound)} binding(s): {bound}"
    )
    assert _is_distills_own(bound[0]), (
        f"{_REASON_NAME} is bound to {bound[0]!r}, not to distill's own "
        f"constant; read it from distill rather than re-typing it"
    )


_JUDGE_EVAL_SOURCE = Path(judge_eval.__file__).read_text(encoding="utf-8")


def test_the_too_large_reason_is_productions_own() -> None:
    assert_no_literal_copy(_JUDGE_EVAL_SOURCE)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # The binding re-typed as a literal: interned, so `is` still passes.
        (
            "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
            'UNAVAILABLE_PROMPT_TOO_LARGE = "prompt_too_large"',
        ),
        # The binding kept, but one comparison re-typed beside it.
        (
            'if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE',
            'if c.get("unavailable_reason") == "prompt_too_large"',
        ),
        # A split literal: no single constant equals the reason (#1375).
        (
            'if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE',
            'if c.get("unavailable_reason") == "prompt_" + "too_large"',
        ),
        (
            'if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE',
            'if c.get("unavailable_reason") == "".join(["prompt_", "too_large"])',
        ),
        (
            'if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE',
            'if c.get("unavailable_reason") == f"prompt_{\'too\'}_large"',
        ),
        (
            'if c.get("unavailable_reason") == UNAVAILABLE_PROMPT_TOO_LARGE',
            'if c.get("unavailable_reason") == "prompt_%s_large" % "too"',
        ),
        # Bound twice, or from somewhere other than distill.
        (
            "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
            (
                "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE\n"
                "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE"
            ),
        ),
        (
            "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
            "UNAVAILABLE_PROMPT_TOO_LARGE = incremental.UNAVAILABLE_PROMPT_TOO_LARGE",
        ),
        # A relative import from a module two levels up is not the sibling.
        (
            "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
            "from ..distill import UNAVAILABLE_PROMPT_TOO_LARGE",
        ),
    ],
)
def test_the_literal_copy_guard_catches_a_retyped_reason(old: str, new: str) -> None:
    assert _JUDGE_EVAL_SOURCE.count(old) == 1
    defective = _JUDGE_EVAL_SOURCE.replace(old, new)
    with pytest.raises(AssertionError, match=r"\S"):
        assert_no_literal_copy(defective)


@pytest.mark.parametrize(
    "binding",
    [
        "UNAVAILABLE_PROMPT_TOO_LARGE: str = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
        "UNAVAILABLE_PROMPT_TOO_LARGE: Final = distill.UNAVAILABLE_PROMPT_TOO_LARGE",
        (
            "from trellis_workers.session_capture.distill import "
            "UNAVAILABLE_PROMPT_TOO_LARGE"
        ),
        "from .distill import UNAVAILABLE_PROMPT_TOO_LARGE",
    ],
)
def test_the_literal_copy_guard_accepts_a_harmless_rebinding(binding: str) -> None:
    # An annotated binding or a direct import still reads distill's own
    # constant; the guard rejected both (#1375).
    old = "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE"
    assert _JUDGE_EVAL_SOURCE.count(old) == 1
    assert_no_literal_copy(_JUDGE_EVAL_SOURCE.replace(old, binding))


def test_the_literal_copy_guard_names_what_it_found() -> None:
    old = "UNAVAILABLE_PROMPT_TOO_LARGE = distill.UNAVAILABLE_PROMPT_TOO_LARGE"
    with pytest.raises(AssertionError, match="found 0 binding"):
        assert_no_literal_copy(_JUDGE_EVAL_SOURCE.replace(old, "pass"))


# ---------------------------------------------------------------------------
# Gold placement for incremental cases
# ---------------------------------------------------------------------------

_INC_ID = "s1.jsonl" + judge_eval.INCREMENTAL_CASE_SUFFIX


def _placed(
    tmp_path: Path,
    records: list[dict[str, Any]],
    *rows: tuple[str, str],
    split: int = 2,
    full_text: bool = True,
) -> tuple[list[GoldMemory], Any]:
    """Place gold *rows* (text, evidence) on ``s1.jsonl`` split at *split*."""
    transcripts = tmp_path / "placed"
    write_transcript(transcripts / "s1.jsonl", records)
    turns_total = len(parse_session(transcripts / "s1.jsonl").turns)
    gold = {
        "s1.jsonl": [
            GoldMemory(transcript_id="s1.jsonl", text=text, evidence=evidence)
            for text, evidence in rows
        ]
    }
    calls = [
        {
            "case_kind": CASE_KIND_INCREMENTAL,
            "source_transcript_id": "s1.jsonl",
            "split_turn": split,
            "turns_total": turns_total,
        }
    ]
    derived, placement = judge_eval.incremental_gold(
        gold, calls, transcripts, full_text=full_text
    )
    return derived[_INC_ID], placement


def test_placement_folds_case_as_the_gold_matcher_does(tmp_path: Path) -> None:
    # The gold matcher folds case, so a row whose evidence differs from the
    # transcript only in case still matches a candidate quoting the prior
    # part. Placement must fold it too, or that row stays as new-part gold
    # and a repeat scores as a hit.
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-case"))
    gold = {
        "s1.jsonl": [
            GoldMemory(
                transcript_id="s1.jsonl",
                text=_PRIOR_CANDIDATE["memory"],
                evidence=_PRIOR_QUOTE.upper(),
            )
        ]
    }
    report = run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(UsageClient([candidates_json(_PRIOR_CANDIDATE)])),
        local_of=_remote,
        gold=gold,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    block = report["arms"]["a"][CASE_KIND_INCREMENTAL]["gold"]
    assert block["placement"]["gold_rows_prior_only_excluded"] == 1
    assert block["gold_rows"] == 0
    assert block["matched"] == 0
    assert block["precision"] == 0.0


def test_a_gold_row_found_in_neither_part_is_excluded_and_counted(
    tmp_path: Path,
) -> None:
    kept, placement = _placed(
        tmp_path,
        _two_part("sess-nowhere"),
        ("t", "a quote that this transcript never contains anywhere"),
        ("u", _NEW_QUOTE),
    )
    assert [row.evidence for row in kept] == [_NEW_QUOTE]
    assert placement.unlocated_excluded == 1
    assert placement.prior_only_excluded == 0
    assert placement.unplaceable_kept == 0
    assert placement.as_dict()["gold_rows_unlocated_excluded"] == 1


def test_a_gold_row_found_in_both_parts_is_kept(tmp_path: Path) -> None:
    records = _two_part("sess-both")
    records[3] = assistant_turn(
        f"policy says: {_NEW_QUOTE}; and again {_PRIOR_QUOTE}",
        session_id="sess-both",
    )
    kept, placement = _placed(tmp_path, records, ("t", _PRIOR_QUOTE))
    assert len(kept) == 1
    assert placement.prior_only_excluded == 0
    assert placement.unlocated_excluded == 0


def test_rows_with_no_or_short_evidence_are_kept_and_counted(tmp_path: Path) -> None:
    kept, placement = _placed(
        tmp_path, _two_part("sess-short"), ("t", ""), ("u", "migration")
    )
    assert len(kept) == 2
    assert placement.unplaceable_kept == 2
    assert placement.as_dict()["gold_rows_unplaceable_kept"] == 2


def _long_prior(session_id: str) -> list[dict[str, Any]]:
    """The prior part opens with the quote, then enough filler that the
    sweep's 1,500-character tail of it no longer shows the quote."""
    records = _two_part(session_id)
    records[0] = user_turn(f"{_PRIOR_QUOTE}. " + "background " * 300, session_id)
    records[1] = assistant_turn("noted, carrying on", session_id=session_id)
    return records


def test_placement_reads_the_whole_prior_part_the_repeat_check_only_its_tail(
    tmp_path: Path,
) -> None:
    # Placement asks whose gold row it is: the whole prior part was judged
    # before, so a row quoting it anywhere is the prior part's.
    kept, placement = _placed(
        tmp_path / "gold", _long_prior("sess-tail-g"), ("t", _PRIOR_QUOTE)
    )
    assert kept == []
    assert placement.prior_only_excluded == 1
    # The repeat check asks what the judge was shown as already captured:
    # only the tail, so a quote cut from the head is not a shown repeat.
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _long_prior("sess-tail-r"))
    client = UsageClient([candidates_json(_PRIOR_CANDIDATE)])
    run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    shown = client.calls[0][-1].content
    assert "<elided " in shown
    assert _PRIOR_QUOTE not in shown
    (row,) = _rows(out / judge_eval.CANDIDATES_FILE)
    assert row["repeat_basis"] == judge_eval.REPEAT_BASIS_LEXICAL


def test_the_elision_marker_does_not_count_as_prior_wording(tmp_path: Path) -> None:
    # A candidate worded only in the marker's own words: read as prior text,
    # every token would be prior-only and it would be a repeat.
    marker_words = good_candidate(
        title="Elided chars reason",
        memory="the original_size_chars and prior_context fields",
        evidence="",
    )
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _long_prior("sess-marker"))
    run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(UsageClient([candidates_json(marker_words)])),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    (row,) = _rows(out / judge_eval.CANDIDATES_FILE)
    assert row["repeat_basis"] == judge_eval.REPEAT_BASIS_LEXICAL
    assert row["repeat"] is False
    assert row["prior_only_share"] == 0.0


def test_the_runner_splits_at_the_requested_fraction(tmp_path: Path) -> None:
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part("sess-frac"))
    run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(UsageClient([candidates_json(_NEW_CANDIDATE)])),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
        split_fraction=0.75,
    )
    (call,) = _rows(out / judge_eval.CALLS_FILE)
    assert (call["split_turn"], call["turns_total"]) == (3, 4)


# ---------------------------------------------------------------------------
# Repeat-check edges
# ---------------------------------------------------------------------------


def test_a_quote_in_both_parts_is_grounded_in_the_new_part() -> None:
    check = repeat_check(
        title="t",
        memory="m",
        evidence=_NEW_QUOTE,
        prior=f"{_PRIOR_TEXT}\nassistant: earlier, {_NEW_QUOTE}",
        new=_NEW_TEXT,
    )
    assert (check.repeat, check.basis) == (False, judge_eval.REPEAT_BASIS_EVIDENCE_NEW)


def test_a_share_exactly_at_the_threshold_is_a_repeat() -> None:
    # Four tokens, two of them prior-only: share 0.5 exactly.
    check = repeat_check(
        title="frobnicator schema",
        memory="quuxbar certificate",
        evidence="",
        prior=_PRIOR_TEXT,
        new=_NEW_TEXT,
    )
    assert check.prior_only_share == judge_eval.REPEAT_PRIOR_ONLY_SHARE == 0.5
    assert check.repeat is True


@pytest.mark.parametrize(
    ("title", "memory"), [("frobnicator", "schema"), ("frobnicator", "")]
)
def test_fewer_than_three_tokens_is_not_measured(title: str, memory: str) -> None:
    # Every token is prior-only, so a lower floor would call it a repeat.
    check = repeat_check(
        title=title, memory=memory, evidence="", prior=_PRIOR_TEXT, new=_NEW_TEXT
    )
    assert check.repeat is None
    assert check.basis == judge_eval.REPEAT_BASIS_TOO_FEW_TOKENS


def test_the_skip_guard_catches_a_judge_that_sends_it_anyway(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The defective subject: a pre-flight that never fires, so the prompt is
    # sent and the reply scored as if the judge had read the transcript.
    monkeypatch.setattr(distill, "_prompt_exceeds_window", lambda *_a, **_k: False)
    summary, client = _skip_run(tmp_path)
    assert len(client.calls) == 2
    with pytest.raises(AssertionError):
        assert_skip_is_counted_and_excluded(summary)


# ---------------------------------------------------------------------------
# A candidate paired with an unlocated gold row (#1356)
# ---------------------------------------------------------------------------

# A command's output: salient text drops tool I/O, so placement can never find
# a gold row quoting it, even though the fact is in the new turns.
_TOOL_OUTPUT = "certificate quuxbar expires in 87 days rotation window open"


def _two_part_with_tool_output(session_id: str) -> list[dict[str, Any]]:
    """:func:`_two_part`, with a tool call and its output in the new part."""
    records = _two_part(session_id)
    records.insert(
        3,
        assistant_turn(
            "checking the certificate", "Bash", session_id=session_id, use_id="t-cert"
        ),
    )
    records.insert(
        4,
        {
            "type": "user",
            "uuid": "u-fake-tool-output-1356",
            "sessionId": session_id,
            "message": {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t-cert",
                        "content": [{"type": "text", "text": _TOOL_OUTPUT}],
                        "is_error": False,
                    }
                ],
            },
        },
    )
    return records


def _tool_output_gold(transcript_id: str = "s1.jsonl") -> GoldMemory:
    """The issue's gold row: the new candidate's wording, evidence quoting a
    command's output."""
    return GoldMemory(
        transcript_id=transcript_id,
        text=f"{_NEW_CANDIDATE['title']} {_NEW_CANDIDATE['memory']}",
        evidence=_TOOL_OUTPUT,
    )


def _nowhere_gold(transcript_id: str = "s1.jsonl") -> GoldMemory:
    """The new candidate's wording, evidence quoted nowhere in the transcript
    (not even in tool I/O), so placement cannot locate it."""
    return GoldMemory(
        transcript_id=transcript_id,
        text=f"{_NEW_CANDIDATE['title']} {_NEW_CANDIDATE['memory']}",
        evidence="a quote that this transcript never contains anywhere",
    )


def test_a_candidate_paired_with_an_unlocated_row_leaves_precision(
    tmp_path: Path,
) -> None:
    # The reproduction from #1356: the same candidate on the same transcript
    # is a perfect score as a full case, and was precision 0.0 as an
    # incremental one, because its gold row was excluded and it was not.
    # #1356 used evidence quoting tool output; since #1375 placement finds
    # that, so the unlocated row here quotes nothing in the transcript.
    transcripts, out = _dirs(tmp_path)
    write_transcript(transcripts / "s1.jsonl", _two_part_with_tool_output("s-1356"))
    report = run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(UsageClient([candidates_json(_NEW_CANDIDATE)])),
        local_of=_remote,
        gold={"s1.jsonl": [_nowhere_gold()]},
        case_kinds=(CASE_KIND_FULL, CASE_KIND_INCREMENTAL),
    )
    full = report["arms"]["a"]["gold"]
    assert (full["precision"], full["recall"]) == (1.0, 1.0)
    assert "candidates_paired_with_unlocated_excluded" not in full

    block = report["arms"]["a"][CASE_KIND_INCREMENTAL]
    assert block["candidates_accepted"] == 1
    gold = block["gold"]
    assert gold["placement"]["gold_rows_unlocated_excluded"] == 1
    assert gold["gold_rows"] == 0
    assert gold["candidates_paired_with_unlocated_excluded"] == 1
    assert gold["greedy_candidates_paired_with_unlocated_excluded"] == 1
    assert gold["matched"] == 0
    # Neither denominator has anything left: unscored, not a miss.
    assert gold["precision"] is None
    assert gold["recall"] is None
    assert (out / "unmatched-candidates-a-incremental.jsonl").read_text() == ""
    assert (out / "unmatched-gold-a-incremental.jsonl").read_text() == ""
    excluded = (out / "excluded-candidates-a-incremental.jsonl").read_text()
    assert [json.loads(line)["title"] for line in excluded.splitlines()] == [
        _NEW_CANDIDATE["title"]
    ]
    inter = report["incremental_intersection"]["arms"]["a"]
    assert inter["candidates_paired_with_unlocated_excluded"] == 1
    assert inter["precision"] is None


def _match(
    candidates: list[dict[str, Any]],
    kept: list[GoldMemory],
    unlocated: list[GoldMemory],
) -> Any:
    rows = [{**c, "accepted": True, "transcript_id": _INC_ID} for c in candidates]
    return judge_eval._gold_match(
        rows, {_INC_ID: kept}, [_INC_ID], {_INC_ID: unlocated}
    )


def test_two_candidates_and_one_unlocated_row_pair_one_to_one() -> None:
    # Decision: one-to-one, as the full case scores it. One candidate takes
    # the unlocated row and leaves both denominators; the other has nothing
    # left to pair with and is a precision miss, exactly as the second of
    # two restatements of one gold row is in a full case. Which one is
    # decided by content (#1375), here the reworded one is left.
    reworded = {**_NEW_CANDIDATE, "title": "Quuxbar signing certificate rotation due"}
    found = _match([_NEW_CANDIDATE, reworded], [], [_tool_output_gold(_INC_ID)])
    assert found.paired_with_excluded == 1
    assert (found.matched, found.accepted, found.gold_rows) == (0, 1, 0)
    assert found.unmatched_candidates == [
        {**reworded, "accepted": True, "transcript_id": _INC_ID}
    ]
    assert found.unmatched_gold == []


def test_a_tie_between_a_kept_and_an_unlocated_row_goes_to_the_kept_row() -> None:
    # Decision: after pairs and score, the assignment maximises pairs with
    # located rows, so on an equal score the candidate is a hit on the
    # located row, not dropped.
    located = GoldMemory(
        transcript_id=_INC_ID, text=_NEW_CANDIDATE["memory"], evidence=_NEW_QUOTE
    )
    unlocated = _tool_output_gold(_INC_ID)
    assert judge_eval._match_score(_NEW_CANDIDATE, located) == 1.0
    assert judge_eval._match_score(_NEW_CANDIDATE, unlocated) == 1.0
    found = _match([_NEW_CANDIDATE], [located], [unlocated])
    assert found.paired_with_excluded == 0
    assert (found.matched, found.accepted, found.gold_rows) == (1, 1, 1)
    # The unlocated row it left unpaired is excluded, never a recall miss.
    assert found.unmatched_gold == []


def test_the_kept_row_wins_a_tie_whatever_else_is_in_the_case() -> None:
    # The tie goes to the located row because the assignment ranks located
    # pairs, not because of where the rows sit: with an unpaired candidate
    # sorted ahead of the tied one, column order alone hands it the
    # unlocated row (#1375).
    located = GoldMemory(
        transcript_id=_INC_ID, text=_NEW_CANDIDATE["memory"], evidence=_NEW_QUOTE
    )
    unlocated = _tool_output_gold(_INC_ID)
    # Same keys as the tied candidate, and evidence that sorts first.
    stray = good_candidate(
        title="zz", memory="zz", evidence="aaa a quote no gold row contains"
    )
    assert judge_eval._match_score(stray, located) is None
    assert judge_eval._match_score(stray, unlocated) is None
    for order in ([stray, _NEW_CANDIDATE], [_NEW_CANDIDATE, stray]):
        found = _match(order, [located], [unlocated])
        assert found.paired_with_excluded == 0
        assert (found.matched, found.accepted, found.gold_rows) == (1, 2, 1)


def test_a_better_score_on_the_unlocated_row_takes_the_candidate() -> None:
    # Decision: otherwise the best score wins, as in a full case, so a
    # candidate that is plainly the unlocated row's leaves precision and the
    # weaker located row stays a recall miss.
    located = GoldMemory(
        transcript_id=_INC_ID,
        text=_NEW_CANDIDATE["memory"],
        evidence=_NEW_QUOTE,
    )
    unlocated = _tool_output_gold(_INC_ID)
    candidate = {**_NEW_CANDIDATE, "evidence": "a paraphrase quoted nowhere"}
    located_score = judge_eval._match_score(candidate, located)
    assert located_score is not None
    assert located_score < 1.0
    assert judge_eval._match_score(candidate, unlocated) == 1.0
    found = _match([candidate], [located], [unlocated])
    assert found.paired_with_excluded == 1
    assert (found.matched, found.accepted, found.gold_rows) == (0, 0, 1)
    assert [row["evidence"] for row in found.unmatched_gold] == [_NEW_QUOTE]


def test_placement_counters_cover_only_the_arms_completed_transcripts(
    tmp_path: Path,
) -> None:
    # The counters were global, so per arm they did not add back to the gold
    # rows before exclusion. They are now per arm, over what it completed.
    other = "s2.jsonl" + judge_eval.INCREMENTAL_CASE_SUFFIX
    row = _tool_output_gold(_INC_ID)
    placement = judge_eval._GoldPlacement(
        {
            _INC_ID: judge_eval._CasePlacement(prior_only_excluded=1, unlocated=[row]),
            other: judge_eval._CasePlacement(
                prior_only_excluded=2, unlocated=[row, row], unavailable=False
            ),
        }
    )
    derived = {_INC_ID: [row], other: []}
    calls = [
        {"transcript_id": _INC_ID, "outcome": distill.DistillOutcome.EMPTY.value},
        {
            "transcript_id": other,
            "outcome": distill.DistillOutcome.UNAVAILABLE.value,
            "unavailable_reason": "timeout",
        },
    ]
    block = judge_eval._gold_block(
        _arm("a"), calls, [], derived, tmp_path, placement=placement
    )
    counts = block["placement"]
    assert counts["gold_rows_prior_only_excluded"] == 1
    assert counts["gold_rows_unlocated_excluded"] == 1
    # One kept, one prior-only, one unlocated: the completed transcript's three.
    assert (
        block["gold_rows"]
        + counts["gold_rows_prior_only_excluded"]
        + counts["gold_rows_unlocated_excluded"]
    ) == 3
    assert placement.unlocated_excluded == 3


def test_placement_normalises_the_transcript_not_only_the_gold(
    tmp_path: Path,
) -> None:
    # #1356 N1: the transcript, not the gold row, differs in case and
    # punctuation. Without normalising the parts, a lowercase needle is never
    # found in real text and every row with long evidence reads unlocated.
    records = _two_part("sess-caps")
    records[3] = assistant_turn(
        "Policy says: Rotate the Quuxbar signing-certificate, every ninety days!",
        session_id="sess-caps",
    )
    kept, placement = _placed(tmp_path, records, ("t", _NEW_QUOTE))
    assert [row.evidence for row in kept] == [_NEW_QUOTE]
    assert placement.unlocated_excluded == 0


def test_an_empty_transcript_is_skipped_as_empty_not_as_too_short(
    tmp_path: Path,
) -> None:
    # The runner's is_empty short-circuit is not equivalent to its removal:
    # without it an empty transcript reaches the splitter and is recorded as
    # too few turns, a different outcome from the full case's.
    transcripts, out = _dirs(tmp_path)
    write_transcript(
        transcripts / "empty.jsonl",
        [
            {
                "type": "user",
                "uuid": "u-fake-empty-1356",
                "sessionId": "sess-empty",
                "message": {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t-x",
                            "content": [{"type": "text", "text": "output only"}],
                            "is_error": False,
                        }
                    ],
                },
            }
        ],
    )
    assert parse_session(transcripts / "empty.jsonl").is_empty
    client = UsageClient([candidates_json(_NEW_CANDIDATE)])
    run_eval(
        transcripts,
        [_arm("a")],
        out,
        client_factory=_factory(client),
        local_of=_remote,
        case_kinds=(CASE_KIND_INCREMENTAL,),
    )
    assert client.calls == []
    (call,) = _rows(out / judge_eval.CALLS_FILE)
    assert call["outcome"] == judge_eval.OUTCOME_SKIPPED_EMPTY


# ---------------------------------------------------------------------------
# Placement against the full text, tool I/O included (#1375)
# ---------------------------------------------------------------------------

_COMMAND = "openssl x509 -enddate -noout -in quuxbar-signing.pem"


def _tool_call(
    session_id: str, use_id: str, command: str, output: str
) -> list[dict[str, Any]]:
    """A tool call with *command*, then its *output*: two records, no turn.

    The call carries no text block, so it adds no turn and the I/O falls
    between the turns around it.
    """
    call = assistant_turn("", "Bash", session_id=session_id, use_id=use_id)
    call["message"]["content"] = [
        {**call["message"]["content"][1], "input": {"command": command}}
    ]
    result = {
        "type": "user",
        "uuid": f"u-fake-tool-output-{use_id}",
        "sessionId": session_id,
        "message": {
            "role": "user",
            "content": [
                {
                    "type": "tool_result",
                    "tool_use_id": use_id,
                    "content": [{"type": "text", "text": output}],
                    "is_error": False,
                }
            ],
        },
    }
    return [call, result]


def test_a_row_quoting_new_part_tool_output_is_located_and_kept(
    tmp_path: Path,
) -> None:
    records = _two_part_with_tool_output("s-full-new")
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert [row.evidence for row in kept] == [_TOOL_OUTPUT]
    assert placement.unlocated_excluded == 0
    assert placement.full_text_kept == 1
    assert placement.as_dict()["gold_rows_kept_by_full_text"] == 1


def test_without_the_full_text_the_same_row_is_unlocated(tmp_path: Path) -> None:
    # The measurement arm, and the behaviour before #1375.
    records = _two_part_with_tool_output("s-full-off")
    kept, placement = _placed(
        tmp_path, records, ("t", _TOOL_OUTPUT), split=2, full_text=False
    )
    assert kept == []
    assert placement.unlocated_excluded == 1
    assert placement.full_text_kept == 0


def test_a_row_quoting_a_tool_input_is_located(tmp_path: Path) -> None:
    records = _two_part("s-full-input")
    records[3:3] = _tool_call("s-full-input", "t-in", _COMMAND, "notAfter=never")
    kept, placement = _placed(tmp_path, records, ("t", _COMMAND), split=2)
    assert [row.evidence for row in kept] == [_COMMAND]
    assert placement.full_text_kept == 1


def test_a_row_quoting_prior_part_tool_output_is_the_prior_parts(
    tmp_path: Path,
) -> None:
    # The repeat blind spot: such a row was unlocated, so a candidate
    # repeating it left precision instead of being scored as a repeat.
    records = _two_part("s-full-prior")
    records[1:1] = _tool_call("s-full-prior", "t-prior", "ls", _TOOL_OUTPUT)
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert kept == []
    assert placement.prior_only_excluded == 1
    assert placement.full_text_prior_only == 1
    assert placement.unlocated_excluded == 0


def test_tool_io_between_the_parts_belongs_to_the_prior_part(tmp_path: Path) -> None:
    # Output read after the last prior turn and before the first new one was
    # seen before the split.
    records = _two_part("s-full-edge")
    records[2:2] = _tool_call("s-full-edge", "t-edge", "ls", _TOOL_OUTPUT)
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert kept == []
    assert placement.full_text_prior_only == 1


def test_a_row_salient_text_places_never_moves(tmp_path: Path) -> None:
    # Salient text first: a new-part quote also in prior tool output stays
    # kept, and a prior-part quote also in new tool output stays excluded.
    records = _two_part("s-full-stay")
    records[1:1] = _tool_call("s-full-stay", "t-a", "cat a", _NEW_QUOTE)
    records[5:5] = _tool_call("s-full-stay", "t-b", "cat b", _PRIOR_QUOTE)
    kept, placement = _placed(
        tmp_path, records, ("t", _NEW_QUOTE), ("u", _PRIOR_QUOTE), split=2
    )
    assert [row.evidence for row in kept] == [_NEW_QUOTE]
    assert placement.prior_only_excluded == 1
    assert (placement.full_text_kept, placement.full_text_prior_only) == (0, 0)


def test_sidechain_tool_output_is_dropped_as_its_turns_are(tmp_path: Path) -> None:
    records = _two_part("s-full-side")
    side = _tool_call("s-full-side", "t-side", "ls", _TOOL_OUTPUT)
    for record in side:
        record["isSidechain"] = True
    records[3:3] = side
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert kept == []
    assert placement.unlocated_excluded == 1


def test_an_all_sidechain_file_keeps_its_tool_output(tmp_path: Path) -> None:
    # With no main thread parse_session keeps sidechain turns, so the full
    # read must keep sidechain tool I/O too rather than drop it always.
    records = _two_part("s-full-allside")
    records[3:3] = _tool_call("s-full-allside", "t-all", "ls", _TOOL_OUTPUT)
    for record in records:
        record["isSidechain"] = True
    assert len(_parse_turns(records, tmp_path)) == 4
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert [row.evidence for row in kept] == [_TOOL_OUTPUT]
    assert placement.full_text_kept == 1


def test_a_bare_string_tool_result_is_read(tmp_path: Path) -> None:
    records = _two_part("s-full-bare")
    call = _tool_call("s-full-bare", "t-bare", "ls", _TOOL_OUTPUT)
    call[1]["message"]["content"][0]["content"] = _TOOL_OUTPUT
    records[3:3] = call
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert [row.evidence for row in kept] == [_TOOL_OUTPUT]
    assert placement.full_text_kept == 1


def test_a_tool_input_nested_past_the_recursion_limit_is_unavailable(
    tmp_path: Path,
) -> None:
    # A tool input that parses as JSON but is nested deeper than the
    # interpreter will recurse must not crash placement: the transcript is
    # counted as unavailable to the full read (#1375 review N2).
    depth = next((d for d in (600, 1200, 2000) if _parses_but_overflows(d)), None)
    assert depth is not None, "no depth both parses and overflows here"
    records = _two_part_with_tool_output("s-full-deep")
    deep = _tool_call("s-full-deep", "t-deep", "ls", "notAfter=never")[0]
    deep["message"]["content"][0]["input"] = {"command": "@@DEEP@@"}
    records[3:3] = [deep]
    path = tmp_path / "placed" / "s1.jsonl"
    write_transcript(path, records)
    nested = "[" * depth + '"x"' + "]" * depth
    path.write_text(
        path.read_text(encoding="utf-8").replace('"@@DEEP@@"', nested),
        encoding="utf-8",
    )
    digest = parse_session(path)
    assert judge_eval._full_parts_at(path, 2, digest) is None
    kept, placement = judge_eval.incremental_gold(
        {
            "s1.jsonl": [
                GoldMemory(transcript_id="s1.jsonl", text="t", evidence=_TOOL_OUTPUT)
            ]
        },
        [
            {
                "case_kind": CASE_KIND_INCREMENTAL,
                "source_transcript_id": "s1.jsonl",
                "split_turn": 2,
                "turns_total": len(digest.turns),
            }
        ],
        path.parent,
    )
    assert kept[_INC_ID] == []
    assert placement.unlocated_excluded == 1
    assert placement.as_dict()["transcripts_full_text_unavailable"] == 1


def _parses_but_overflows(depth: int) -> bool:
    nested = "[" * depth + '"x"' + "]" * depth
    try:
        value = json.loads(nested)
    except RecursionError:
        return False
    try:
        judge_eval._tool_input_text(value)
    except RecursionError:
        return True
    return False


def _parse_turns(records: list[dict[str, Any]], tmp_path: Path) -> list[Any]:
    path = tmp_path / "probe" / "s1.jsonl"
    write_transcript(path, records)
    return list(parse_session(path).turns)


def test_the_full_text_refuses_a_transcript_whose_turns_disagree(
    tmp_path: Path,
) -> None:
    # The guard that keeps a row from being placed on the wrong side: the
    # full read must see exactly the digest's turns, or it reads nothing.
    path = tmp_path / "s1.jsonl"
    write_transcript(path, _two_part_with_tool_output("s-full-guard"))
    digest = parse_session(path)
    assert judge_eval._full_parts_at(path, 2, digest) is not None
    other = tmp_path / "s2.jsonl"
    write_transcript(other, _two_part("s-full-other")[:3])
    assert judge_eval._full_parts_at(path, 2, parse_session(other)) is None
    assert judge_eval._full_parts_at(tmp_path / "missing.jsonl", 2, digest) is None


def test_a_full_text_mismatch_is_counted_and_leaves_the_row_unlocated(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(judge_eval, "_full_parts_at", lambda *a, **k: None)
    records = _two_part_with_tool_output("s-full-miss")
    kept, placement = _placed(tmp_path, records, ("t", _TOOL_OUTPUT), split=2)
    assert kept == []
    assert placement.unlocated_excluded == 1
    assert placement.as_dict()["transcripts_full_text_unavailable"] == 1
