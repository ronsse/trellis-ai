"""The precedent stage, with fake LLM clients only: no network, no key.

Every sample row and trace below is invented for these tests.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from trellis.learning import precedent_local
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.schemas.trace import Trace
from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import precedent as pv
from trellis_workers.model_eval.files import read_jsonl
from trellis_workers.model_eval.precedent import (
    ExpectedLesson,
    LLMPrecedentArm,
    match_lessons,
    precedent_metrics,
    run_eval,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _arm(**fields: Any) -> LLMPrecedentArm:
    return LLMPrecedentArm(
        **{
            "name": "llm-a",
            "kind": "llm",
            "model": "fake-model",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key_env": "FAKE_PRECEDENT_EVAL_KEY",
            "local": True,
        }
        | fields
    )


def _arm_dict(**fields: Any) -> dict[str, Any]:
    return {**_arm().model_dump(mode="json"), **fields}


def _trace(row_id: str, **fields: Any) -> dict[str, Any]:
    """An invented trace production would send: ok steps and a summary."""
    return {
        "source": "agent",
        "intent": f"repaint the garden gate {row_id} before the frost",
        "context": {"domain": "garden"},
        "steps": [
            {"step_type": "tool_call", "name": "sand_gate", "result": {"ok": True}},
            {"step_type": "tool_call", "name": "paint_gate", "result": {"ok": True}},
        ],
        "outcome": {"status": "success", "summary": f"gate {row_id} painted"},
    } | fields


def _row(
    row_id: str,
    verdict: str,
    lessons: list[dict[str, Any]] | None = None,
    *,
    sensitivity: str | None = "public",
    **extra: Any,
) -> dict[str, Any]:
    expected: dict[str, Any] = {"verdict": verdict}
    if lessons is not None:
        expected["lessons"] = lessons
    row: dict[str, Any] = {
        "id": row_id,
        "trace": _trace(row_id),
        "expected": expected,
        **extra,
    }
    if sensitivity is not None:
        row["sensitivity"] = sensitivity
    return row


def _lesson(kind: str, action: str, confidence: float = 0.9) -> dict[str, Any]:
    return {
        "kind": kind,
        "action": action,
        "trigger": "when the wood is still damp",
        "because": "the coat peels within a week",
        "confidence": confidence,
    }


def _reply(*lessons: dict[str, Any]) -> str:
    return json.dumps({"lessons": list(lessons)})


class FakeLLM:
    """Answers each call from *reply* (a function of the user prompt)."""

    _default_model = "fake-model"

    def __init__(
        self,
        calls: list[list[Any]],
        reply: Callable[[str], str] | None = None,
        *,
        raise_exc: Exception | None = None,
    ) -> None:
        self.calls = calls
        self._reply = reply or (lambda _prompt: _reply())
        self._raise = raise_exc

    async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
        self.calls.append(messages)
        if self._raise is not None:
            raise self._raise
        return LLMResponse(
            content=self._reply(messages[-1].content),
            model="fake-model",
            usage=TokenUsage(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        )


def _builder(
    calls: list[list[Any]], **fake: Any
) -> Callable[[LLMPrecedentArm], FakeLLM]:
    def build(arm: LLMPrecedentArm) -> FakeLLM:
        del arm
        return FakeLLM(calls, **fake)

    return build


def _by_gate(answers: dict[str, str]) -> Callable[[str], str]:
    """Reply with the answer mapped to the gate id the prompt names."""

    def reply(prompt: str) -> str:
        for gate, answer in answers.items():
            if f"garden gate {gate} " in prompt:
                return answer
        return _reply()

    return reply


# --- scoring -----------------------------------------------------------------

_SAMPLE = [
    _row("t1", "lesson", [{"kind": "avoid", "terms": ["damp", "Primer"]}]),
    _row("t2", "lesson", [{"kind": "do", "terms": ["dry run"]}]),
    _row("t3", "no_lesson"),
    _row("t4", "no_lesson"),
]

#: Right on every row: the lessons expected, in the direction expected.
_RIGHT = {
    "t1": _reply(_lesson("avoid", "Avoid primer on damp wood")),
    "t2": _reply(_lesson("do", "Do a dry run with a test plank first")),
    "t3": _reply(),
    "t4": _reply(),
}

#: Deliberately wrong: misses t1, inverts t2's direction, invents a t3 lesson.
_WRONG = {
    "t1": _reply(),
    "t2": _reply(_lesson("avoid", "Avoid a dry run with a test plank")),
    "t3": _reply(_lesson("do", "Always sing while sanding")),
    "t4": _reply(),
}


def test_the_scorer_ranks_a_deliberately_wrong_arm_below_a_right_one(
    tmp_path: Path,
) -> None:
    def build(arm: LLMPrecedentArm) -> FakeLLM:
        answers = _RIGHT if arm.name == "llm-right" else _WRONG
        return FakeLLM([], reply=_by_gate(answers))

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _SAMPLE),
            [_arm(name="llm-right"), _arm(name="llm-wrong")],
            tmp_path / "out",
            build_client=build,
        )
    right = report["arms"]["llm-right"]
    wrong = report["arms"]["llm-wrong"]
    assert right["outcomes"] == wrong["outcomes"] == {"ok": 4}
    assert right["accuracy"]["mean"] == 1.0
    assert right["false_lesson"]["count"] == right["missed_lesson"]["count"] == 0
    assert right["lessons"] == {
        "rows": 2,
        "expected": 2,
        "predicted": 2,
        "matched": 2,
        "precision": 1.0,
        "recall": 1.0,
    }
    # t1 missed, t2 right verdict in the wrong direction, t3 invented, t4 right.
    assert wrong["accuracy"]["mean"] == 0.5
    assert wrong["confusion"] == {
        "lesson": {"lesson": 1, "no_lesson": 1},
        "no_lesson": {"lesson": 1, "no_lesson": 1},
    }
    assert wrong["false_lesson"] == {
        "count": 1,
        "rate": 0.25,
        "false_positive_rate": 0.5,
    }
    assert wrong["missed_lesson"]["count"] == 1
    assert wrong["lessons"]["matched"] == 0
    assert wrong["lessons"]["precision"] == 0.0
    assert wrong["lessons"]["recall"] == 0.0
    assert report["common_rows"] == 4
    assert wrong["common"]["accuracy"]["mean"] == 0.5
    summary = json.loads((tmp_path / "out/summary-llm-wrong.json").read_text())
    assert summary["false_lesson"]["count"] == 1


def test_lessons_match_one_to_one_by_kind_and_every_term() -> None:
    lesson = ExpectedLesson(kind="avoid", terms=["damp", "primer"])
    hit = {"kind": "avoid", "action": "Avoid PRIMER", "trigger": "damp wood"}
    assert match_lessons([hit], [lesson]) == 1
    # One record cannot match two expected lessons.
    assert match_lessons([hit], [lesson, lesson]) == 1
    assert match_lessons([{**hit, "kind": "do"}], [lesson]) == 0
    assert match_lessons([{**hit, "trigger": "wet wood"}], [lesson]) == 0


def test_lesson_matching_does_not_depend_on_order() -> None:
    # The broad lesson fits both records, the narrow one only the first: a
    # greedy pass that hands the first record to the broad lesson scores 1.
    broad = ExpectedLesson(kind="avoid", terms=["primer"])
    narrow = ExpectedLesson(kind="avoid", terms=["primer", "damp"])
    damp = {"kind": "avoid", "action": "Avoid primer on damp wood"}
    cheap = {"kind": "avoid", "action": "Avoid cheap primer"}
    for records in ([damp, cheap], [cheap, damp]):
        for lessons in ([broad, narrow], [narrow, broad]):
            assert match_lessons(records, lessons) == 2


def test_an_empty_denominator_is_none_never_zero() -> None:
    m = precedent_metrics([])
    assert m["accuracy"] == {"mean": None, "ci95": None}
    assert m["model_verdict_accuracy"] is None
    assert m["false_lesson"] == {"count": 0, "rate": None, "false_positive_rate": None}
    assert m["lessons"]["precision"] is None
    assert m["lessons"]["recall"] is None


# --- running the distiller ---------------------------------------------------


def test_the_production_prompt_is_sent_and_the_cap_and_drops_apply(
    tmp_path: Path,
) -> None:
    rows = [_row("p1", "lesson"), _row("p2", "lesson")]
    calls: list[list[Any]] = []
    answers = {
        "p1": _reply(_lesson("avoid", "Avoid primer on damp wood", 0.95)),
        # Restates the intent: production drops it, so nothing is recorded.
        "p2": _reply(_lesson("do", "repaint the garden gate p2 before the frost")),
    }
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder(calls, reply=_by_gate(answers)),
        )
    trace = Trace.model_validate(rows[0]["trace"])
    assert [m.content for m in calls[0]] == [
        precedent_local.DISTILL_SYSTEM_PROMPT,
        precedent_local._trace_prompt(trace),
    ]
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"ok": 2}
    # p2's model said "lesson" but production kept nothing.
    assert arm["accuracy"]["mean"] == 0.5
    assert arm["model_verdict_accuracy"] == 1.0
    assert arm["dropped"] == {"restates_intent": 1}
    assert arm["prompt_tokens"] == 240
    by_id = {row["case_id"]: row for row in read_jsonl(tmp_path / "out/calls.jsonl")}
    assert by_id["p1"]["records"][0]["confidence"] == precedent_local.CONFIDENCE_CAP
    assert by_id["p1"]["model_id"] == "fake-model"
    assert by_id["p2"]["verdict"] == "lesson"
    assert by_id["p2"]["kept"] == 0


def test_a_trace_production_would_not_send_is_skipped_without_a_call(
    tmp_path: Path,
) -> None:
    covered = _row("s1", "lesson")
    # A failed attempt then a success of the same step: the deterministic tier's.
    covered["trace"]["steps"] = [
        {"step_type": "tool_call", "name": "paint_gate", "error": "brush too dry"},
        {
            "step_type": "tool_call",
            "name": "paint_gate",
            "args": {"brush": "wet"},
            "result": {"ok": True},
        },
    ]
    empty = _row("s2", "no_lesson")
    empty["trace"]["steps"] = []
    empty["trace"]["outcome"] = None
    calls: list[list[Any]] = []
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", [covered, empty]),
            [_arm()],
            tmp_path / "out",
            build_client=_builder(calls),
        )
    assert calls == []
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"skipped": 2}
    assert arm["skip_reasons"] == {"deterministic_covered": 1, "no_content": 1}
    assert arm["rows_scored"] == 0


_PRIVATE = "garden gate"


@pytest.mark.parametrize(
    ("fake", "kind", "error"),
    [
        ({"reply": lambda _p: "```json\n" + _reply() + "\n```"}, "unparsed", None),
        ({"reply": lambda _p: '{"lessons": [], "note": "x"}'}, "unparsed", None),
        (
            {"raise_exc": RuntimeError("upstream said garden gate sk-fake-sentinel")},
            "error",
            "RuntimeError",
        ),
    ],
    ids=["fenced-reply", "extra-key", "transport-error"],
)
def test_a_failed_call_is_counted_not_scored_and_served_as_no_lesson(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fake: dict[str, Any],
    kind: str,
    error: str | None,
) -> None:
    rows = [_row("f1", "lesson"), _row("f2", "no_lesson"), _row("f3", "no_lesson")]
    with capture_logs() as logs:
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([], **fake),
        )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"failed": 3}
    assert arm["failure_kinds"] == {kind: 3}
    assert arm["rows_scored"] == 0
    assert arm["accuracy"]["mean"] is None
    # Production records nothing for a failed call: right for f2 and f3, wrong
    # for f1 (reading a failure as a lesson would give 1/3).
    served = arm["accuracy_as_served"]
    assert served["mean"] == 0.6667
    assert served["rows"] == 3
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row.get("error") == error
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, json.dumps(report), repr(logs)):
        assert _PRIVATE not in text
        assert "sk-fake-sentinel" not in text


def test_a_slow_call_fails_as_a_timeout(tmp_path: Path) -> None:
    class Slow(FakeLLM):
        async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return await super().generate(messages=messages)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", [_row("w1", "no_lesson")]),
            [_arm()],
            tmp_path / "out",
            timeout=0.05,
            build_client=lambda arm: Slow([]),
        )
    assert report["arms"]["llm-a"]["failure_kinds"] == {"timeout": 1}
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["outcome"] == "failed"
    assert row["error"] == "TimeoutError"
    assert row["latency_s"] < 5


# --- egress ------------------------------------------------------------------

_EGRESS_ROWS = [
    _row("e1", "no_lesson", sensitivity="public"),
    _row("e2", "no_lesson", sensitivity="internal"),
    _row("e3", "no_lesson", sensitivity="confidential"),
    _row("e4", "no_lesson", sensitivity=None),
]


def test_a_local_arm_sends_every_row_whatever_its_label(tmp_path: Path) -> None:
    local: list[list[Any]] = []
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
            [_arm()],
            tmp_path / "out",
            build_client=_builder(local),
        )
    assert len(local) == 4
    assert report["arms"]["llm-a"]["outcomes"] == {"ok": 4}
    assert report["sample"]["unlabelled"] == 1
    assert report["common_rows"] == 4


def test_a_hosted_arm_is_refused_before_any_row_runs(tmp_path: Path) -> None:
    # Production refuses a non-local route for this consumer; a hosted arm
    # would withhold every row and leave no row common to every arm.
    sent: list[list[Any]] = []
    with capture_logs(), pytest.raises(EvalConfigError) as refused:
        run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
            [_arm(), _arm(name="llm-hosted", local=False)],
            tmp_path / "out",
            build_client=_builder(sent),
        )
    assert "'llm-hosted'" in str(refused.value)
    assert "precedent_distill" in str(refused.value)
    assert "non-local" in str(refused.value)
    assert sent == []
    assert not (tmp_path / "out").exists()


def _sample_row(row_id: str, sensitivity: str | None) -> pv.PrecedentSample:
    return pv.PrecedentSample.model_validate(
        _row(row_id, "no_lesson", sensitivity=sensitivity)
    )


def test_the_label_check_withholds_a_row_before_production_is_reached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refuse(*_a: Any, **_k: Any) -> None:
        msg = "production was reached"
        raise AssertionError(msg)

    monkeypatch.setattr(pv, "distill_trace_local", refuse)
    sent: list[list[Any]] = []
    for sensitivity in ("confidential", None):
        result = pv.distill_with_llm(
            _sample_row("w1", sensitivity),
            FakeLLM(sent),
            arm=_arm(local=False),
            local=False,
            timeout=5.0,
        )
        assert result.outcome == "withheld"
        assert result.columns == {"egress_reason": "label_above_route"}
    assert sent == []


def test_production_still_refuses_a_hosted_route_the_label_check_admits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Defence in depth behind run_eval's refusal: with a deliberately broken
    # gate that admits everything, production's own local-only check (which
    # reads the arm's route, not the caller's word) still sends nothing.
    monkeypatch.setattr(pv, "may_reach_route", lambda *_a, **_k: True)
    sent: list[list[Any]] = []
    result = pv.distill_with_llm(
        _sample_row("w2", "confidential"),
        FakeLLM(sent),
        arm=_arm(local=False),
        local=True,
        timeout=5.0,
    )
    assert sent == []
    assert result.outcome == "withheld"
    assert result.columns == {"egress_reason": "route_not_local"}


def test_the_route_locality_is_read_for_the_precedent_consumer() -> None:
    with pytest.raises(EvalConfigError, match=r"arm .llm-a.*not usable"):
        pv.arm_route_is_local(_arm(base_url=None))
    assert pv.arm_route_is_local(_arm()) is True
    assert pv.arm_route_is_local(_arm(local=False)) is False


# --- resume ------------------------------------------------------------------


def test_a_resume_skips_done_rows_and_refuses_a_changed_arm_or_sample(
    tmp_path: Path,
) -> None:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:2])
    out = tmp_path / "out"
    calls: list[list[Any]] = []
    with capture_logs():
        run_eval(sample, [_arm()], out, build_client=_builder(calls))
        assert len(calls) == 2
        run_eval(sample, [_arm()], out, build_client=_builder(calls))
        assert len(calls) == 2
        run_eval(
            sample,
            [_arm(input_usd_per_mtok=3.0, concurrency=2, api_key_env="OTHER_KEY")],
            out,
            build_client=_builder(calls),
        )
        assert len(calls) == 2
        with pytest.raises(EvalConfigError, match="different config"):
            run_eval(
                sample, [_arm(model="other-model")], out, build_client=_builder(calls)
            )
        _write_jsonl(sample, _EGRESS_ROWS[:3])
        with pytest.raises(EvalConfigError, match="sample_sha256"):
            run_eval(sample, [_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2


# --- inputs ------------------------------------------------------------------

_SENTINEL = "sk-fake-sentinel-7f3a9c"


def _bad(**fields: Any) -> dict[str, Any]:
    return {"id": "x", "trace": _trace("x"), "expected": {"verdict": "lesson"}} | (
        fields
    )


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        (_bad(expected={"verdict": _SENTINEL}), "verdict"),
        (_bad(expected={"verdict": "maybe"}), "verdict"),
        (_bad(expected="lesson"), "expected"),
        ({"id": "x", "trace": _trace("x")}, "expected"),
        (
            _bad(
                expected={
                    "verdict": "no_lesson",
                    "lessons": [{"kind": "do", "terms": [_SENTINEL]}],
                }
            ),
            "expected",
        ),
        (
            _bad(
                expected={
                    "verdict": "lesson",
                    "lessons": [{"kind": "maybe", "terms": ["t"]}],
                }
            ),
            "kind",
        ),
        (
            _bad(
                expected={"verdict": "lesson", "lessons": [{"kind": "do", "terms": []}]}
            ),
            "terms",
        ),
        (_bad(trace={"intent": _SENTINEL}), "trace"),
        (_bad(**{_SENTINEL: 1}), "<key>: Extra"),
    ],
    ids=[
        "unknown-verdict",
        "near-verdict",
        "expected-not-object",
        "no-expected",
        "lessons-without-lesson",
        "unknown-kind",
        "no-terms",
        "bad-trace",
        "unknown-field",
    ],
)
def test_a_bad_sample_row_is_refused_by_line_without_its_text(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    good = _row("ok", "no_lesson")
    good["trace"]["intent"] = "private words"
    sample = _write_jsonl(tmp_path / "s.jsonl", [good, row])
    with pytest.raises(EvalConfigError, match="line 2") as caught:
        pv.load_sample(sample)
    message = str(caught.value)
    assert problem in message
    assert _SENTINEL not in message
    assert "maybe" not in message
    assert "private words" not in message


def test_a_duplicate_sample_id_is_refused(tmp_path: Path) -> None:
    row = _row("same", "no_lesson")
    with pytest.raises(EvalConfigError, match="line 2: duplicate id"):
        pv.load_sample(_write_jsonl(tmp_path / "s.jsonl", [row, row]))


# --- command line ------------------------------------------------------------


def _argv(tmp_path: Path, arms: Path, output_format: str) -> list[str]:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    return ["--sample", str(sample), "--arms", str(arms), "--format", output_format]


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_the_command_refuses_a_hosted_arm_whatever_the_format(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(name="llm-h", local=False)]}))
    argv = _argv(tmp_path, arms, output_format)
    with capture_logs():
        code = pv.eval_precedent_main([*argv, "--output", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 1
    assert "arm 'llm-h' is not declared local" in captured.err
    assert "precedent_distill" in captured.err
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert "llm-h" in payload["error"]
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_the_command_exits_the_same_whatever_the_format(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    # The rows are written first with a fake client, so the command only
    # scores them: a resumed run builds no client.
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict()]}))
    argv = _argv(tmp_path, arms, output_format)
    with capture_logs():
        run_eval(Path(argv[1]), [_arm()], tmp_path / "out", build_client=_builder([]))
        ok = pv.eval_precedent_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["llm-a"]["rows_scored"] == 1
    else:
        assert "llm-a (llm): ok=1 failures: none" in out
        assert "common rows (scored by every arm): 1" in out
        assert "own (1): accuracy=1.0" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = pv.eval_precedent_main([*argv, "--output", str(tmp_path / "repo/o")])
    captured = capsys.readouterr()
    assert refused == 1
    assert "inside a git work tree" in captured.err
    if output_format == "json":
        assert json.loads(captured.out)["status"] == "error"


#: A key made only of letters and digits: it fits the variable-name pattern,
#: so only the messages themselves can keep it out of the output.
_NAME_SHAPED_KEY = "sk7f3a9cSENTINEL0"


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_a_key_typed_into_api_key_env_is_never_printed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    # The real client build: the variable is unset, so no client is built and
    # nothing is sent.
    monkeypatch.delenv(_NAME_SHAPED_KEY, raising=False)
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(api_key_env=_NAME_SHAPED_KEY)]}))
    argv = _argv(tmp_path, arms, output_format)
    with capture_logs() as logs:
        code = pv.eval_precedent_main([*argv, "--output", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'llm-a' set?" in captured.err
    for text in (captured.out, captured.err, repr(logs)):
        assert _NAME_SHAPED_KEY not in text


def test_the_command_is_dispatched_from_the_capture_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis_workers.session_capture import __main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(
        entry, "eval_precedent_main", lambda argv: seen.append(argv) or 0
    )
    assert entry.main(["eval-precedent", "--sample", "x"]) == 0
    assert seen == [["--sample", "x"]]


def test_an_arm_that_sets_max_tokens_is_refused(tmp_path: Path) -> None:
    """This stage sends production's own budget, so an arm's would be
    silently ignored and the run would not measure it (#1419)."""
    with pytest.raises(EvalConfigError, match=r"max_tokens.*llm-a"):
        run_eval(
            tmp_path / "never-read.jsonl",
            [_arm(max_tokens=64), _arm(name="llm-b")],
            tmp_path / "out",
        )
    assert not (tmp_path / "out").exists()
