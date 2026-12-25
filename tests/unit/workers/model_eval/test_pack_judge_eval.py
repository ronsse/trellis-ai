"""The pack-judge stage, with fake LLM clients only: no network, no key.

Every sample row below is invented for these tests.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from trellis.core.elision import elide_text
from trellis.learning import pack_judge as production
from trellis.llm.types import LLMResponse, TokenUsage
from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import pack_judge as pj
from trellis_workers.model_eval.files import read_jsonl
from trellis_workers.model_eval.pack_judge import (
    LLMPackJudgeArm,
    label_metrics,
    run_eval,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _arm(**fields: Any) -> LLMPackJudgeArm:
    return LLMPackJudgeArm(
        **{
            "name": "llm-a",
            "kind": "llm",
            "model": "fake-model",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key_env": "FAKE_PACK_JUDGE_EVAL_KEY",
        }
        | fields
    )


def _arm_dict(**fields: Any) -> dict[str, Any]:
    return {**_arm().model_dump(mode="json"), **fields}


def _row(
    row_id: str, expected: str, *, sensitivity: str | None = "public", **extra: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": row_id,
        "intent": f"repaint the fence at plot {row_id} before the frost",
        "item_text": f"plot {row_id} fence: two coats, oil-based, dry for a day",
        "expected": expected,
        **extra,
    }
    if sensitivity is not None:
        row["sensitivity"] = sensitivity
    return row


class FakeLLM:
    """Answers each call from *reply* (a function of the user prompt)."""

    _default_model = "fake-model"

    def __init__(
        self,
        calls: list[dict[str, Any]],
        reply: Callable[[str], str] | None = None,
        *,
        raise_exc: Exception | None = None,
    ) -> None:
        self.calls = calls
        self._reply = reply or (lambda _prompt: "helpful")
        self._raise = raise_exc

    async def generate(self, *, messages: list[Any], **kwargs: Any) -> LLMResponse:
        self.calls.append({"messages": messages, **kwargs})
        if self._raise is not None:
            raise self._raise
        return LLMResponse(
            content=self._reply(messages[-1].content),
            model="fake-model",
            usage=TokenUsage(prompt_tokens=80, completion_tokens=2, total_tokens=82),
        )


def _builder(
    calls: list[dict[str, Any]], **fake: Any
) -> Callable[[LLMPackJudgeArm], FakeLLM]:
    def build(arm: LLMPackJudgeArm) -> FakeLLM:
        del arm
        return FakeLLM(calls, **fake)

    return build


def _by_plot(answers: dict[str, str], default: str = "helpful") -> Callable[[str], str]:
    """Reply with the answer mapped to the plot id the prompt names."""

    def reply(prompt: str) -> str:
        for plot, answer in answers.items():
            if f"plot {plot} " in prompt:
                return answer
        return default

    return reply


# --- scoring -----------------------------------------------------------------

#: (expected, predicted), hand-scored in the test below.
_HAND_PAIRS: list[tuple[str, str]] = [
    ("helpful", "helpful"),
    ("helpful", "helpful"),
    ("helpful", "unhelpful"),
    ("unhelpful", "unhelpful"),
    ("unhelpful", "helpful"),
    ("unhelpful", "unsure"),
    ("unsure", "unsure"),
    ("unsure", "helpful"),
]


def test_label_metrics_on_a_hand_computed_case() -> None:
    m = label_metrics(_HAND_PAIRS)
    assert m["rows"] == 8
    assert m["correct"] == 4
    assert m["agreement"]["mean"] == 0.5
    low, high = m["agreement"]["ci95"]
    assert low <= 0.5 <= high
    assert m["confusion"] == {
        "helpful": {"helpful": 2, "unhelpful": 1, "unsure": 0},
        "unhelpful": {"helpful": 1, "unhelpful": 1, "unsure": 1},
        "unsure": {"helpful": 1, "unhelpful": 0, "unsure": 1},
    }
    per = m["per_label"]
    assert (per["helpful"]["precision"], per["helpful"]["recall"]) == (0.5, 0.6667)
    assert (per["unhelpful"]["precision"], per["unhelpful"]["recall"]) == (
        0.5,
        0.3333,
    )
    assert (per["unsure"]["precision"], per["unsure"]["recall"]) == (0.5, 0.5)
    assert per["helpful"]["predicted"] == 4
    assert per["unhelpful"]["expected"] == 3
    # Production's kappa over the 2x2 helpful/unhelpful cells: a=2 b=1 c=1 d=1.
    kappa, _ = production.cohens_kappa(2, 1, 1, 1)
    assert kappa is not None
    assert m["kappa"] == round(kappa, 4)
    assert m["kappa_n"] == 5
    assert m["kappa_unavailable"] is None


def test_an_empty_denominator_is_none_never_zero() -> None:
    m = label_metrics([])
    assert m["agreement"] == {"mean": None, "ci95": None}
    assert m["per_label"]["helpful"]["precision"] is None
    assert m["per_label"]["helpful"]["recall"] is None
    assert m["kappa"] is None
    assert m["kappa_unavailable"] is not None
    one = label_metrics([("helpful", "helpful")])
    assert one["per_label"]["unsure"] == {
        "expected": 0,
        "predicted": 0,
        "precision": None,
        "recall": None,
    }


# --- running the judge -------------------------------------------------------


@pytest.mark.parametrize("label", ["helpful", "unhelpful", "unsure"])
def test_each_label_is_scored_through_the_production_prompt(
    tmp_path: Path, label: str
) -> None:
    long_intent = "tidy the shed " * 200 + "today"
    rows = [_row("r1", label.upper(), intent=long_intent)]
    calls: list[dict[str, Any]] = []
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder(calls, reply=lambda _p: f" {label.title()}. "),
        )
    # Production's messages, elision and call settings, byte for byte.
    sent = calls[0]
    assert [m.role for m in sent["messages"]] == ["system", "user"]
    assert sent["messages"][0].content == production.JUDGE_SYSTEM_PROMPT
    assert sent["messages"][1].content == production.JUDGE_USER_TEMPLATE.format(
        intent=elide_text(long_intent, production.MAX_INTENT_CHARS),
        item=elide_text(rows[0]["item_text"], production.MAX_ITEM_CHARS),
    )
    assert sent["temperature"] == production.JUDGE_TEMPERATURE
    assert sent["max_tokens"] == production.MAX_ANSWER_TOKENS
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"ok": 1}
    assert arm["agreement"]["mean"] == 1.0
    assert arm["confusion"][label][label] == 1
    assert arm["parse_failures"] == 0
    assert arm["prompt_tokens"] == 80
    assert report["prompt_fingerprint"] == production.prompt_fingerprint()
    assert report["prompt_version"] == production.PROMPT_VERSION
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["predicted"] == label
    assert row["reported_model"] == "fake-model"
    assert row["prompt_fingerprint"] == production.prompt_fingerprint()


def test_a_wrong_arm_is_told_apart_from_a_right_one(tmp_path: Path) -> None:
    """The scorer's own proof: an arm that inverts every answer scores as wrong."""
    rows = [
        _row("w1", "helpful"),
        _row("w2", "helpful"),
        _row("w3", "unhelpful"),
        _row("w4", "unhelpful"),
        _row("w5", "unsure"),
    ]
    truth = {row["id"]: row["expected"] for row in rows}
    inverted = {"helpful": "unhelpful", "unhelpful": "helpful", "unsure": "helpful"}

    def build(arm: LLMPackJudgeArm) -> FakeLLM:
        answers = (
            truth if arm.name == "right" else {k: inverted[v] for k, v in truth.items()}
        )
        return FakeLLM([], reply=_by_plot(answers))

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm(name="right"), _arm(name="wrong", model="other-model")],
            tmp_path / "out",
            build_client=build,
        )
    right, wrong = report["arms"]["right"], report["arms"]["wrong"]
    assert right["agreement"]["mean"] == 1.0
    assert right["kappa"] == 1.0
    assert all(v["recall"] == 1.0 for v in right["per_label"].values())
    assert wrong["agreement"]["mean"] == 0.0
    assert wrong["per_label"]["unhelpful"]["recall"] == 0.0
    assert wrong["per_label"]["helpful"]["precision"] == 0.0
    assert wrong["confusion"]["helpful"] == {"helpful": 0, "unhelpful": 2, "unsure": 0}
    assert wrong["confusion"]["unhelpful"] == {
        "helpful": 2,
        "unhelpful": 0,
        "unsure": 0,
    }
    assert wrong["confusion"]["unsure"] == {"helpful": 1, "unhelpful": 0, "unsure": 0}
    assert wrong["kappa"] is not None
    assert wrong["kappa"] < 0
    assert report["common_rows"] == 5


def test_a_label_in_any_case_is_read(tmp_path: Path) -> None:
    rows = [_row("r1", " Unhelpful "), _row("r2", "UNSURE")]
    loaded = pj.load_sample(_write_jsonl(tmp_path / "s.jsonl", rows))
    assert [r.expected.value for r in loaded] == ["unhelpful", "unsure"]


_PRIVATE = "fence"


@pytest.mark.parametrize(
    ("fake", "kind", "error"),
    [
        ({"reply": lambda _p: "not helpful"}, "unparsed", None),
        ({"reply": lambda _p: ""}, "unparsed", None),
        (
            {"raise_exc": RuntimeError("upstream said fence sk-fake-sentinel")},
            "error",
            "RuntimeError",
        ),
    ],
    ids=["two-words", "empty-reply", "transport-error"],
)
def test_a_failed_call_is_counted_not_scored(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fake: dict[str, Any],
    kind: str,
    error: str | None,
) -> None:
    rows = [_row("r1", "helpful"), _row("r2", "unhelpful")]
    with capture_logs() as logs:
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([], **fake),
        )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"failed": 2}
    assert arm["failure_kinds"] == {kind: 2}
    assert arm["parse_failures"] == (2 if kind == "unparsed" else 0)
    assert arm["rows_scored"] == 0
    assert arm["agreement"]["mean"] is None
    # An unparsed reply counts as a miss as served; an error is not served.
    expected_served = (
        {"mean": 0.0, "ci95": [0.0, 0.0], "rows": 2}
        if kind == "unparsed"
        else {"mean": None, "ci95": None, "rows": 0}
    )
    assert arm["agreement_as_served"] == expected_served
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["failure_kind"] == kind
    assert row.get("error") == error
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, json.dumps(report), repr(logs)):
        assert _PRIVATE not in text
        assert "sk-fake-sentinel" not in text


def test_a_slow_call_fails_as_a_timeout(tmp_path: Path) -> None:
    class Slow(FakeLLM):
        async def generate(self, *, messages: list[Any], **kwargs: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return await super().generate(messages=messages, **kwargs)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", [_row("r1", "unsure")]),
            [_arm()],
            tmp_path / "out",
            timeout=0.05,
            build_client=lambda arm: Slow([]),
        )
    arm = report["arms"]["llm-a"]
    assert arm["failure_kinds"] == {"timeout": 1}
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["outcome"] == "failed"
    assert row["failure_kind"] == "timeout"
    assert row["latency_s"] < 5


def test_parse_failures_and_as_served_agreement_over_a_mixed_run(
    tmp_path: Path,
) -> None:
    rows = [
        _row("m1", "helpful"),
        _row("m2", "unhelpful"),
        _row("m3", "unhelpful"),
        _row("m4", "unsure"),
    ]
    answers = {
        "m1": "helpful",  # right
        "m2": "unhelpful",  # right
        "m3": "helpful",  # wrong
        "m4": "I am not sure",  # unparsed
    }
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([], reply=_by_plot(answers)),
        )
    arm = report["arms"]["llm-a"]
    assert arm["rows_scored"] == 3
    assert arm["agreement"]["mean"] == 0.6667
    assert arm["parse_failures"] == 1
    assert arm["agreement_as_served"]["mean"] == 0.5
    assert arm["agreement_as_served"]["rows"] == 4
    assert arm["per_label"]["unhelpful"]["recall"] == 0.5
    summary = json.loads((tmp_path / "out/summary-llm-a.json").read_text())
    assert summary["parse_failures"] == 1


# --- egress ------------------------------------------------------------------

_EGRESS_ROWS = [
    _row("e1", "helpful", sensitivity="public"),
    _row("e2", "helpful", sensitivity="internal"),
    _row("e3", "helpful", sensitivity="confidential"),
    _row("e4", "helpful", sensitivity=None),
]


def test_a_hosted_arm_never_sees_a_row_above_its_route(tmp_path: Path) -> None:
    hosted: list[dict[str, Any]] = []
    local: list[dict[str, Any]] = []

    def build(arm: LLMPackJudgeArm) -> FakeLLM:
        return FakeLLM(local if arm.local else hosted)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
            [_arm(), _arm(name="llm-local", local=True)],
            tmp_path / "out",
            build_client=build,
        )
    sent_hosted = " ".join(c["messages"][-1].content for c in hosted)
    assert "plot e1 " in sent_hosted
    assert "plot e2 " in sent_hosted
    assert "plot e3 " not in sent_hosted
    assert "plot e4 " not in sent_hosted  # unlabelled is restricted
    assert len(local) == 4
    assert report["arms"]["llm-a"]["outcomes"] == {"ok": 2, "withheld": 2}
    assert report["arms"]["llm-local"]["outcomes"] == {"ok": 4}
    assert report["common_rows"] == 2
    assert report["arms"]["llm-local"]["common"]["rows"] == 2
    assert report["sample"]["unlabelled"] == 1
    withheld = [
        row
        for row in read_jsonl(tmp_path / "out/calls.jsonl")
        if row["outcome"] == "withheld"
    ]
    assert {row["egress_reason"] for row in withheld} == {"label_above_route"}


def test_the_route_locality_is_read_for_the_pack_judge_consumer() -> None:
    with pytest.raises(EvalConfigError, match=r"arm .llm-a.*not usable"):
        pj.arm_route_is_local(_arm(base_url=None, local=True))
    assert pj.arm_route_is_local(_arm(local=True)) is True
    assert pj.arm_route_is_local(_arm()) is False


# --- resume ------------------------------------------------------------------


def test_a_resume_skips_done_rows_and_refuses_a_changed_arm_sample_or_prompt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:2])
    out = tmp_path / "out"
    calls: list[dict[str, Any]] = []
    with capture_logs():
        run_eval(sample, [_arm()], out, build_client=_builder(calls))
        assert len(calls) == 2
        run_eval(sample, [_arm()], out, build_client=_builder(calls))
        assert len(calls) == 2
        with pytest.raises(EvalConfigError, match="different config"):
            run_eval(
                sample, [_arm(model="other-model")], out, build_client=_builder(calls)
            )
        monkeypatch.setattr(pj, "prompt_fingerprint", lambda: "0" * 64)
        with pytest.raises(EvalConfigError, match="prompt_fingerprint"):
            run_eval(sample, [_arm()], out, build_client=_builder(calls))
        monkeypatch.undo()
        _write_jsonl(sample, _EGRESS_ROWS[:3])
        with pytest.raises(EvalConfigError, match="sample_sha256"):
            run_eval(sample, [_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2


# --- inputs ------------------------------------------------------------------

_SENTINEL = "sk-fake-sentinel-7f3a9c"


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        (
            {"id": "x", "intent": "i", "item_text": "t", "expected": _SENTINEL},
            "expected",
        ),
        (
            {"id": "x", "intent": "i", "item_text": "t", "expected": "unparsed"},
            "expected",
        ),
        (
            {"id": "x", "intent": "i", "item_text": "t", "expected": "unjudgeable"},
            "expected",
        ),
        (
            {"id": "x", "intent": "i", "item_text": "t", "expected": ["helpful"]},
            "expected",
        ),
        ({"id": "x", "intent": "i", "item_text": "t"}, "expected"),
        ({"id": "x", "intent": "", "item_text": "t", "expected": "helpful"}, "intent"),
        (
            {
                "id": "x",
                "intent": "i",
                "item_text": "t",
                "expected": "helpful",
                _SENTINEL: 1,
            },
            "<key>: Extra",
        ),
        (
            {
                "id": "x",
                "intent": "i",
                "item_text": "t",
                "expected": "helpful",
                "sensitivity": "secret",
            },
            "sensitivity",
        ),
    ],
    ids=[
        "unknown-label",
        "unparsed-label",
        "unjudgeable-label",
        "label-not-text",
        "no-label",
        "blank-intent",
        "unknown-field",
        "unknown-sensitivity",
    ],
)
def test_a_bad_sample_row_is_refused_by_line_without_its_text(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    good = {
        "id": "ok",
        "intent": "private words",
        "item_text": "t",
        "expected": "helpful",
    }
    sample = _write_jsonl(tmp_path / "s.jsonl", [good, row])
    with pytest.raises(EvalConfigError, match="line 2") as caught:
        pj.load_sample(sample)
    message = str(caught.value)
    assert problem in message
    assert _SENTINEL not in message
    assert "secret" not in message
    assert "private words" not in message


def test_a_duplicate_sample_id_is_refused(tmp_path: Path) -> None:
    row = _row("same", "helpful")
    with pytest.raises(EvalConfigError, match="line 2: duplicate id"):
        pj.load_sample(_write_jsonl(tmp_path / "s.jsonl", [row, row]))


def test_an_empty_sample_is_refused(tmp_path: Path) -> None:
    (tmp_path / "s.jsonl").write_text("\n")
    with pytest.raises(EvalConfigError, match="has no rows"):
        pj.load_sample(tmp_path / "s.jsonl")


# --- command line ------------------------------------------------------------


def _argv(tmp_path: Path, arms: Path, output_format: str) -> list[str]:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    return ["--sample", str(sample), "--arms", str(arms), "--format", output_format]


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
        ok = pj.eval_pack_judge_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["llm-a"]["rows_scored"] == 1
        assert payload["prompt_fingerprint"] == production.prompt_fingerprint()
    else:
        assert "llm-a (llm): ok=1 parse_failures=0" in out
        assert "common rows (scored by every arm): 1" in out
        assert "own (1): agreement=1.0" in out
        assert f"prompt: {production.PROMPT_VERSION}" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = pj.eval_pack_judge_main([*argv, "--output", str(tmp_path / "repo/o")])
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
        code = pj.eval_pack_judge_main([*argv, "--output", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'llm-a' set?" in captured.err
    for text in (captured.out, captured.err, repr(logs)):
        assert _NAME_SHAPED_KEY not in text


def test_an_arm_file_error_never_prints_a_sentinel(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(api_key=_SENTINEL)]}))
    with pytest.raises(EvalConfigError) as caught:
        pj.load_arms(arms)
    assert _SENTINEL not in str(caught.value)


def test_the_command_is_dispatched_from_the_capture_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis_workers.session_capture import __main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(
        entry, "eval_pack_judge_main", lambda argv: seen.append(argv) or 0
    )
    assert entry.main(["eval-pack-judge", "--sample", "x"]) == 0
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
