"""The reconcile stage, with fake LLM clients only: no network, no key.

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

from trellis.core.write_config import DEFAULT_RECONCILE_COMPLETION_TOKENS
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.mcp.reconcile import ReconcileCandidate, build_reconcile_messages
from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import reconcile as rv
from trellis_workers.model_eval.files import read_jsonl
from trellis_workers.model_eval.reconcile import (
    LLMReconcileArm,
    reconcile_metrics,
    run_eval,
)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _arm(**fields: Any) -> LLMReconcileArm:
    return LLMReconcileArm(
        **{
            "name": "llm-a",
            "kind": "llm",
            "model": "fake-model",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key_env": "FAKE_RECONCILE_EVAL_KEY",
        }
        | fields
    )


def _arm_dict(**fields: Any) -> dict[str, Any]:
    return {**_arm().model_dump(mode="json"), **fields}


def _verdict(decision: str, confidence: float = 0.8) -> str:
    return json.dumps({"decision": decision, "confidence": confidence})


def _row(
    row_id: str, expected: str, *, sensitivity: str | None = "public", **extra: Any
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "id": row_id,
        "new": f"the kettle in room {row_id} now boils in four minutes",
        "candidate": f"the kettle in room {row_id} boils in five minutes",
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
        calls: list[list[Any]],
        reply: Callable[[str], str] | None = None,
        *,
        raise_exc: Exception | None = None,
    ) -> None:
        self.calls = calls
        self._reply = reply or (lambda _prompt: _verdict("add"))
        self._raise = raise_exc

    async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
        self.calls.append(messages)
        if self._raise is not None:
            raise self._raise
        return LLMResponse(
            content=self._reply(messages[-1].content),
            model="fake-model",
            usage=TokenUsage(prompt_tokens=80, completion_tokens=10, total_tokens=90),
        )


def _builder(
    calls: list[list[Any]], **fake: Any
) -> Callable[[LLMReconcileArm], FakeLLM]:
    def build(arm: LLMReconcileArm) -> FakeLLM:
        del arm
        return FakeLLM(calls, **fake)

    return build


def _by_room(answers: dict[str, str]) -> Callable[[str], str]:
    """Reply with the verdict mapped to the room id the prompt names."""

    def reply(prompt: str) -> str:
        for room, answer in answers.items():
            if f"room {room} " in prompt:
                return answer
        return _verdict("add")

    return reply


# --- scoring -----------------------------------------------------------------

#: (expected, predicted, confidence), hand-scored in the test below.
_HAND_ROWS: list[tuple[str, str, float | None]] = [
    ("add", "add", 0.9),
    ("add", "supersede", 0.6),
    ("update", "update", 0.8),
    ("supersede", "supersede", 0.7),
    ("noop", "noop", 0.95),
    ("update", "noop", 0.4),
    ("supersede", "add", 0.5),
    ("noop", "noop", 0.9),
]


def test_reconcile_metrics_on_a_hand_computed_case() -> None:
    m = reconcile_metrics(_HAND_ROWS)
    assert m["rows"] == 8
    assert m["correct"] == 5
    assert m["accuracy"]["mean"] == 0.625
    low, high = m["accuracy"]["ci95"]
    assert low <= 0.625 <= high
    assert m["confusion"] == {
        "add": {"add": 1, "update": 0, "supersede": 1, "noop": 0},
        "update": {"add": 0, "update": 1, "supersede": 0, "noop": 1},
        "supersede": {"add": 1, "update": 0, "supersede": 1, "noop": 0},
        "noop": {"add": 0, "update": 0, "supersede": 0, "noop": 2},
    }
    per = m["per_verdict"]
    assert (per["add"]["precision"], per["add"]["recall"]) == (0.5, 0.5)
    assert (per["update"]["precision"], per["update"]["recall"]) == (1.0, 0.5)
    assert (per["supersede"]["precision"], per["supersede"]["recall"]) == (0.5, 0.5)
    assert (per["noop"]["precision"], per["noop"]["recall"]) == (0.6667, 1.0)
    assert per["noop"]["predicted"] == 3
    assert per["noop"]["expected"] == 2
    # Row 2 predicted SUPERSEDE over an ADD; six rows did not expect SUPERSEDE.
    assert m["wrong_supersede"] == {
        "count": 1,
        "rate": 0.125,
        "false_positive_rate": 0.1667,
    }
    # Row 6 predicted NOOP over an UPDATE; six rows did not expect NOOP.
    assert m["wrong_noop"] == {"count": 1, "rate": 0.125, "false_positive_rate": 0.1667}
    # Correct: 0.9, 0.8, 0.7, 0.95, 0.9; incorrect: 0.6, 0.4, 0.5.
    assert m["confidence"] == {"correct": 0.85, "incorrect": 0.5}


def test_an_empty_denominator_is_none_never_zero() -> None:
    m = reconcile_metrics([])
    assert m["accuracy"] == {"mean": None, "ci95": None}
    assert m["per_verdict"]["add"]["precision"] is None
    assert m["per_verdict"]["add"]["recall"] is None
    assert m["wrong_supersede"] == {
        "count": 0,
        "rate": None,
        "false_positive_rate": None,
    }
    assert m["confidence"] == {"correct": None, "incorrect": None}
    # Expected only ADD, never predicted UPDATE: UPDATE has neither denominator.
    one = reconcile_metrics([("add", "add", 1.0)])
    assert one["per_verdict"]["update"] == {
        "expected": 0,
        "predicted": 0,
        "precision": None,
        "recall": None,
    }
    assert one["wrong_noop"]["false_positive_rate"] == 0.0


# --- running the judge -------------------------------------------------------


@pytest.mark.parametrize("verdict", ["add", "update", "supersede", "noop"])
def test_each_verdict_is_scored_through_the_production_prompt(
    tmp_path: Path, verdict: str
) -> None:
    rows = [_row("r1", verdict.upper(), similarity=0.91)]
    calls: list[list[Any]] = []
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder(
                calls, reply=lambda _p: _verdict(verdict.upper(), 0.7)
            ),
        )
    expected_messages = build_reconcile_messages(
        rows[0]["new"],
        ReconcileCandidate(doc_id="r1", content=rows[0]["candidate"], similarity=0.91),
    )
    assert [m.content for m in calls[0]] == [m.content for m in expected_messages]
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"ok": 1}
    assert arm["accuracy"]["mean"] == 1.0
    assert arm["confusion"][verdict][verdict] == 1
    assert arm["confidence"] == {"correct": 0.7, "incorrect": None}
    assert arm["accuracy_as_served"]["mean"] == 1.0
    assert arm["prompt_tokens"] == 80
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["predicted"] == verdict
    assert row["model_id"] == "fake-model"


def test_a_label_in_any_case_is_read_and_similarity_defaults(tmp_path: Path) -> None:
    rows = [_row("r1", " Supersede "), _row("r2", "noop")]
    loaded = rv.load_sample(_write_jsonl(tmp_path / "s.jsonl", rows))
    assert [r.expected.value for r in loaded] == ["supersede", "noop"]
    assert loaded[0].similarity == rv.DEFAULT_SIMILARITY


_PRIVATE = "kettle"


@pytest.mark.parametrize(
    ("fake", "reason", "error"),
    [
        ({"reply": lambda _p: "keep both, I think"}, "malformed_response", None),
        ({"reply": lambda _p: _verdict("merge")}, "malformed_response", None),
        (
            {"raise_exc": RuntimeError("upstream said kettle sk-fake-sentinel")},
            "model_error",
            "RuntimeError",
        ),
    ],
    ids=["prose-reply", "unknown-verdict", "transport-error"],
)
def test_a_fallback_is_counted_not_scored_and_served_as_add(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fake: dict[str, Any],
    reason: str,
    error: str | None,
) -> None:
    rows = [_row("r1", "add"), _row("r2", "update")]
    with capture_logs() as logs:
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([], **fake),
        )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"failed": 2}
    assert arm["fallbacks"] == {reason: 2}
    assert arm["rows_scored"] == 0
    assert arm["accuracy"]["mean"] is None
    # Served as production serves a fallback: a plain ADD, right for r1 only.
    assert arm["accuracy_as_served"] == {"mean": 0.5, "ci95": [0.0, 1.0], "rows": 2}
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["fallback_reason"] == reason
    assert row["error"] == error
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, json.dumps(report), repr(logs)):
        assert _PRIVATE not in text
        assert "sk-fake-sentinel" not in text


def test_a_slow_call_falls_back_as_a_timeout(tmp_path: Path) -> None:
    class Slow(FakeLLM):
        async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return await super().generate(messages=messages)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", [_row("r1", "noop")]),
            [_arm()],
            tmp_path / "out",
            timeout=0.05,
            build_client=lambda arm: Slow([]),
        )
    arm = report["arms"]["llm-a"]
    assert arm["fallbacks"] == {"timeout": 1}
    assert arm["accuracy_as_served"]["mean"] == 0.0
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["outcome"] == "failed"
    assert row["failure_kind"] == "timeout"
    assert row["latency_s"] < 5


def test_the_costly_errors_and_as_served_accuracy_over_a_mixed_run(
    tmp_path: Path,
) -> None:
    rows = [
        _row("a1", "add"),
        _row("a2", "update"),
        _row("a3", "noop"),
        _row("a4", "add"),
    ]
    answers = {
        "a1": _verdict("supersede", 0.9),  # wrong SUPERSEDE
        "a2": _verdict("noop", 0.3),  # wrong NOOP
        "a3": _verdict("noop", 0.7),  # right
        "a4": "not json",  # fallback, served as ADD: right
    }
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([], reply=_by_room(answers)),
        )
    arm = report["arms"]["llm-a"]
    assert arm["rows_scored"] == 3
    assert arm["accuracy"]["mean"] == 0.3333
    assert arm["wrong_supersede"]["count"] == 1
    assert arm["wrong_noop"] == {"count": 1, "rate": 0.3333, "false_positive_rate": 0.5}
    assert arm["confidence"] == {"correct": 0.7, "incorrect": 0.6}
    assert arm["fallbacks"] == {"malformed_response": 1}
    assert arm["accuracy_as_served"]["mean"] == 0.5
    assert arm["accuracy_as_served"]["rows"] == 4
    summary = json.loads((tmp_path / "out/summary-llm-a.json").read_text())
    assert summary["wrong_noop"]["count"] == 1


# --- egress ------------------------------------------------------------------

_EGRESS_ROWS = [
    _row("e1", "add", sensitivity="public"),
    _row("e2", "add", sensitivity="internal"),
    _row("e3", "add", sensitivity="confidential"),
    _row("e4", "add", sensitivity=None),
]


def test_a_hosted_arm_never_sees_a_row_above_its_route(tmp_path: Path) -> None:
    hosted: list[list[Any]] = []
    local: list[list[Any]] = []

    def build(arm: LLMReconcileArm) -> FakeLLM:
        return FakeLLM(local if arm.local else hosted)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
            [_arm(), _arm(name="llm-local", local=True)],
            tmp_path / "out",
            build_client=build,
        )
    sent_hosted = " ".join(m[-1].content for m in hosted)
    assert "room e1 " in sent_hosted
    assert "room e2 " in sent_hosted
    assert "room e3 " not in sent_hosted
    assert "room e4 " not in sent_hosted  # unlabelled is restricted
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


def test_the_route_locality_is_read_for_the_reconcile_consumer() -> None:
    with pytest.raises(EvalConfigError, match=r"arm .llm-a.*not usable"):
        rv.arm_route_is_local(_arm(base_url=None, local=True))
    assert rv.arm_route_is_local(_arm(local=True)) is True
    assert rv.arm_route_is_local(_arm()) is False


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


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ({"id": "x", "new": "n", "candidate": "c", "expected": _SENTINEL}, "expected"),
        ({"id": "x", "new": "n", "candidate": "c", "expected": "merge"}, "expected"),
        ({"id": "x", "new": "n", "candidate": "c", "expected": ["add"]}, "expected"),
        ({"id": "x", "new": "n", "candidate": "c"}, "expected"),
        ({"id": "x", "new": "", "candidate": "c", "expected": "add"}, "new"),
        (
            {"id": "x", "new": "n", "candidate": "c", "expected": "add", _SENTINEL: 1},
            "<key>: Extra",
        ),
        (
            {
                "id": "x",
                "new": "n",
                "candidate": "c",
                "expected": "add",
                "similarity": 1.5,
            },
            "similarity",
        ),
    ],
    ids=[
        "unknown-label",
        "near-label",
        "label-not-text",
        "no-label",
        "blank-new",
        "unknown-field",
        "similarity-out-of-range",
    ],
)
def test_a_bad_sample_row_is_refused_by_line_without_its_text(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    good = {"id": "ok", "new": "private words", "candidate": "c", "expected": "add"}
    sample = _write_jsonl(tmp_path / "s.jsonl", [good, row])
    with pytest.raises(EvalConfigError, match="line 2") as caught:
        rv.load_sample(sample)
    message = str(caught.value)
    assert problem in message
    assert _SENTINEL not in message
    assert "merge" not in message
    assert "private words" not in message


def test_a_duplicate_sample_id_is_refused(tmp_path: Path) -> None:
    row = _row("same", "add")
    with pytest.raises(EvalConfigError, match="line 2: duplicate id"):
        rv.load_sample(_write_jsonl(tmp_path / "s.jsonl", [row, row]))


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
        run_eval(
            Path(argv[1]),
            [_arm()],
            tmp_path / "out",
            build_client=_builder([]),
        )
        ok = rv.eval_reconcile_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["llm-a"]["rows_scored"] == 1
    else:
        assert "llm-a (llm): ok=1 fallbacks: none" in out
        assert "common rows (scored by every arm): 1" in out
        assert "own (1): accuracy=1.0" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = rv.eval_reconcile_main([*argv, "--output", str(tmp_path / "repo/o")])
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
        code = rv.eval_reconcile_main([*argv, "--output", str(tmp_path / "out")])
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'llm-a' set?" in captured.err
    for text in (captured.out, captured.err, repr(logs)):
        assert _NAME_SHAPED_KEY not in text


def test_an_arm_file_error_never_prints_a_sentinel(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(api_key=_SENTINEL)]}))
    with pytest.raises(EvalConfigError) as caught:
        rv.load_arms(arms)
    assert _SENTINEL not in str(caught.value)


def test_the_command_is_dispatched_from_the_capture_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis_workers.session_capture import __main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(
        entry, "eval_reconcile_main", lambda argv: seen.append(argv) or 0
    )
    assert entry.main(["eval-reconcile", "--sample", "x"]) == 0
    assert seen == [["--sample", "x"]]


# --- the arm's completion budget (#1419) --------------------------------------


def _sent_max_tokens(tmp_path: Path, arm: LLMReconcileArm) -> list[int]:
    seen: list[int] = []

    class Recording(FakeLLM):
        async def generate(self, *, messages: list[Any], **kw: Any) -> LLMResponse:
            seen.append(kw["max_tokens"])
            return await super().generate(messages=messages)

    with capture_logs():
        run_eval(
            _write_jsonl(tmp_path / "s.jsonl", [_row("r1", "ADD", similarity=0.9)]),
            [arm],
            tmp_path / "out",
            build_client=lambda _arm: Recording([]),
        )
    return seen


def test_an_arm_s_max_tokens_is_the_budget_sent(tmp_path: Path) -> None:
    assert _sent_max_tokens(tmp_path, _arm(max_tokens=800)) == [800]


def test_an_arm_without_max_tokens_sends_production_s(tmp_path: Path) -> None:
    assert _sent_max_tokens(tmp_path, _arm()) == [DEFAULT_RECONCILE_COMPLETION_TOKENS]
    assert DEFAULT_RECONCILE_COMPLETION_TOKENS == 200
