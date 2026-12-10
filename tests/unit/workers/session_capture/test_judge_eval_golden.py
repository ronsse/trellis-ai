"""Golden test: ``eval-judge`` output files and stdout, byte for byte.

The golden files under ``golden_eval_judge/`` were written by the harness as
it stood before it was re-expressed as a stage of
:mod:`trellis_workers.model_eval`; this test pins the stage to them. Only the
two nondeterministic inputs are fixed: ``uuid.uuid4`` (the ``attempt_id``)
and ``time.perf_counter`` (``latency_s``). The output directory's path, which
the report echoes, is replaced by a placeholder.

Regenerate deliberately with ``TRELLIS_REGEN_EVAL_GOLDEN=1`` and review the
diff: a changed golden is a changed output contract.

Every transcript, candidate and endpoint here is synthetic.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import time
import uuid
from pathlib import Path
from typing import Any

import pytest

from trellis.llm.types import LLMResponse, TokenUsage
from trellis_workers.session_capture import judge_eval
from trellis_workers.session_capture.__main__ import main as worker_main

from .conftest import (
    PACK_IDS,
    BrokenLLMClient,
    assistant_tools,
    assistant_turn,
    candidates_json,
    good_candidate,
    mcp_envelope,
    pack_markdown,
    pack_result_turn,
    user_turn,
    write_transcript,
)

GOLDEN_DIR = Path(__file__).parent / "golden_eval_judge"
_REGEN = os.environ.get("TRELLIS_REGEN_EVAL_GOLDEN") == "1"
_OUT_PLACEHOLDER = "<OUTPUT_DIR>"
_QUOTE = "the boot probe failed with a missing-table error"


class _ScriptedClient:
    """Replies with *content* and reports usage, reasoning tokens optional."""

    def __init__(self, content: str, *, reasoning: int | None = None) -> None:
        self._content = content
        self._reasoning = reasoning

    async def generate(self, *, messages: list[Any], **_kwargs: Any) -> LLMResponse:
        del messages
        return LLMResponse(
            content=self._content,
            model="fake-judge",
            usage=TokenUsage(
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                reasoning_tokens=self._reasoning,
            ),
        )


def _plain(session_id: str) -> list[dict[str, Any]]:
    return [
        user_turn("the deploy broke again", session_id),
        assistant_turn(f"I looked: {_QUOTE} on the web tier", session_id=session_id),
        user_turn("so run migrate first then", session_id),
        assistant_turn("yes, migrate before boot fixes it", session_id=session_id),
    ]


def _fixture(tmp_path: Path) -> tuple[Path, Path, Path]:
    transcripts = tmp_path / "transcripts"
    transcripts.mkdir()
    write_transcript(transcripts / "s1.jsonl", _plain("sess-1"))
    write_transcript(transcripts / "s2.jsonl", _plain("sess-2"))
    write_transcript(transcripts / "s3-empty.jsonl", [])
    write_transcript(
        transcripts / "p.jsonl",
        [
            *_plain("sess-pack"),
            assistant_tools(("mcp__trellis__get_context", "u-1")),
            pack_result_turn("u-1", mcp_envelope(pack_markdown(PACK_IDS[0]))),
        ],
    )
    write_transcript(transcripts / "-tmp-tmpa1b2c3" / "e.jsonl", _plain("sess-e"))
    arms = tmp_path / "arms.json"
    arms.write_text(
        json.dumps(
            {
                "arms": [
                    {
                        "name": "remote",
                        "model": "fake-remote",
                        "base_url": "http://127.0.0.1:9/v1",
                        "api_key_env": "FAKE_JUDGE_KEY",
                        "reasoning_effort": "high",
                        "max_tokens": 2048,
                        "context_tokens": 64000,
                        "input_usd_per_mtok": 1.5,
                        "output_usd_per_mtok": 6.0,
                    },
                    {
                        "name": "onhost",
                        "model": "fake-local",
                        "base_url": "http://127.0.0.1:9/v1",
                        "api_key_env": "FAKE_JUDGE_KEY",
                        "local": True,
                        "prompt_variant": "verbatim_evidence",
                    },
                    {
                        "name": "broken",
                        "model": "fake-broken",
                        "base_url": "http://127.0.0.1:9/v1",
                        "api_key_env": "FAKE_JUDGE_KEY",
                    },
                ]
            }
        )
    )
    gold = tmp_path / "gold.jsonl"
    gold.write_text(
        "".join(
            json.dumps(row) + "\n"
            for row in (
                {
                    "transcript_id": "s1.jsonl",
                    "text": "Run migrate before boot or the probe fails",
                    "evidence": _QUOTE,
                },
                {"transcript_id": "s2.jsonl", "text": "Something nobody proposed"},
                {"transcript_id": "p.jsonl", "text": "Run migrate before boot"},
            )
        )
    )
    return transcripts, arms, gold


def _clients() -> dict[str, Any]:
    secret = good_candidate(
        title="Old config held a key",
        memory="found key AKIA" + "IOSFODNN7EXAMPLE in the old config file",
    )
    invented = good_candidate(
        title="Cache must be warmed before traffic",
        memory=(
            "The cache layer must be warmed before traffic shifts or the "
            "first requests time out. Run the warm step in the playbook."
        ),
        evidence="a line nobody ever wrote",
    )
    remote = candidates_json(
        good_candidate(evidence=_QUOTE),
        good_candidate(evidence=_QUOTE),
        invented,
        secret,
    )
    return {
        "remote": _ScriptedClient(remote, reasoning=7),
        "onhost": _ScriptedClient("   "),
        "broken": BrokenLLMClient(),
    }


@pytest.fixture
def _deterministic(monkeypatch: pytest.MonkeyPatch) -> None:
    counter = itertools.count(1)
    ticks = itertools.count()
    monkeypatch.setattr(uuid, "uuid4", lambda: uuid.UUID(int=next(counter)))
    monkeypatch.setattr(time, "perf_counter", lambda: next(ticks) * 0.25)
    monkeypatch.delenv("TRELLIS_CAPTURE_MAX_SALIENT_CHARS", raising=False)
    monkeypatch.delenv("TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS", raising=False)
    clients = _clients()
    monkeypatch.setattr(judge_eval, "build_arm_client", lambda arm: clients[arm.name])
    monkeypatch.setattr(judge_eval, "arm_route_is_local", lambda arm: arm.local)


def _run(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    out: Path,
    *extra: str,
) -> dict[str, str]:
    transcripts, arms, gold = (
        _fixture(tmp_path) if not out.exists() else _paths(tmp_path)
    )
    code = worker_main(
        [
            "eval-judge",
            "--transcripts",
            str(transcripts),
            "--arms",
            str(arms),
            "--output",
            str(out),
            "--gold",
            str(gold),
            *extra,
        ]
    )
    assert code == 0
    produced = {
        path.name: path.read_text(encoding="utf-8") for path in sorted(out.iterdir())
    }
    produced["stdout.json"] = capsys.readouterr().out.replace(
        str(out), _OUT_PLACEHOLDER
    )
    return produced


def _paths(tmp_path: Path) -> tuple[Path, Path, Path]:
    return tmp_path / "transcripts", tmp_path / "arms.json", tmp_path / "gold.jsonl"


def _assert_golden(name: str, produced: dict[str, str]) -> None:
    target = GOLDEN_DIR / name
    if _REGEN:
        target.mkdir(parents=True, exist_ok=True)
        for file_name, text in produced.items():
            (target / file_name).write_text(text, encoding="utf-8")
        pytest.skip(f"regenerated {target}")
    expected = {
        path.name: path.read_text(encoding="utf-8") for path in sorted(target.iterdir())
    }
    assert sorted(produced) == sorted(expected)
    for file_name, text in expected.items():
        assert produced[file_name] == text, file_name


@pytest.mark.usefixtures("_deterministic")
def test_eval_judge_outputs_match_the_golden_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out = tmp_path / "out"
    _assert_golden("first_run", _run(tmp_path, capsys, out))
    # A re-run resumes: no pair is judged again and every file is unchanged
    # except the summaries' rewrite, which is identical.
    _assert_golden("first_run", _run(tmp_path, capsys, out))


@pytest.mark.usefixtures("_deterministic")
def test_eval_judge_include_ephemeral_matches_the_golden_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    produced = _run(tmp_path, capsys, tmp_path / "out", "--include-ephemeral")
    _assert_golden("include_ephemeral", produced)


def _without_latency(text: str) -> list[dict[str, Any]]:
    rows = [json.loads(line) for line in text.splitlines() if line]
    for row in rows:
        row.pop("latency_s", None)
    return sorted(rows, key=lambda r: json.dumps(r, sort_keys=True))


@pytest.mark.usefixtures("_deterministic")
def test_concurrent_arms_write_the_same_rows_in_completion_order(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _transcripts, arms_file, _gold = _fixture(tmp_path)
    spec = json.loads(arms_file.read_text())
    for arm in spec["arms"]:
        arm["concurrency"] = 3
    arms_file.write_text(json.dumps(spec))
    out = tmp_path / "out"
    out.mkdir(mode=0o700)  # so _run reuses the fixture written above
    produced = _run(tmp_path, capsys, out)
    expected = GOLDEN_DIR / "first_run"
    # The concurrency limit is not fingerprinted, and the attempt ids are
    # drawn on the calling thread in case order, so only row order and the
    # latencies (wall time on worker threads) may differ.
    for name in ("calls.jsonl", "candidates.jsonl"):
        assert _without_latency(produced[name]) == _without_latency(
            (expected / name).read_text(encoding="utf-8")
        )
    report = json.loads(produced["stdout.json"])
    golden = json.loads((expected / "stdout.json").read_text(encoding="utf-8"))
    for summary in (*report["arms"].values(), *golden["arms"].values()):
        summary.pop("mean_latency_s")
        summary.pop("failed_calls_mean_latency_s")
    assert report == golden


def _summarised(
    tmp_path: Path,
    name: str,
    calls: list[str],
    candidates: list[str],
) -> dict[str, str]:
    """``write_summaries`` over the given rows; every file it wrote, and its report."""
    transcripts, arms_file, gold_file = _paths(tmp_path)
    out = tmp_path / name
    out.mkdir(mode=0o700)
    (out / judge_eval.CALLS_FILE).write_text("".join(calls), encoding="utf-8")
    (out / judge_eval.CANDIDATES_FILE).write_text("".join(candidates), encoding="utf-8")
    report = judge_eval.write_summaries(
        out,
        judge_eval.load_arms(arms_file),
        gold=judge_eval.load_gold(gold_file),
        transcripts_dir=transcripts,
    )
    produced = {
        path.name: path.read_text(encoding="utf-8")
        for path in sorted(out.iterdir())
        if path.name not in {judge_eval.CALLS_FILE, judge_eval.CANDIDATES_FILE}
    }
    produced["report"] = json.dumps(report, sort_keys=True).replace(
        str(out), _OUT_PLACEHOLDER
    )
    return produced


def test_summaries_do_not_depend_on_the_order_rows_arrived_in(
    tmp_path: Path,
) -> None:
    # Concurrent arms write rows in completion order, so the same rows can
    # reach disk in any order; every file the scorer writes must not care.
    _fixture(tmp_path)
    golden = GOLDEN_DIR / "first_run"
    calls = (golden / "calls.jsonl").read_text(encoding="utf-8").splitlines(True)
    candidates = (
        (golden / "candidates.jsonl").read_text(encoding="utf-8").splitlines(True)
    )
    assert len(calls) > 3
    assert len(candidates) > 3
    baseline = _summarised(tmp_path, "as-recorded", calls, candidates)
    assert any(name.startswith("unmatched-") for name in baseline)
    orders = [(calls[::-1], candidates[::-1])]
    shuffle = random.Random(1325)  # noqa: S311 - a fixed order, not a secret
    orders.extend(
        (
            shuffle.sample(calls, len(calls)),
            shuffle.sample(candidates, len(candidates)),
        )
        for _ in range(3)
    )
    for index, (each_calls, each_candidates) in enumerate(orders):
        assert each_calls != calls
        produced = _summarised(tmp_path, f"order-{index}", each_calls, each_candidates)
        assert produced == baseline
