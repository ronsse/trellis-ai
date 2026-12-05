"""The embeddings recall stage, with fake embedders only: no network, no key."""

from __future__ import annotations

import json
import math
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from structlog.testing import capture_logs

from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import embeddings as ev
from trellis_workers.model_eval.embeddings import (
    EmbedArm,
    EmbedReply,
    bootstrap_ci,
    query_metrics,
    run_eval,
)
from trellis_workers.model_eval.files import read_jsonl

# Synthetic two-dimensional "embeddings": each text maps to a fixed vector.
_VECTORS: dict[str, list[float]] = {
    "alpha note": [1.0, 0.0],
    "beta note": [0.0, 1.0],
    "gamma note": [1.0, 1.0],
    "delta note": [-1.0, 0.0],
    "epsilon note": [0.0, -1.0],
    "first question": [1.0, 0.9],
    "second question": [0.0, 1.0],
    "third question": [1.0, 0.0],
}

_CORPUS = [
    {"id": "d1", "text": "alpha note"},
    {"id": "d2", "text": "beta note"},
    {"id": "d3", "text": "gamma note"},
    {"id": "d4", "text": "delta note"},
    {"id": "d5", "text": "epsilon note"},
]

_QUERIES = [
    {"query_id": "q1", "text": "first question", "relevant_ids": ["d3"]},
    {
        "query_id": "q2",
        "text": "second question",
        "relevant_ids": ["d1", "d-absent"],
    },
    {"query_id": "q3", "text": "third question", "relevant_ids": ["d-ghost"]},
]


class FakeEmbedder:
    """Records every batch it is sent; fails or stops on a chosen call."""

    def __init__(
        self,
        calls: list[list[str]],
        *,
        fail_on: int | None = None,
        interrupt_on: int | None = None,
        vectors: dict[str, list[float]] | None = None,
    ) -> None:
        self.calls = calls
        self._vectors = _VECTORS if vectors is None else vectors
        self._fail_on = fail_on
        self._interrupt_on = interrupt_on

    def embed_batch(self, texts: list[str]) -> EmbedReply:
        self.calls.append(list(texts))
        number = len(self.calls)
        if number == self._interrupt_on:
            raise KeyboardInterrupt
        if number == self._fail_on:
            msg = "synthetic transport failure"
            raise RuntimeError(msg)
        return EmbedReply(
            vectors=[self._vectors[text] for text in texts],
            prompt_tokens=sum(len(text.split()) for text in texts),
        )


def _builder(log: dict[str, list[list[str]]], **per_arm: dict[str, int]) -> Any:
    def build(arm: EmbedArm) -> FakeEmbedder:
        calls = log.setdefault(arm.name, [])
        return FakeEmbedder(calls, **per_arm.get(arm.name, {}))

    return build


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _arm(name: str = "arm-a", **fields: Any) -> EmbedArm:
    base: dict[str, Any] = {
        "name": name,
        "model": "example-embed-small",
        "base_url": "http://127.0.0.1:9/v1",
        "api_key_env": "EXAMPLE_EMBED_KEY",
        "local": True,
        "batch_size": 2,
    }
    base.update(fields)
    return EmbedArm.model_validate(base)


@pytest.fixture
def inputs(tmp_path: Path) -> tuple[Path, Path]:
    return (
        _write_jsonl(tmp_path / "corpus.jsonl", _CORPUS),
        _write_jsonl(tmp_path / "queries.jsonl", _QUERIES),
    )


# --- metric arithmetic --------------------------------------------------------


def test_query_metrics_on_a_hand_computed_case() -> None:
    # Three relevant ids: grade 1 at rank 1, grade 2 at rank 3, grade 1 unranked.
    metrics = query_metrics([(1, 1), (2, 3), (1, None)], [1, 3])
    assert metrics["recall@1"] == pytest.approx(1 / 3)
    assert metrics["recall@3"] == pytest.approx(2 / 3)
    assert metrics["rr"] == pytest.approx(1.0)
    dcg = 1 / math.log2(2) + 2 / math.log2(4)  # = 2.0
    idcg = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
    assert metrics["ndcg@10"] == pytest.approx(dcg / idcg)
    assert metrics["ndcg@10"] == pytest.approx(0.638788, abs=1e-6)


def test_query_metrics_beyond_the_cutoffs_and_unranked() -> None:
    metrics = query_metrics([(1, 12)], [5, 10, 20])
    assert metrics["recall@5"] == 0.0
    assert metrics["recall@10"] == 0.0
    assert metrics["recall@20"] == 1.0
    assert metrics["rr"] == pytest.approx(1 / 12)
    assert metrics["ndcg@10"] == 0.0
    nothing = query_metrics([(1, None)], [5])
    assert nothing == {"recall@5": 0.0, "rr": 0.0, "ndcg@10": 0.0}


def test_bootstrap_interval_is_seeded_and_needs_two_values() -> None:
    assert bootstrap_ci([1.0]) is None
    values = [0.0, 1.0, 1.0, 0.0, 1.0]
    first = bootstrap_ci(values)
    assert first == bootstrap_ci(values)
    assert first is not None
    assert 0.0 <= first[0] <= 0.6 <= first[1] <= 1.0


# --- end to end ---------------------------------------------------------------


def test_ranks_metrics_and_missing_relevant_ids(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    log: dict[str, list[list[str]]] = {}
    report = run_eval(
        *inputs,
        [_arm(input_usd_per_mtok=1.0, output_usd_per_mtok=0.0)],
        tmp_path / "out",
        ks=[1, 3],
        build_client=_builder(log),
    )
    calls = {row["query_id"]: row for row in read_jsonl(tmp_path / "out/calls.jsonl")}
    assert calls["q1"]["outcome"] == "ok"
    assert calls["q1"]["relevant"] == [{"id": "d3", "grade": 1, "rank": 1}]
    # q2: d2 (cos 1), d3 (0.707), then d1 and d4 tie at 0 and keep corpus order.
    assert calls["q2"]["relevant"] == [{"id": "d1", "grade": 1, "rank": 3}]
    assert calls["q2"]["relevant_missing"] == 1
    assert calls["q2"]["relevant_total"] == 2
    # q3 names only an id the corpus lacks: counted and skipped, never sent.
    assert calls["q3"]["outcome"] == "skipped"
    assert calls["q3"]["skip_reason"] == "no_relevant_in_corpus"
    assert ["third question"] not in log["arm-a"]

    assert report["queries"] == {
        "total": 3,
        "with_missing_relevant": 2,
        "missing_relevant_ids": 2,
        "no_relevant_in_corpus": 1,
    }
    arm = report["arms"]["arm-a"]
    assert arm["queries_scored"] == 2
    assert arm["metrics"]["recall@1"] == 0.5
    assert arm["metrics"]["recall@3"] == 1.0
    assert arm["metrics"]["mrr"] == pytest.approx((1 + 1 / 3) / 2, abs=1e-4)
    assert arm["corpus"]["complete"] is True
    assert arm["corpus"]["rows_embedded"] == 5
    # Two words per text: ten corpus tokens, four query tokens.
    assert arm["prompt_tokens"] == 14
    assert arm["estimated_cost_usd"] == pytest.approx(14 / 1_000_000)
    summary = json.loads((tmp_path / "out/summary-arm-a.json").read_text())
    assert summary["metrics"] == arm["metrics"]


def test_corpus_batches_cut_at_the_arm_batch_size(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    log: dict[str, list[list[str]]] = {}
    out = tmp_path / "out"
    run_eval(
        *inputs,
        [_arm("two", batch_size=2), _arm("five", batch_size=5)],
        out,
        build_client=_builder(log),
    )
    corpus_sizes = [len(call) for call in log["two"][:3]]
    assert corpus_sizes == [2, 2, 1]
    assert [len(call) for call in log["five"][:1]] == [5]
    rows = read_jsonl(out / "corpus_calls.jsonl")
    two = [row["batch_id"] for row in rows if row["arm"] == "two"]
    assert two == ["batch-000000", "batch-000001", "batch-000002"]
    with np.load(out / "vectors/two/batch-000002.npz", allow_pickle=False) as data:
        assert list(data["ids"]) == ["d5"]
        assert data["vectors"].dtype == np.float32
    # Every row of the corpus is embedded exactly once per arm.
    assert sorted(t for call in log["two"][:3] for t in call) == sorted(
        row["text"] for row in _CORPUS
    )
    for path in (out / "vectors", out / "vectors/two"):
        assert stat.S_IMODE(path.stat().st_mode) == 0o700
    npz = out / "vectors/two/batch-000000.npz"
    assert stat.S_IMODE(npz.stat().st_mode) == 0o600


def test_an_interrupted_corpus_embed_resumes_without_re_embedding(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    out = tmp_path / "out"
    first: dict[str, list[list[str]]] = {}
    with pytest.raises(KeyboardInterrupt):
        run_eval(
            *inputs,
            [_arm()],
            out,
            build_client=_builder(first, **{"arm-a": {"interrupt_on": 2}}),
        )
    assert [row["batch_id"] for row in read_jsonl(out / "corpus_calls.jsonl")] == [
        "batch-000000"
    ]
    second: dict[str, list[list[str]]] = {}
    report = run_eval(*inputs, [_arm()], out, build_client=_builder(second))
    corpus_calls = second["arm-a"][:2]
    assert corpus_calls == [["gamma note", "delta note"], ["epsilon note"]]
    assert ["alpha note", "beta note"] not in second["arm-a"]
    assert report["arms"]["arm-a"]["queries_scored"] == 2

    clean: dict[str, list[list[str]]] = {}
    fresh = run_eval(
        *inputs, [_arm()], tmp_path / "fresh", build_client=_builder(clean)
    )
    assert fresh["arms"]["arm-a"]["metrics"] == report["arms"]["arm-a"]["metrics"]


def test_a_changed_arm_or_input_is_refused_on_resume(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    corpus, queries = inputs
    out = tmp_path / "out"
    run_eval(corpus, queries, [_arm()], out, build_client=_builder({}))

    with pytest.raises(EvalConfigError, match="different config"):
        run_eval(
            corpus,
            queries,
            [_arm(model="example-embed-large")],
            out,
            build_client=_builder({}),
        )
    with pytest.raises(EvalConfigError, match="different config"):
        run_eval(corpus, queries, [_arm(batch_size=3)], out, build_client=_builder({}))

    changed_corpus = _write_jsonl(
        tmp_path / "corpus2.jsonl", [*_CORPUS[:4], {"id": "d5", "text": "beta note"}]
    )
    with pytest.raises(EvalConfigError, match="corpus_sha256"):
        run_eval(changed_corpus, queries, [_arm()], out, build_client=_builder({}))

    changed_queries = _write_jsonl(tmp_path / "queries2.jsonl", _QUERIES[:2])
    with pytest.raises(EvalConfigError, match="queries_sha256"):
        run_eval(corpus, changed_queries, [_arm()], out, build_client=_builder({}))

    # The key's variable name and the prices change no call: a resume is fine.
    log: dict[str, list[list[str]]] = {}
    run_eval(
        corpus,
        queries,
        [_arm(api_key_env="OTHER_KEY", input_usd_per_mtok=2.0)],
        out,
        build_client=_builder(log),
    )
    assert log == {}


# --- egress -------------------------------------------------------------------

_LABELLED_CORPUS = [
    {"id": "d1", "text": "alpha note", "sensitivity": "public"},
    {"id": "d2", "text": "beta note", "sensitivity": "internal"},
    {"id": "d3", "text": "gamma note", "sensitivity": "confidential"},
    {"id": "d4", "text": "delta note"},
    {"id": "d5", "text": "epsilon note", "sensitivity": "restricted"},
]

_LABELLED_QUERIES = [
    {
        "query_id": "q1",
        "text": "first question",
        "relevant_ids": ["d3", "d1"],
        "sensitivity": "internal",
    },
    {
        "query_id": "q2",
        "text": "second question",
        "relevant_ids": ["d2"],
        "sensitivity": "confidential",
    },
    {"query_id": "q3", "text": "third question", "relevant_ids": ["d1"]},
]


def test_a_non_local_arm_is_sent_nothing_the_judge_would_withhold(
    tmp_path: Path,
) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", _LABELLED_CORPUS)
    queries = _write_jsonl(tmp_path / "q.jsonl", _LABELLED_QUERIES)
    out = tmp_path / "out"
    log: dict[str, list[list[str]]] = {}
    report = run_eval(
        corpus,
        queries,
        [_arm("cloud", local=False), _arm("onhost", local=True)],
        out,
        build_client=_builder(log),
    )
    sent_off_host = {text for call in log["cloud"] for text in call}
    # Only public and internal rows and queries; unlabelled reads as restricted.
    assert sent_off_host == {"alpha note", "beta note", "first question"}
    assert {t for call in log["onhost"] for t in call} >= {
        "gamma note",
        "delta note",
        "epsilon note",
        "second question",
        "third question",
    }

    batches = [r for r in read_jsonl(out / "corpus_calls.jsonl") if r["arm"] == "cloud"]
    assert [(b["outcome"], b["rows_withheld"]) for b in batches] == [
        ("ok", 0),
        ("withheld", 2),
        ("withheld", 1),
    ]
    calls = {
        r["query_id"]: r for r in read_jsonl(out / "calls.jsonl") if r["arm"] == "cloud"
    }
    assert calls["q2"]["outcome"] == "withheld"
    assert calls["q2"]["egress_reason"] == "label_above_route"
    assert calls["q3"]["outcome"] == "withheld"
    # q1's relevant d3 was withheld from this arm's index: a counted miss.
    assert calls["q1"]["relevant_withheld"] == 1
    assert {"id": "d3", "grade": 1, "rank": None} in calls["q1"]["relevant"]
    cloud = report["arms"]["cloud"]
    assert cloud["corpus"]["rows_withheld"] == 3
    assert cloud["corpus"]["rows_embedded"] == 2
    assert cloud["queries"]["outcomes"] == {"ok": 1, "withheld": 2}
    assert cloud["queries_with_relevant_withheld"] == 1
    assert report["arms"]["onhost"]["corpus"]["rows_withheld"] == 0


def test_a_local_declaration_on_the_hosted_default_is_refused(
    inputs: tuple[Path, Path], tmp_path: Path
) -> None:
    with pytest.raises(EvalConfigError, match="arm 'bad'"):
        run_eval(
            *inputs,
            [_arm("bad", base_url=None, local=True)],
            tmp_path / "out",
            build_client=_builder({}),
        )


# --- failure is an outcome ----------------------------------------------------


def test_an_arm_failing_mid_corpus_does_not_sink_the_others(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    out = tmp_path / "out"
    log: dict[str, list[list[str]]] = {}
    report = run_eval(
        *inputs,
        [_arm("flaky"), _arm("steady")],
        out,
        build_client=_builder(log, flaky={"fail_on": 2}),
    )
    flaky_batches = [
        (r["batch_id"], r["outcome"])
        for r in read_jsonl(out / "corpus_calls.jsonl")
        if r["arm"] == "flaky"
    ]
    assert flaky_batches == [
        ("batch-000000", "ok"),
        ("batch-000001", "failed"),
        ("batch-000002", "ok"),
    ]
    failed = next(
        r for r in read_jsonl(out / "corpus_calls.jsonl") if r["outcome"] == "failed"
    )
    assert failed["error"] == "RuntimeError"
    calls = read_jsonl(out / "calls.jsonl")
    assert {r["arm"] for r in calls} == {"steady"}
    assert report["arms"]["flaky"]["corpus"]["complete"] is False
    assert report["arms"]["flaky"]["queries_scored"] == 0
    assert report["arms"]["steady"]["queries_scored"] == 2

    # Delete the failed batch's row to retry it; the arm's queries follow.
    kept = [
        r for r in read_jsonl(out / "corpus_calls.jsonl") if r["outcome"] != "failed"
    ]
    _write_jsonl(out / "corpus_calls.jsonl", kept)
    retry: dict[str, list[list[str]]] = {}
    again = run_eval(
        *inputs, [_arm("flaky"), _arm("steady")], out, build_client=_builder(retry)
    )
    assert retry["flaky"][0] == ["gamma note", "delta note"]
    assert "steady" not in retry
    assert again["arms"]["flaky"]["queries_scored"] == 2


def test_concurrent_arms_score_as_the_serial_run_does(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    serial = run_eval(*inputs, [_arm()], tmp_path / "s", build_client=_builder({}))
    pooled = run_eval(
        *inputs,
        [_arm(concurrency=3), _arm("arm-b", concurrency=2)],
        tmp_path / "p",
        build_client=_builder({}),
    )
    for name in ("arm-a", "arm-b"):
        assert pooled["arms"][name]["metrics"] == serial["arms"]["arm-a"]["metrics"]


# --- inputs and the command line ---------------------------------------------


def test_bad_inputs_are_config_errors(tmp_path: Path) -> None:
    good = _write_jsonl(tmp_path / "q.jsonl", _QUERIES)
    dup = _write_jsonl(tmp_path / "c.jsonl", [_CORPUS[0], _CORPUS[0]])
    with pytest.raises(EvalConfigError, match="duplicate id"):
        run_eval(dup, good, [_arm()], tmp_path / "o", build_client=_builder({}))
    nothing = _write_jsonl(tmp_path / "q2.jsonl", [{"query_id": "q", "text": "x"}])
    corpus = _write_jsonl(tmp_path / "c2.jsonl", _CORPUS)
    with pytest.raises(EvalConfigError, match="relevant_ids or relevance"):
        run_eval(corpus, nothing, [_arm()], tmp_path / "o", build_client=_builder({}))


def test_graded_relevance_reaches_the_ndcg(tmp_path: Path) -> None:
    corpus = _write_jsonl(tmp_path / "c.jsonl", _CORPUS)
    queries = _write_jsonl(
        tmp_path / "q.jsonl",
        [
            {
                "query_id": "q1",
                "text": "first question",
                "relevant_ids": ["d1"],
                "relevance": {"d3": 3},
            }
        ],
    )
    report = run_eval(
        corpus, queries, [_arm()], tmp_path / "out", build_client=_builder({})
    )
    calls = read_jsonl(tmp_path / "out/calls.jsonl")
    assert calls[0]["relevant"] == [
        {"id": "d1", "grade": 1, "rank": 2},
        {"id": "d3", "grade": 3, "rank": 1},
    ]
    assert report["arms"]["arm-a"]["metrics"]["ndcg@10"] == pytest.approx(1.0)


def _arm_file(tmp_path: Path) -> Path:
    path = tmp_path / "arms.json"
    path.write_text(json.dumps({"arms": [_arm().model_dump(mode="json")]}))
    return path


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_the_command_exits_the_same_whatever_the_format(
    tmp_path: Path,
    inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    monkeypatch.setattr(
        ev, "OpenAICompatibleEmbedder", lambda arm, timeout: FakeEmbedder([])
    )
    corpus, queries = inputs
    argv = [
        "--corpus",
        str(corpus),
        "--queries",
        str(queries),
        "--arms",
        str(_arm_file(tmp_path)),
        "--format",
        output_format,
    ]
    with capture_logs():
        ok = ev.eval_embeddings_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["arm-a"]["queries_scored"] == 2
        assert payload["common_queries"] == 2
    else:
        assert "arm-a: corpus_complete=True own: scored=2" in out
        assert "common queries (scored by every arm): 2" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = ev.eval_embeddings_main([*argv, "--output", str(tmp_path / "repo/o")])
    captured = capsys.readouterr()
    assert refused == 1
    assert "inside a git work tree" in captured.err
    if output_format == "json":
        assert json.loads(captured.out)["status"] == "error"


def test_the_command_is_dispatched_from_the_capture_entry_point(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from trellis_workers.session_capture import __main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(
        entry, "eval_embeddings_main", lambda argv: seen.append(argv) or 0
    )
    assert entry.main(["eval-embeddings", "--corpus", "x"]) == 0
    assert seen == [["--corpus", "x"]]


# --- gate fixes: common set, vector files, keys, settings, vectors ------------

_MIXED_QUERIES = [
    {
        "query_id": "q1",
        "text": "first question",
        "relevant_ids": ["d3", "d1"],
        "sensitivity": "public",
    },
    {
        "query_id": "q2",
        "text": "second question",
        "relevant_ids": ["d2"],
        "sensitivity": "restricted",
    },
    {"query_id": "q3", "text": "third question", "relevant_ids": ["d1"]},
]


def test_arms_are_compared_on_the_queries_every_arm_scored(tmp_path: Path) -> None:
    corpus = _write_jsonl(
        tmp_path / "c.jsonl", [{**row, "sensitivity": "public"} for row in _CORPUS]
    )
    queries = _write_jsonl(tmp_path / "q.jsonl", _MIXED_QUERIES)
    report = run_eval(
        corpus,
        queries,
        [_arm("hosted", local=False), _arm("onhost", local=True)],
        tmp_path / "out",
        ks=[1],
        build_client=_builder({}),
    )
    hosted, onhost = report["arms"]["hosted"], report["arms"]["onhost"]
    # The hosted arm is sent q1 only (public); q2 is restricted, q3 unlabelled.
    assert hosted["queries_scored"] == 1
    assert onhost["queries_scored"] == 3
    # Per arm: q1 has d3 at rank 1 and d1 at 2 (recall@1 0.5), q2 and q3 1.0.
    assert onhost["metrics"]["recall@1"] == pytest.approx(2.5 / 3, abs=1e-4)
    assert report["common_queries"] == 1
    for arm in (hosted, onhost):
        assert arm["common"]["queries"] == 1
    assert onhost["common"]["metrics"]["recall@1"] == 0.5
    assert onhost["common"]["metrics"]["recall@1_ci95"] is None
    summary = json.loads((tmp_path / "out/summary-onhost.json").read_text())
    assert summary["common"] == onhost["common"]
    text = ev._text_report(report)
    assert "common queries (scored by every arm): 1" in text
    assert "onhost: corpus_complete=True own: scored=3 recall@1=0.8333" in text
    assert "common: scored=1 recall@1=0.5 " in text


def _lose_a_batch_before_the_queries(inputs: tuple[Path, Path], out: Path) -> Path:
    # Calls 1-3 are the corpus's three batches; call 4 is the first query.
    # Its log lines are captured so that a caller reading stdout as JSON
    # reads only the command's output.
    with capture_logs(), pytest.raises(KeyboardInterrupt):
        run_eval(
            *inputs,
            [_arm("lost")],
            out,
            build_client=_builder({}, lost={"interrupt_on": 4}),
        )
    return out / "vectors/lost/batch-000001.npz"


def test_a_lost_vector_file_fails_its_arm_by_name_and_spares_the_others(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    out = tmp_path / "out"
    _lose_a_batch_before_the_queries(inputs, out).unlink()
    log: dict[str, list[list[str]]] = {}
    with capture_logs() as logs:
        report = run_eval(
            *inputs, [_arm("lost"), _arm("steady")], out, build_client=_builder(log)
        )
    lost = report["arms"]["lost"]
    assert lost["corpus"]["complete"] is False
    assert "batch-000001: its vector file is missing" in lost["corpus"]["vectors_error"]
    assert "delete the row for batch-000001" in lost["corpus"]["vectors_error"]
    # Never scored on a shrunken index, and never counted as withheld.
    assert lost["queries_scored"] == 0
    assert "lost" not in log
    assert {r["arm"] for r in read_jsonl(out / "calls.jsonl")} == {"steady"}
    assert report["arms"]["steady"]["queries_scored"] == 2
    assert any(e["event"] == "model_eval_corpus_unusable" for e in logs)

    # Deleting the named row re-embeds that batch and the arm's queries follow.
    kept = [
        r
        for r in read_jsonl(out / "corpus_calls.jsonl")
        if (r["arm"], r["batch_id"]) != ("lost", "batch-000001")
    ]
    _write_jsonl(out / "corpus_calls.jsonl", kept)
    retry: dict[str, list[list[str]]] = {}
    again = run_eval(
        *inputs, [_arm("lost"), _arm("steady")], out, build_client=_builder(retry)
    )
    assert retry["lost"][0] == ["gamma note", "delta note"]
    assert again["arms"]["lost"]["queries_scored"] == 2
    assert again["arms"]["lost"]["corpus"]["vectors_error"] is None


def test_a_vector_file_short_of_its_row_fails_its_arm(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    out = tmp_path / "out"
    path = _lose_a_batch_before_the_queries(inputs, out)
    with np.load(path, allow_pickle=False) as data:
        ids, vectors = list(data["ids"]), data["vectors"]
    with path.open("wb") as handle:
        np.savez(handle, ids=np.asarray(ids[:1]), vectors=vectors[:1])
    report = run_eval(*inputs, [_arm("lost")], out, build_client=_builder({}))
    error = report["arms"]["lost"]["corpus"]["vectors_error"]
    assert "holds 1 ids, its row says 2 were embedded" in error
    assert report["arms"]["lost"]["queries_scored"] == 0


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_a_truncated_vector_file_is_a_clean_arm_error_on_the_command_line(
    tmp_path: Path,
    inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    out = tmp_path / "out"
    path = _lose_a_batch_before_the_queries(inputs, out)
    path.write_bytes(path.read_bytes()[: path.stat().st_size // 2])
    arms = tmp_path / "arms.json"
    arms.write_text(
        json.dumps(
            {
                "arms": [
                    _arm("lost").model_dump(mode="json"),
                    _arm("steady").model_dump(mode="json"),
                ]
            }
        )
    )
    monkeypatch.setattr(
        ev, "OpenAICompatibleEmbedder", lambda arm, timeout: FakeEmbedder([])
    )
    corpus, queries = inputs
    argv = ["--corpus", str(corpus), "--queries", str(queries), "--arms", str(arms)]
    with capture_logs():
        code = ev.eval_embeddings_main(
            [*argv, "--output", str(out), "--format", output_format]
        )
    captured = capsys.readouterr()
    assert code == 0
    assert "Traceback" not in captured.out + captured.err
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "ok"
        lost = payload["arms"]["lost"]
        assert (
            "batch-000001: its vector file is unreadable"
            in (lost["corpus"]["vectors_error"])
        )
        assert payload["arms"]["steady"]["queries_scored"] == 2
    else:
        assert "lost: vectors_error: batch-000001: its vector file is unreadable" in (
            captured.out
        )
    # The other arm's finished rows are on disk.
    steady = [r for r in read_jsonl(out / "calls.jsonl") if r["arm"] == "steady"]
    assert len(steady) == 3


_SENTINEL = "sk-fake-sentinel-7f3a9c"


@pytest.mark.parametrize(
    "arm_fields",
    [
        {"api_key": _SENTINEL},
        {"api_key_env": _SENTINEL},
        {"api_key": _SENTINEL, "model": None},
    ],
    ids=["extra-field", "key-as-variable", "whole-arm-in-error"],
)
def test_an_arm_file_error_never_prints_a_key(
    tmp_path: Path,
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    arm_fields: dict[str, Any],
) -> None:
    # Sentinel fields first: pydantic cuts a long input's repr, so a later
    # value could escape this check by truncation alone.
    arm = {**arm_fields, **_arm().model_dump(mode="json")}
    arm.update(arm_fields)
    arm = {k: v for k, v in arm.items() if v is not None}
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [arm]}))
    with pytest.raises(EvalConfigError) as caught:
        ev.load_arms(arms)
    assert _SENTINEL not in str(caught.value)
    assert "arms.0" in str(caught.value)
    corpus, queries = inputs
    argv = ["--corpus", str(corpus), "--queries", str(queries), "--arms", str(arms)]
    with capture_logs():
        code = ev.eval_embeddings_main(
            [*argv, "--output", str(tmp_path / "out"), "--format", "json"]
        )
    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["status"] == "error"
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err


@pytest.mark.parametrize("shape", ["unknown-arm-field", "unknown-top-level-key"])
def test_an_arm_file_error_never_prints_a_key_typed_as_a_name(
    tmp_path: Path,
    inputs: tuple[Path, Path],
    capsys: pytest.CaptureFixture[str],
    shape: str,
) -> None:
    # pydantic's ``loc`` carries an unknown field name as typed.
    arm = _arm().model_dump(mode="json")
    arm_file: dict[str, Any] = {"arms": [arm]}
    if shape == "unknown-arm-field":
        arm[_SENTINEL] = 1
    else:
        arm_file[_SENTINEL] = 1
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps(arm_file))
    with pytest.raises(EvalConfigError, match="<key>") as caught:
        ev.load_arms(arms)
    assert _SENTINEL not in str(caught.value)
    corpus, queries = inputs
    argv = ["--corpus", str(corpus), "--queries", str(queries), "--arms", str(arms)]
    with capture_logs():
        code = ev.eval_embeddings_main(
            [*argv, "--output", str(tmp_path / "out"), "--format", "json"]
        )
    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["status"] == "error"
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err


def test_a_yaml_error_beside_a_key_never_prints_it(tmp_path: Path) -> None:
    arms = tmp_path / "arms.yaml"
    arms.write_text(f"arms:\n  - name: a\n    api_key: {_SENTINEL}\n   bad: [\n")
    with pytest.raises(EvalConfigError, match="YAML error at line") as caught:
        ev.load_arms(arms)
    assert _SENTINEL not in str(caught.value)


#: A key made only of letters and digits: it fits the variable-name pattern,
#: so only the messages themselves can keep it out of the output.
_NAME_SHAPED_KEY = "sk7f3a9cSENTINEL0"


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_a_key_typed_into_api_key_env_is_never_printed(
    tmp_path: Path,
    inputs: tuple[Path, Path],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    monkeypatch.delenv(_NAME_SHAPED_KEY, raising=False)
    arms = tmp_path / "arms.json"
    arms.write_text(
        json.dumps(
            {"arms": [_arm(api_key_env=_NAME_SHAPED_KEY).model_dump(mode="json")]}
        )
    )
    corpus, queries = inputs
    argv = ["--corpus", str(corpus), "--queries", str(queries), "--arms", str(arms)]
    with capture_logs():
        code = ev.eval_embeddings_main(
            [*argv, "--output", str(tmp_path / "out"), "--format", output_format]
        )
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'arm-a' is not set" in captured.err
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert _NAME_SHAPED_KEY not in json.dumps(payload)
    assert _NAME_SHAPED_KEY not in captured.out
    assert _NAME_SHAPED_KEY not in captured.err


def test_a_yaml_alias_naming_a_key_is_never_printed(tmp_path: Path) -> None:
    arms = tmp_path / "arms.yaml"
    arms.write_text(f"arms:\n  - name: a\n    api_key_env: *{_NAME_SHAPED_KEY}\n")
    with pytest.raises(EvalConfigError, match="YAML error at line 3") as caught:
        ev.load_arms(arms)
    assert _NAME_SHAPED_KEY not in str(caught.value)


def test_local_must_be_a_real_boolean(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [{**_arm().model_dump(), "local": "true"}]}))
    with pytest.raises(EvalConfigError, match="local"):
        ev.load_arms(arms)
    yaml_arms = tmp_path / "arms.yaml"
    yaml_arms.write_text(
        "arms:\n  - name: a\n    model: m\n    api_key_env: K\n    local: true\n"
    )
    assert ev.load_arms(yaml_arms)[0].local is True


def test_a_changed_queries_file_neither_refuses_nor_re_embeds_the_corpus(
    tmp_path: Path, inputs: tuple[Path, Path]
) -> None:
    corpus, queries = inputs
    out = tmp_path / "out"
    with pytest.raises(KeyboardInterrupt):
        run_eval(
            corpus,
            queries,
            [_arm()],
            out,
            build_client=_builder({}, **{"arm-a": {"interrupt_on": 2}}),
        )
    (row,) = read_jsonl(out / "corpus_calls.jsonl")
    assert "corpus_sha256" in row
    assert "queries_sha256" not in row
    changed_queries = _write_jsonl(tmp_path / "queries2.jsonl", _QUERIES[:2])
    log: dict[str, list[list[str]]] = {}
    report = run_eval(
        corpus, changed_queries, [_arm()], out, build_client=_builder(log)
    )
    assert ["alpha note", "beta note"] not in log["arm-a"]
    assert report["arms"]["arm-a"]["queries_scored"] == 2
    # Query rows still record, and are refused on, both digests.
    assert all("queries_sha256" in r for r in read_jsonl(out / "calls.jsonl"))
    with pytest.raises(EvalConfigError, match="queries_sha256"):
        run_eval(corpus, queries, [_arm()], out, build_client=_builder({}))


def test_ranking_is_by_cosine_not_by_vector_length(tmp_path: Path) -> None:
    # A long vector in a worse direction wins a dot product, never a cosine.
    vectors = {
        "long note": [10.0, 1.0],
        "near note": [0.6, 0.8],
        "the question": [0.0, 2.0],
    }
    corpus = _write_jsonl(
        tmp_path / "c.jsonl",
        [{"id": "long", "text": "long note"}, {"id": "near", "text": "near note"}],
    )
    queries = _write_jsonl(
        tmp_path / "q.jsonl",
        [{"query_id": "q", "text": "the question", "relevant_ids": ["near"]}],
    )
    report = run_eval(
        corpus,
        queries,
        [_arm()],
        tmp_path / "out",
        ks=[1],
        build_client=lambda arm: FakeEmbedder([], vectors=vectors),
    )
    (call,) = read_jsonl(tmp_path / "out/calls.jsonl")
    assert call["relevant"] == [{"id": "near", "grade": 1, "rank": 1}]
    assert report["arms"]["arm-a"]["metrics"]["recall@1"] == 1.0


class _Reply:
    def __init__(self, vectors: list[list[float]]) -> None:
        self._vectors = vectors

    def embed_batch(self, texts: list[str]) -> EmbedReply:
        return EmbedReply(vectors=self._vectors, prompt_tokens=None)


@pytest.mark.parametrize(
    ("vectors", "error"),
    [
        ([[1.0, 0.0], [0.0, 0.0]], "reply_zero_vector"),
        ([[1.0, 0.0], [math.inf, 0.0]], "reply_not_finite"),
        ([[1.0, 0.0], [math.nan, 1.0]], "reply_not_finite"),
        ([[1.0, 0.0], [1e300, 0.0]], "reply_not_finite"),
    ],
)
def test_a_vector_with_no_direction_is_a_failed_call(
    vectors: list[list[float]], error: str
) -> None:
    sent = ev._send(_Reply(vectors), ["a", "b"], dimensions=None)
    assert sent.vectors is None
    assert sent.error == error
