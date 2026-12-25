"""The extraction stage, with fake LLM clients only: no network, no key.

Every sample row and every name below is invented for these tests.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from trellis.extract.draft_policy import apply_memory_draft_policy
from trellis.extract.save_memory import MEMORY_EXTRACT_MAX_TOKENS
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.schemas.extraction import (
    EdgeDraft,
    EntityDraft,
    ExtractionProvenance,
    ExtractionResult,
)
from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import extraction as xv
from trellis_workers.model_eval.extraction import (
    ExpectedExtraction,
    LLMExtractionArm,
    extraction_metrics,
    policy_marks,
    run_eval,
    score_row,
)
from trellis_workers.model_eval.files import read_jsonl


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _llm_arm(**fields: Any) -> LLMExtractionArm:
    return LLMExtractionArm(
        **{
            "name": "llm-a",
            "kind": "llm",
            "model": "fake-model",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key_env": "FAKE_EXTRACT_EVAL_KEY",
        }
        | fields
    )


def _entities(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"name": name, "entity_type": kind} for name, kind in pairs]


def _reply(
    entities: list[dict[str, str]], edges: list[dict[str, str]] | None = None
) -> str:
    return json.dumps({"entities": entities, "edges": edges or []})


_DEFAULT_REPLY = _reply(_entities(("Quillfeather Press", "organization")))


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
        self._reply = reply or (lambda _prompt: _DEFAULT_REPLY)
        self._raise = raise_exc

    async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
        self.calls.append(messages)
        if self._raise is not None:
            raise self._raise
        return LLMResponse(
            content=self._reply(messages[-1].content),
            model="fake-model",
            usage=TokenUsage(prompt_tokens=100, completion_tokens=20, total_tokens=120),
        )


def _builder(
    calls: list[list[Any]], **fake: Any
) -> Callable[[LLMExtractionArm], FakeLLM]:
    def build(arm: LLMExtractionArm) -> FakeLLM:
        del arm
        return FakeLLM(calls, **fake)

    return build


# --- scoring -----------------------------------------------------------------

_HAND_EXPECTED = ExpectedExtraction.model_validate(
    {
        "entities": [
            {"name": "Mira Okonkwo", "entity_type": "person", "aliases": ["Mira"]},
            {"name": "Lantern Loom", "entity_type": "tool"},
        ],
        "edges": [
            {"source": "Mira", "target": "Lantern Loom", "edge_kind": "uses"},
        ],
    }
)

_HAND_PREDICTED: dict[str, Any] = {
    "entities": [
        # Matches Mira Okonkwo through her alias, case aside; type right
        # once canonicalised ("Person" vs "person").
        {"name": "  MIRA ", "entity_type": "Person"},
        # Matches Lantern Loom once whitespace collapses; type wrong.
        {"name": "Lantern   Loom", "entity_type": "organization"},
        # A second draft of an entity already matched: an extra.
        {"name": "Mira Okonkwo", "entity_type": "person"},
        # Names nothing expected: an extra.
        {"name": "Copperfield Mill", "entity_type": "organization"},
    ],
    "edges": [
        # Both endpoints resolve (one by alias); kind agrees.
        {"source": "mira okonkwo", "target": "lantern loom", "edge_kind": "uses"},
        # One endpoint names no expected entity.
        {"source": "Mira", "target": "Copperfield Mill", "edge_kind": "uses"},
        # Both resolve but in the wrong direction: unsupported, not unmatched.
        {"source": "Lantern Loom", "target": "Mira", "edge_kind": "uses"},
    ],
}


def test_score_row_on_a_hand_computed_case() -> None:
    counts = score_row(_HAND_EXPECTED, _HAND_PREDICTED)
    assert counts == {
        "entities_expected": 2,
        "entities_predicted": 4,
        "entities_matched": 2,
        "entities_typed": 2,
        "entities_typed_right": 1,
        "edges_expected": 1,
        "edges_predicted": 3,
        "edges_matched": 1,
        "edges_endpoint_unmatched": 1,
        "edges_kinded": 1,
        "edges_kinded_right": 1,
    }


def test_a_reversed_edge_is_not_a_match() -> None:
    # The only predicted edge joins the right entities the wrong way round.
    counts = score_row(
        _HAND_EXPECTED,
        {
            "entities": [],
            "edges": [
                {"source": "Lantern Loom", "target": "Mira", "edge_kind": "uses"}
            ],
        },
    )
    assert counts["edges_matched"] == 0
    assert counts["edges_endpoint_unmatched"] == 0
    assert counts["edges_kinded"] == 0


@pytest.mark.parametrize("order", ["kind_order", "reversed_order"])
def test_kind_agreement_does_not_depend_on_predicted_edge_order(order: str) -> None:
    # Two expected edges on one directed pair, of different kinds.
    expected = ExpectedExtraction.model_validate(
        {
            "entities": [{"name": "Mira Okonkwo"}, {"name": "Lantern Loom"}],
            "edges": [
                {
                    "source": "Mira Okonkwo",
                    "target": "Lantern Loom",
                    "edge_kind": "uses",
                },
                {
                    "source": "Mira Okonkwo",
                    "target": "Lantern Loom",
                    "edge_kind": "maintains",
                },
            ],
        }
    )
    predicted_edges = [
        {"source": "Mira Okonkwo", "target": "Lantern Loom", "edge_kind": kind}
        for kind in ("uses", "maintains")
    ]
    if order == "reversed_order":
        predicted_edges.reverse()
    counts = score_row(expected, {"entities": [], "edges": predicted_edges})
    assert counts["edges_matched"] == 2
    assert counts["edges_kinded"] == 2
    assert counts["edges_kinded_right"] == 2


def test_an_alias_is_a_match_and_a_bare_name_without_it_is_not() -> None:
    no_alias = ExpectedExtraction.model_validate(
        {"entities": [{"name": "Mira Okonkwo"}], "edges": []}
    )
    with_alias = ExpectedExtraction.model_validate(
        {"entities": [{"name": "Mira Okonkwo", "aliases": ["Mira"]}], "edges": []}
    )
    predicted = {"entities": [{"name": "mira", "entity_type": "person"}]}
    assert score_row(no_alias, predicted)["entities_matched"] == 0
    assert score_row(with_alias, predicted)["entities_matched"] == 1


def test_extraction_metrics_on_a_hand_computed_case() -> None:
    no_entities = ExpectedExtraction.model_validate({"entities": []})
    one_entity_no_edges = ExpectedExtraction.model_validate(
        {"entities": [{"name": "Saltmarsh Ferry"}], "edges": []}
    )
    metrics = extraction_metrics(
        [
            (_HAND_EXPECTED, _HAND_PREDICTED),
            # Expects nothing, predicts nothing: no precision, recall or F1 row.
            (no_entities, {"entities": [], "edges": []}),
            # Expects one entity, predicts none: recall 0, F1 0, no precision.
            (one_entity_no_edges, {"entities": [], "edges": []}),
        ]
    )
    entities = metrics["entities"]
    assert metrics["rows"] == 3
    # Precision over the one row that predicted: 2/4.
    assert entities["precision"] == {"mean": 0.5, "ci95": None, "rows": 1}
    # Recall over the two rows that expected: 2/2 and 0/1.
    assert entities["recall"]["mean"] == 0.5
    assert entities["recall"]["rows"] == 2
    # F1 = 2tp / (pred + exp): 4/6 and 0.
    assert entities["f1"]["mean"] == pytest.approx(0.3333)
    assert entities["f1"]["rows"] == 2
    assert entities["micro"] == {
        "matched": 2,
        "predicted": 4,
        "expected": 3,
        "precision": 0.5,
        "recall": 0.6667,
        "f1": 0.5714,
    }
    assert entities["type_accuracy"] == 0.5
    assert entities["unsupported"] == 2
    edges = metrics["edges"]
    # The no-entities row named no edge list, so it is not an edge row.
    assert edges["rows"] == 2
    assert edges["precision"]["mean"] == pytest.approx(0.3333)
    assert edges["precision"]["rows"] == 1
    # The second edge row expects no edge: no recall row.
    assert edges["recall"] == {"mean": 1.0, "ci95": None, "rows": 1}
    assert edges["kind_accuracy"] == 1.0
    assert edges["unsupported"] == 2
    assert edges["endpoint_unmatched"] == 1


def test_an_empty_denominator_is_none_never_zero() -> None:
    nothing = extraction_metrics([])
    for part in ("entities", "edges"):
        block = nothing[part]
        for figure in ("precision", "recall", "f1"):
            assert block[figure] == {"mean": None, "ci95": None, "rows": 0}
            assert block["micro"][figure] is None
    assert nothing["entities"]["type_accuracy"] is None
    assert nothing["edges"]["kind_accuracy"] is None
    # Rows that name no type, and expect no edges: still None, not 0.0.
    untyped = ExpectedExtraction.model_validate({"entities": [{"name": "Kestrel"}]})
    metrics = extraction_metrics(
        [(untyped, {"entities": [{"name": "kestrel", "entity_type": "x"}]})]
    )
    assert metrics["entities"]["type_accuracy"] is None
    assert metrics["edges"]["rows"] == 0
    assert metrics["edges"]["recall"]["mean"] is None


# --- the draft-policy view ---------------------------------------------------


def _result(
    entities: list[tuple[str, str]],
    edges: list[tuple[str, str]],
    *,
    entity_ids: dict[str, str] | None = None,
) -> ExtractionResult:
    ids = entity_ids or {}
    return ExtractionResult(
        entities=[
            EntityDraft(name=n, entity_type=t, entity_id=ids.get(n))
            for n, t in entities
        ],
        edges=[
            EdgeDraft(source_id=s, target_id=t, edge_kind="mentions") for s, t in edges
        ],
        extractor_used="fake",
        tier="llm",
        provenance=ExtractionProvenance(extractor_name="fake"),
    )


def test_the_policy_view_keeps_what_the_draft_policy_keeps() -> None:
    result = _result(
        [
            ("Tobiah Venn", "person"),
            ("Claude", "Person"),
            ("Claude", "software"),
            ("Quillfeather Press", "organization"),
        ],
        [
            ("Tobiah Venn", "Quillfeather Press"),
            ("Claude", "Quillfeather Press"),
            ("Quillfeather Press", "Quillfeather Press"),
            # References the dropped participant by its entity_id, not its
            # name: the policy drops it too.
            ("ent-tobiah-venn", "Quillfeather Press"),
        ],
        entity_ids={"Tobiah Venn": "ent-tobiah-venn"},
    )
    names = ["Tobiah Venn"]
    entity_kept, edge_kept = policy_marks(result, names)
    with capture_logs():
        real = apply_memory_draft_policy(result, doc_id="d1", participant_names=names)
    assert [
        (e.name, e.entity_type)
        for e, kept in zip(result.entities, entity_kept, strict=True)
        if kept
    ] == [(e.name, e.entity_type) for e in real.entities]
    assert [
        (e.source_id, e.target_id)
        for e, kept in zip(result.edges, edge_kept, strict=True)
        if kept
    ] == [(e.source_id, e.target_id) for e in real.edges]
    assert entity_kept == [False, False, True, True]
    assert edge_kept == [False, False, True, False]


def test_raw_and_policy_kept_views_are_scored_separately(tmp_path: Path) -> None:
    rows = [
        {
            "id": "p1",
            "text": "Tobiah Venn talked with Claude about Quillfeather Press.",
            "expected": {
                "entities": [
                    {"name": "Quillfeather Press"},
                    {"name": "Tobiah Venn", "entity_type": "person"},
                ],
            },
            "participant_names": ["Tobiah Venn"],
            "sensitivity": "public",
        }
    ]
    reply = _reply(
        _entities(
            ("Quillfeather Press", "organization"),
            ("Tobiah Venn", "person"),
            ("Claude", "person"),
        )
    )
    with capture_logs() as logs:
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_llm_arm()],
            tmp_path / "out",
            build_client=_builder([], reply=lambda _p: reply),
        )
    arm = report["arms"]["llm-a"]
    # Raw: 2 of 3 drafts match, both expected found.
    assert arm["raw"]["entities"]["micro"]["matched"] == 2
    assert arm["raw"]["entities"]["micro"]["predicted"] == 3
    assert arm["raw"]["entities"]["unsupported"] == 1
    # Kept: the policy drops both participants, so recall halves and the
    # extra goes.
    kept = arm["policy_kept"]["entities"]
    assert kept["micro"] == {
        "matched": 1,
        "predicted": 1,
        "expected": 2,
        "precision": 1.0,
        "recall": 0.5,
        "f1": 0.6667,
    }
    assert kept["unsupported"] == 0
    assert "Tobiah Venn" not in repr(logs)


# --- running arms ------------------------------------------------------------

_EGRESS_ROWS: list[dict[str, Any]] = [
    {
        "id": "e1",
        "text": "Public note about Quillfeather Press.",
        "expected": {"entities": [{"name": "Quillfeather Press"}]},
        "sensitivity": "public",
    },
    {
        "id": "e2",
        "text": "Internal note about Quillfeather Press.",
        "expected": {"entities": [{"name": "Quillfeather Press"}]},
        "sensitivity": "internal",
    },
    {
        "id": "e3",
        "text": "Restricted note about Quillfeather Press.",
        "expected": {"entities": [{"name": "Quillfeather Press"}]},
        "sensitivity": "restricted",
    },
    {
        "id": "e4",
        "text": "Unlabelled note about Quillfeather Press.",
        "expected": {"entities": [{"name": "Quillfeather Press"}]},
    },
]


def test_the_production_prompt_and_budget_reach_the_model(tmp_path: Path) -> None:
    seen: list[dict[str, Any]] = []

    class Recording(FakeLLM):
        async def generate(self, *, messages: list[Any], **kw: Any) -> LLMResponse:
            seen.append({"messages": messages, **kw})
            return await super().generate(messages=messages)

    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1]),
        [_llm_arm()],
        tmp_path / "out",
        build_client=lambda arm: Recording([]),
    )
    assert len(seen) == 1
    assert seen[0]["max_tokens"] == MEMORY_EXTRACT_MAX_TOKENS == 1000
    assert "Do not produce edges" in seen[0]["messages"][0].content
    assert "Public note about Quillfeather Press." in seen[0]["messages"][-1].content
    assert report["arms"]["llm-a"]["llm_calls"] == 1
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["outcome"] == "ok"
    assert row["prompt_tokens"] == 100
    assert row["completion_tokens"] == 20
    assert row["llm_calls"] == 1
    assert row["salvage_kind"] is None


def test_a_hosted_arm_never_sees_a_row_above_its_route(tmp_path: Path) -> None:
    hosted: list[list[Any]] = []
    local: list[list[Any]] = []

    def build(arm: LLMExtractionArm) -> FakeLLM:
        return FakeLLM(local if arm.local else hosted)

    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
        [_llm_arm(name="hosted"), _llm_arm(name="onbox", local=True)],
        tmp_path / "out",
        build_client=build,
    )
    sent = [m[-1].content for m in hosted]
    assert sum("Public note" in text for text in sent) == 1
    assert sum("Internal note" in text for text in sent) == 1
    assert not any("Restricted note" in text for text in sent)
    assert not any("Unlabelled note" in text for text in sent)
    assert len(local) == 4
    assert report["sample"] == {
        "rows": 4,
        "unlabelled": 1,
        "expected_entities": 4,
        "rows_expecting_edges": 0,
        "expected_edges": 0,
    }
    arm = report["arms"]["hosted"]
    assert arm["outcomes"] == {"ok": 2, "withheld": 2}
    assert arm["rows_scored"] == 2
    assert arm["raw"]["entities"]["recall"]["rows"] == 2
    withheld = [
        row
        for row in read_jsonl(tmp_path / "out/calls.jsonl")
        if row["outcome"] == "withheld"
    ]
    assert {row["case_id"] for row in withheld} == {"e3", "e4"}
    assert {row["egress_reason"] for row in withheld} == {"label_above_route"}
    assert all("predicted" not in row for row in withheld)


def test_arms_are_compared_on_the_rows_every_arm_scored(tmp_path: Path) -> None:
    def flaky(prompt: str) -> str:
        return _DEFAULT_REPLY if "Public" in prompt else "not json at all"

    def build(arm: LLMExtractionArm) -> FakeLLM:
        return FakeLLM([], flaky if arm.name == "hosted" else None)

    rows = _EGRESS_ROWS[:3]
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", rows),
        [_llm_arm(name="hosted"), _llm_arm(name="onbox", local=True)],
        tmp_path / "out",
        build_client=build,
    )
    # e1 scored by both; e2 unparseable on hosted; e3 withheld from hosted.
    assert report["common_rows"] == 1
    hosted = report["arms"]["hosted"]
    assert hosted["outcomes"] == {"failed": 1, "ok": 1, "withheld": 1}
    assert hosted["parse_failures"] == 1
    assert hosted["failure_kinds"] == {"parse_error": 1}
    onbox = report["arms"]["onbox"]
    assert onbox["rows_scored"] == 3
    assert onbox["raw"]["entities"]["recall"]["rows"] == 3
    assert onbox["common"]["rows"] == 1
    assert onbox["common"]["raw"]["entities"]["recall"]["rows"] == 1
    assert hosted["common"]["raw"]["entities"]["recall"]["mean"] == 1.0


def test_an_empty_common_set_reports_no_figure(tmp_path: Path) -> None:
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[2:]),
        [_llm_arm(name="hosted"), _llm_arm(name="onbox", local=True)],
        tmp_path / "out",
        build_client=_builder([]),
    )
    assert report["common_rows"] == 0
    common = report["arms"]["onbox"]["common"]["raw"]["entities"]
    assert common["recall"]["mean"] is None
    assert common["micro"]["precision"] is None


def test_a_salvaged_reply_is_scored_and_counted(tmp_path: Path) -> None:
    fenced = "Here you go:\n" + _DEFAULT_REPLY + "\nThanks"
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1]),
        [_llm_arm()],
        tmp_path / "out",
        build_client=_builder([], reply=lambda _p: fenced),
    )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"ok": 1}
    assert arm["salvaged"] == {"brace_span": 1}
    assert arm["raw"]["entities"]["recall"]["mean"] == 1.0


def test_an_answer_with_no_drafts_is_empty_and_scored(tmp_path: Path) -> None:
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1]),
        [_llm_arm()],
        tmp_path / "out",
        build_client=_builder([], reply=lambda _p: _reply([])),
    )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"empty": 1}
    assert arm["raw"]["entities"]["recall"]["mean"] == 0.0
    assert arm["raw"]["entities"]["precision"]["mean"] is None


_ROW_TEXT = "Wren Halloway keeps the ledger for Bramblecote Orchard."


@pytest.mark.parametrize(
    ("fake", "failure_kind", "error"),
    [
        (
            {
                "raise_exc": ConnectionError(
                    "refused at https://sk-fake-sentinel-in-a-message@host " + _ROW_TEXT
                )
            },
            "error",
            "ConnectionError",
        ),
        (
            {"reply": lambda _p: "I cannot answer about " + _ROW_TEXT},
            "parse_error",
            None,
        ),
    ],
    ids=["transport-error", "unparseable-reply"],
)
@pytest.mark.parametrize("output_format", ["json", "text"])
def test_a_failing_call_prints_nothing_from_the_row(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fake: dict[str, Any],
    failure_kind: str,
    error: str | None,
    output_format: str,
) -> None:
    rows = [
        {
            "id": "w1",
            "text": _ROW_TEXT,
            "expected": {"entities": [{"name": "Bramblecote Orchard"}]},
            "participant_names": ["Wren Halloway"],
            "metadata": {"title": "Ledger of Bramblecote"},
            "sensitivity": "public",
        }
    ]
    sample = _write_jsonl(tmp_path / "s.jsonl", rows)
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_llm_arm().model_dump(mode="json")]}))
    with capture_logs() as logs:
        report = run_eval(
            sample, [_llm_arm()], tmp_path / "out", build_client=_builder([], **fake)
        )
        code = xv.eval_extraction_main(
            [
                "--sample",
                str(sample),
                "--arms",
                str(arms),
                "--output",
                str(tmp_path / "out"),
                "--format",
                output_format,
            ]
        )
    assert code == 0
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"failed": 1}
    assert arm["failure_kinds"] == {failure_kind: 1}
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    if error is not None:
        assert row["error"] == error
    captured = capsys.readouterr()
    for text in (captured.out, captured.err, json.dumps(report), repr(logs)):
        for private in ("Wren Halloway", "Bramblecote", "sk-fake-sentinel"):
            assert private not in text


def test_a_slow_call_times_out_as_a_failed_row(tmp_path: Path) -> None:
    class Slow(FakeLLM):
        async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return await super().generate(messages=messages)

    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1]),
            [_llm_arm()],
            tmp_path / "out",
            timeout=0.05,
            build_client=lambda arm: Slow([]),
        )
    assert report["arms"]["llm-a"]["outcomes"] == {"failed": 1}
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["error"] == "TimeoutError"
    assert row["failure_kind"] == "error"
    assert row["latency_s"] < 5


# --- resume ------------------------------------------------------------------


def test_a_resume_skips_done_rows_and_refuses_a_changed_arm_or_sample(
    tmp_path: Path,
) -> None:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:2])
    out = tmp_path / "out"
    calls: list[list[Any]] = []
    run_eval(sample, [_llm_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2
    run_eval(sample, [_llm_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2
    # A price, concurrency or key-variable change is not a different arm.
    run_eval(
        sample,
        [_llm_arm(input_usd_per_mtok=3.0, concurrency=2, api_key_env="OTHER_KEY")],
        out,
        build_client=_builder(calls),
    )
    assert len(calls) == 2

    with pytest.raises(EvalConfigError, match="different config") as caught:
        run_eval(
            sample, [_llm_arm(model="other-model")], out, build_client=_builder(calls)
        )
    assert "'llm-a'" in str(caught.value)
    with pytest.raises(EvalConfigError, match="different config"):
        run_eval(sample, [_llm_arm(local=True)], out, build_client=_builder(calls))

    _write_jsonl(sample, _EGRESS_ROWS[:3])
    with pytest.raises(EvalConfigError, match="sample_sha256"):
        run_eval(sample, [_llm_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2


# --- inputs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ({"id": "x", "text": "t", "expected": {}}, "expected.entities"),
        (
            {"id": "x", "text": "t", "expected": {"entities": [{"name": " "}]}},
            "expected.entities.0.name",
        ),
        (
            {
                "id": "x",
                "text": "t",
                "expected": {"entities": [{"name": "galaxy", "aliases": ["  "]}]},
            },
            "blank alias",
        ),
        (
            {
                "id": "x",
                "text": "t",
                "expected": {
                    "entities": [
                        {"name": "galaxy"},
                        {"name": "b", "aliases": ["Galaxy"]},
                    ]
                },
            },
            "share a name or alias",
        ),
        (
            {
                "id": "x",
                "text": "t",
                "expected": {
                    "entities": [{"name": "a"}],
                    "edges": [{"source": "a", "target": "galaxy"}],
                },
            },
            "names no expected entity",
        ),
        (
            {"id": "x", "text": "t", "expected": {"entities": []}, "extra": 1},
            "<key>: Extra",
        ),
        ({"id": "x", "text": "", "expected": {"entities": []}}, "text"),
    ],
)
def test_a_bad_sample_row_is_refused_by_line_without_its_text(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    good = {"id": "ok", "text": "private words", "expected": {"entities": []}}
    sample = _write_jsonl(tmp_path / "s.jsonl", [good, row])
    with pytest.raises(EvalConfigError, match="line 2") as caught:
        xv.load_sample(sample)
    assert problem in str(caught.value)
    assert "galaxy" not in str(caught.value).lower()


def test_a_duplicate_sample_id_is_refused(tmp_path: Path) -> None:
    row = {"id": "same", "text": "t", "expected": {"entities": []}}
    with pytest.raises(EvalConfigError, match="line 2: duplicate id"):
        xv.load_sample(_write_jsonl(tmp_path / "s.jsonl", [row, row]))


def test_a_local_declaration_on_the_hosted_default_is_refused() -> None:
    with pytest.raises(EvalConfigError, match=r"arm .llm-a.*not usable"):
        xv.arm_route_is_local(_llm_arm(base_url=None, local=True))
    assert xv.arm_route_is_local(_llm_arm(local=True)) is True
    assert xv.arm_route_is_local(_llm_arm()) is False


_SENTINEL = "sk-fake-sentinel-7f3a9c"


def _run_main(tmp_path: Path, arms: Path, output_format: str) -> int:
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    return xv.eval_extraction_main(
        [
            "--sample",
            str(sample),
            "--arms",
            str(arms),
            "--output",
            str(tmp_path / "out"),
            "--format",
            output_format,
        ]
    )


def _arm_dict(**fields: Any) -> dict[str, Any]:
    return {**_llm_arm().model_dump(mode="json"), **fields}


@pytest.mark.parametrize(
    "arm_file",
    [
        # As a value.
        {"arms": [_arm_dict(api_key=_SENTINEL)]},
        {"arms": [_arm_dict(api_key_env=_SENTINEL)]},
        {"arms": [_arm_dict(base_url=_SENTINEL, model="")]},
        {"arms": [_arm_dict(model=_SENTINEL, local="yes")]},
        {"arms": [_arm_dict(kind=_SENTINEL)]},
        # As a dict key.
        {"arms": [_arm_dict(model={_SENTINEL: "x"})]},
        {"arms": {_SENTINEL: _arm_dict()}},
        # As an unknown field name.
        {"arms": [_arm_dict(**{_SENTINEL: 1})]},
        {"arms": [_arm_dict()], _SENTINEL: 1},
    ],
    ids=[
        "value-extra-field",
        "value-as-variable",
        "value-in-url-beside-an-error",
        "value-as-model-beside-an-error",
        "value-as-kind",
        "dict-key-where-a-string-belongs",
        "dict-key-where-the-list-belongs",
        "unknown-arm-field",
        "unknown-top-level-key",
    ],
)
@pytest.mark.parametrize("output_format", ["json", "text"])
def test_an_arm_file_error_never_prints_a_sentinel(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arm_file: dict[str, Any],
    output_format: str,
) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps(arm_file))
    with pytest.raises(EvalConfigError) as caught:
        xv.load_arms(arms)
    assert _SENTINEL not in str(caught.value)
    with capture_logs() as logs:
        code = _run_main(tmp_path, arms, output_format)
    captured = capsys.readouterr()
    assert code == 1
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert _SENTINEL not in payload["error"]
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err
    assert _SENTINEL not in repr(logs)


@pytest.mark.parametrize(
    "row",
    [
        {"id": "r1", "text": "t", "expected": {"entities": [], _SENTINEL: 1}},
        {"id": "r1", "text": "t", "expected": {"entities": [{_SENTINEL: "a"}]}},
        {"id": "r1", "text": "t", "expected": {"entities": {_SENTINEL: []}}},
        {"id": "r1", "text": "t", "expected": {"entities": [{"name": [_SENTINEL]}]}},
    ],
    ids=["unknown-field", "unknown-entity-field", "dict-key", "value"],
)
def test_a_sample_row_error_never_prints_a_sentinel(
    tmp_path: Path, row: dict[str, Any]
) -> None:
    sample = _write_jsonl(tmp_path / "s.jsonl", [row])
    with pytest.raises(EvalConfigError, match="line 1") as caught:
        xv.load_sample(sample)
    assert _SENTINEL not in str(caught.value)


def test_a_yaml_error_beside_a_key_never_prints_it(tmp_path: Path) -> None:
    arms = tmp_path / "arms.yaml"
    arms.write_text(
        f"arms:\n  - name: a\n    kind: llm\n    api_key: {_SENTINEL}\n   bad: [\n"
    )
    with pytest.raises(EvalConfigError, match="YAML error at line") as caught:
        xv.load_arms(arms)
    assert _SENTINEL not in str(caught.value)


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
    with capture_logs() as logs:
        code = _run_main(tmp_path, arms, output_format)
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'llm-a' set?" in captured.err
    if output_format == "json":
        assert json.loads(captured.out)["status"] == "error"
    for text in (captured.out, captured.err, repr(logs)):
        assert _NAME_SHAPED_KEY not in text


def test_local_must_be_a_real_boolean(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(local="true")]}))
    with pytest.raises(EvalConfigError, match="local"):
        xv.load_arms(arms)
    yaml_arms = tmp_path / "arms.yaml"
    yaml_arms.write_text(
        "arms:\n  - name: a\n    kind: llm\n    model: m\n    api_key_env: K\n"
        "    local: true\n"
    )
    assert xv.load_arms(yaml_arms)[0].local is True


def test_arm_names_must_be_unique(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict(), _arm_dict()]}))
    with pytest.raises(EvalConfigError, match="unique"):
        xv.load_arms(arms)


# --- command line ------------------------------------------------------------


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_the_command_exits_the_same_whatever_the_format(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    # A local arm whose key variable is unset cannot be built: run_eval with
    # a fake builder writes the rows first, so the command only scores them.
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    with capture_logs():
        run_eval(sample, [_llm_arm()], tmp_path / "out", build_client=_builder([]))
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_arm_dict()]}))
    argv = ["--sample", str(sample), "--arms", str(arms), "--format", output_format]
    with capture_logs():
        ok = xv.eval_extraction_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["llm-a"]["rows_scored"] == 1
        assert payload["edge_caveat"] == xv.EDGE_CAVEAT
    else:
        assert f"note: {xv.EDGE_CAVEAT}" in out
        assert "llm-a (llm): ok=1" in out
        assert "common rows (scored by every arm): 1" in out
        assert "own raw (1): entities p=1.0 r=1.0 f1=1.0" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = xv.eval_extraction_main([*argv, "--output", str(tmp_path / "repo/o")])
    captured = capsys.readouterr()
    assert refused == 1
    assert "inside a git work tree" in captured.err
    if output_format == "json":
        assert json.loads(captured.out)["status"] == "error"


def test_the_command_is_dispatched_from_the_capture_entry_point(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from trellis_workers.session_capture import __main__ as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(
        entry, "eval_extraction_main", lambda argv: seen.append(argv) or 0
    )
    assert entry.main(["eval-extraction", "--sample", "x"]) == 0
    assert seen == [["--sample", "x"]]


# --- the arm's completion budget (#1419) --------------------------------------


def _sent_max_tokens(tmp_path: Path, arm: LLMExtractionArm) -> list[int]:
    seen: list[int] = []

    class Recording(FakeLLM):
        async def generate(self, *, messages: list[Any], **kw: Any) -> LLMResponse:
            seen.append(kw["max_tokens"])
            return await super().generate(messages=messages)

    with capture_logs():
        run_eval(
            _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1]),
            [arm],
            tmp_path / "out",
            build_client=lambda _arm: Recording([]),
        )
    return seen


def test_an_arm_s_max_tokens_is_the_budget_sent(tmp_path: Path) -> None:
    assert _sent_max_tokens(tmp_path, _llm_arm(max_tokens=4000)) == [4000]


def test_an_arm_without_max_tokens_sends_production_s(tmp_path: Path) -> None:
    assert _sent_max_tokens(tmp_path, _llm_arm()) == [MEMORY_EXTRACT_MAX_TOKENS]


def test_an_unset_max_tokens_leaves_the_fingerprint_unchanged() -> None:
    """An arm file written before the field keeps its resume."""
    arm = _llm_arm()
    assert "max_tokens" not in arm.fingerprint_fields()
    assert _llm_arm(max_tokens=4000).fingerprint() != arm.fingerprint()


@pytest.mark.parametrize("value", [0, -1, "4000", True, 1.5])
def test_max_tokens_must_be_a_positive_integer(value: Any) -> None:
    with pytest.raises(ValueError, match="max_tokens"):
        _llm_arm(max_tokens=value)
