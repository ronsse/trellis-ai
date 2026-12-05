"""The tag-agreement stage, with fake LLM clients only: no network, no key.

Every sample row below is invented for these tests.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from trellis.llm.types import LLMResponse, TokenUsage
from trellis_workers.enrichment.service import ENRICHMENT_SYSTEM_PROMPT
from trellis_workers.model_eval import EvalConfigError
from trellis_workers.model_eval import tags as tv
from trellis_workers.model_eval.files import read_jsonl
from trellis_workers.model_eval.tags import (
    DeterministicTagArm,
    ExpectedTags,
    LLMTagArm,
    facet_metrics,
    run_eval,
)

_KEYWORDS = {"gardening": ["tomato", "compost"]}

#: Three rows the deterministic pipeline answers in known ways (probed against
#: ``build_ingestion_pipeline`` with ``_KEYWORDS``): a keyword hit, a code file
#: and a sentence no deterministic classifier tags.
_DET_ROWS: list[dict[str, Any]] = [
    {
        "id": "r1",
        "text": "The tomato bed needs more compost before spring.",
        "expected": {"domain": "gardening", "signal_quality": "low"},
        "sensitivity": "public",
    },
    {
        "id": "r2",
        "text": "def add(a, b):\n    return a + b\n",
        "expected": {"content_type": "code", "scope": "project"},
        "metadata": {"file_path": "src/example.py"},
    },
    {
        "id": "r3",
        "text": "Decided to use a queue for the import job because of retries.",
        "expected": {"content_type": "decision", "domain": []},
        "sensitivity": "restricted",
    },
]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def _det_arm(**fields: Any) -> DeterministicTagArm:
    return DeterministicTagArm(
        **{"name": "det", "kind": "deterministic", "domain_keywords": _KEYWORDS}
        | fields
    )


def _llm_arm(**fields: Any) -> LLMTagArm:
    return LLMTagArm(
        **{
            "name": "llm-a",
            "kind": "llm",
            "model": "fake-model",
            "base_url": "http://127.0.0.1:9/v1",
            "api_key_env": "FAKE_TAG_EVAL_KEY",
        }
        | fields
    )


def _reply(tags: list[str], cls: str | None = "reference") -> str:
    return json.dumps({"tags": tags, "class": cls, "summary": "s", "importance": 0.4})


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
        self._reply = reply or (lambda _prompt: _reply(["Gardening"]))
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


def _builder(calls: list[list[Any]], **fake: Any) -> Callable[[LLMTagArm], FakeLLM]:
    def build(arm: LLMTagArm) -> FakeLLM:
        del arm
        return FakeLLM(calls, **fake)

    return build


# --- scoring -----------------------------------------------------------------


def test_facet_metrics_on_a_hand_computed_case() -> None:
    pairs = [
        # domain {a,b} vs {a}: exact 0, precision 1/1, recall 1/2.
        (
            ExpectedTags(domain=["a", "b"], content_type="code"),
            {"domain": ["a"], "content_type": "code", "scope": None},
        ),
        # domain {a} vs {a, c}: exact 0, precision 1/2, recall 1/1.
        # content_type answered wrong; scope right.
        (
            ExpectedTags(domain=["a"], content_type="decision", scope="project"),
            {"domain": ["a", "c"], "content_type": "pattern", "scope": "project"},
        ),
        # domain [] vs []: exact 1, no precision row, no recall row.
        # content_type left blank: counts as wrong, not answered.
        (
            ExpectedTags(domain=[], content_type="code"),
            {"domain": [], "content_type": None},
        ),
        # domain not expected: not scored, whatever was predicted.
        (ExpectedTags(scope="org"), {"domain": ["z"], "scope": "universal"}),
    ]
    block = facet_metrics(pairs)

    ct = block["content_type"]
    assert (ct["expected"], ct["answered"]) == (3, 2)
    assert ct["coverage"] == pytest.approx(2 / 3, abs=1e-4)
    assert ct["accuracy"]["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert ct["accuracy"]["rows"] == 3
    assert ct["accuracy_when_answered"] == 0.5

    scope = block["scope"]
    assert (scope["expected"], scope["answered"]) == (2, 2)
    assert scope["accuracy"]["mean"] == 0.5

    assert block["signal_quality"]["expected"] == 0
    assert block["signal_quality"]["accuracy"]["mean"] is None
    assert block["signal_quality"]["accuracy"]["ci95"] is None

    domain = block["domain"]
    assert (domain["expected"], domain["answered"]) == (3, 2)
    assert domain["exact_set"]["mean"] == pytest.approx(1 / 3, abs=1e-4)
    assert domain["precision"]["mean"] == 0.75
    assert domain["precision"]["rows"] == 2
    assert domain["recall"]["mean"] == 0.75
    assert domain["recall"]["rows"] == 2


def test_domain_values_compare_after_the_parsers_normalisation() -> None:
    block = facet_metrics(
        [(ExpectedTags(domain="Data Platform"), {"domain": ["data-platform"]})]
    )
    assert block["domain"]["exact_set"]["mean"] == 1.0


def test_an_expected_block_must_name_a_facet() -> None:
    with pytest.raises(ValueError, match="expected names no facet"):
        ExpectedTags()


# --- the deterministic arm ---------------------------------------------------


def test_the_deterministic_arm_scores_the_ingestion_pipeline(tmp_path: Path) -> None:
    sample = _write_jsonl(tmp_path / "sample.jsonl", _DET_ROWS)
    report = run_eval(
        sample,
        [_det_arm()],
        tmp_path / "out",
        build_client=lambda arm: pytest.fail("the deterministic arm built a client"),
    )
    arm = report["arms"]["det"]
    assert arm["kind"] == "deterministic"
    assert arm["outcomes"] == {"empty": 1, "ok": 2}
    assert arm["rows_scored"] == 3
    assert arm["estimated_cost_usd"] == 0.0
    facets = arm["facets"]
    # r1 gardening = gardening; r3 [] = [] (nothing tagged): two exact sets.
    assert facets["domain"]["exact_set"]["mean"] == 1.0
    assert facets["domain"]["recall"]["rows"] == 1
    # r2 code = code; r3 decision left blank.
    assert facets["content_type"]["accuracy"]["mean"] == 0.5
    assert facets["content_type"]["coverage"] == 0.5
    # r1 low = low, before any default fills signal_quality.
    assert facets["signal_quality"]["accuracy"]["mean"] == 1.0
    # No deterministic classifier assigns scope.
    assert facets["scope"]["coverage"] == 0.0
    # The deterministic arm sees every row, restricted and unlabelled included.
    assert report["sample"] == {
        "rows": 3,
        "unlabelled": 1,
        "expected": {
            "domain": 2,
            "content_type": 2,
            "scope": 1,
            "signal_quality": 1,
        },
    }
    calls = read_jsonl(tmp_path / "out/calls.jsonl")
    by_id = {row["case_id"]: row for row in calls}
    assert by_id["r2"]["predicted"]["content_type"] == "code"
    assert by_id["r3"]["outcome"] == "empty"
    assert json.loads((tmp_path / "out/summary-det.json").read_text())["kind"] == (
        "deterministic"
    )


# --- llm arms: the production tagger, egress, failures -----------------------


def test_an_llm_arm_runs_the_production_prompt_and_scores_domain_only(
    tmp_path: Path,
) -> None:
    rows = [
        {
            "id": "p1",
            "text": "A note about compost.",
            "expected": {"domain": ["gardening"], "content_type": "pattern"},
            "sensitivity": "public",
            "metadata": {"title": "Invented title"},
        }
    ]
    calls: list[list[Any]] = []
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", rows),
        [_llm_arm(input_usd_per_mtok=1.0, output_usd_per_mtok=2.0)],
        tmp_path / "out",
        build_client=_builder(calls, reply=lambda _p: _reply(["Gardening", "soil"])),
    )
    assert len(calls) == 1
    system, user = calls[0]
    assert system.content.startswith(ENRICHMENT_SYSTEM_PROMPT.split("{", 1)[0])
    assert "Title: Invented title" in user.content
    assert "A note about compost." in user.content

    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"ok": 1}
    assert arm["model"] == "fake-model"
    assert arm["prompt_tokens"] == 100
    assert arm["completion_tokens"] == 20
    assert arm["estimated_cost_usd"] == pytest.approx(
        (100 * 1.0 + 20 * 2.0) / 1_000_000
    )
    domain = arm["facets"]["domain"]
    assert domain["precision"]["mean"] == 0.5
    assert domain["recall"]["mean"] == 1.0
    assert domain["exact_set"]["mean"] == 0.0
    # The classifier never maps the reply to content_type.
    assert arm["facets"]["content_type"]["coverage"] == 0.0
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["predicted"]["domain"] == ["gardening", "soil"]
    assert row["document_form"] == "reference"


_EGRESS_ROWS: list[dict[str, Any]] = [
    {"id": "e1", "text": "Public text.", "expected": {"domain": "a"},
     "sensitivity": "public"},
    {"id": "e2", "text": "Internal text.", "expected": {"domain": "a"},
     "sensitivity": "internal"},
    {"id": "e3", "text": "Restricted text.", "expected": {"domain": "a"},
     "sensitivity": "restricted"},
    {"id": "e4", "text": "Unlabelled text.", "expected": {"domain": "a"}},
]  # fmt: skip


def test_a_hosted_arm_is_sent_only_rows_its_route_admits(tmp_path: Path) -> None:
    calls: list[list[Any]] = []
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
        [_llm_arm(name="hosted"), _llm_arm(name="onbox", local=True), _det_arm()],
        tmp_path / "out",
        build_client=_builder(calls, reply=lambda _p: _reply(["a"])),
    )
    sent = [messages[-1].content for messages in calls]
    # Hosted: public and internal only. Local: all four.
    assert sum("Public text." in text for text in sent) == 2
    assert sum("Internal text." in text for text in sent) == 2
    assert sum("Restricted text." in text for text in sent) == 1
    assert sum("Unlabelled text." in text for text in sent) == 1
    hosted = report["arms"]["hosted"]
    assert hosted["outcomes"] == {"ok": 2, "withheld": 2}
    assert hosted["rows_scored"] == 2
    assert hosted["facets"]["domain"]["exact_set"]["rows"] == 2
    assert report["arms"]["onbox"]["outcomes"] == {"ok": 4}
    withheld = [
        row
        for row in read_jsonl(tmp_path / "out/calls.jsonl")
        if row["outcome"] == "withheld"
    ]
    assert {row["case_id"] for row in withheld} == {"e3", "e4"}
    assert {row["egress_reason"] for row in withheld} == {"label_above_route"}
    assert all("predicted" not in row for row in withheld)


def test_arms_are_compared_on_the_rows_every_arm_scored(tmp_path: Path) -> None:
    def reply(prompt: str) -> str:
        return _reply(["a"]) if "Public" in prompt else "not json at all"

    calls: list[list[Any]] = []
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS),
        [_llm_arm(name="hosted"), _det_arm()],
        tmp_path / "out",
        build_client=_builder(calls, reply=reply),
    )
    # e1 scored by both; e2 failed (unparseable) on hosted; e3, e4 withheld.
    assert report["common_rows"] == 1
    hosted = report["arms"]["hosted"]
    assert hosted["outcomes"] == {"failed": 1, "ok": 1, "withheld": 2}
    assert hosted["parse_failures"] == 1
    assert hosted["failure_kinds"] == {"parse_error": 1}
    assert hosted["facets"]["domain"]["exact_set"]["mean"] == 1.0
    det = report["arms"]["det"]
    assert det["rows_scored"] == 4
    assert det["facets"]["domain"]["expected"] == 4
    assert det["common"]["rows"] == 1
    assert det["common"]["facets"]["domain"]["expected"] == 1
    assert hosted["common"]["facets"]["domain"]["exact_set"]["mean"] == 1.0
    # The deterministic arm tags nothing here: its common figure is its own.
    assert det["common"]["facets"]["domain"]["exact_set"]["mean"] == 0.0


def test_an_empty_common_set_reports_no_figure(tmp_path: Path) -> None:
    rows = [r for r in _EGRESS_ROWS if r["id"] in {"e3", "e4"}]
    report = run_eval(
        _write_jsonl(tmp_path / "s.jsonl", rows),
        [_llm_arm(name="hosted"), _det_arm()],
        tmp_path / "out",
        build_client=_builder([]),
    )
    assert report["common_rows"] == 0
    common = report["arms"]["det"]["common"]["facets"]["domain"]
    assert common["exact_set"]["mean"] is None
    assert common["coverage"] is None


def test_a_failing_call_is_a_named_outcome_that_never_prints_its_message(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    secret = "sk-fake-sentinel-in-a-provider-message"  # noqa: S105 - invented
    rows = [r for r in _EGRESS_ROWS if r["id"] == "e1"]
    with capture_logs() as logs:
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_llm_arm()],
            tmp_path / "out",
            build_client=_builder(
                [], raise_exc=ConnectionError(f"refused at https://{secret}@host")
            ),
        )
    arm = report["arms"]["llm-a"]
    assert arm["outcomes"] == {"failed": 1}
    assert arm["failure_kinds"] == {"model_error": 1}
    assert arm["parse_failures"] == 0
    row = read_jsonl(tmp_path / "out/calls.jsonl")[0]
    assert row["error"] == "ConnectionError"
    captured = capsys.readouterr()
    on_disk = (tmp_path / "out/calls.jsonl").read_text()
    for text in (captured.out, captured.err, on_disk, json.dumps(report), repr(logs)):
        assert secret not in text


def test_a_slow_call_times_out_as_a_failed_row(tmp_path: Path) -> None:
    import asyncio

    class Slow(FakeLLM):
        async def generate(self, *, messages: list[Any], **_: Any) -> LLMResponse:
            await asyncio.sleep(5)
            return await super().generate(messages=messages)

    rows = [r for r in _EGRESS_ROWS if r["id"] == "e1"]
    with capture_logs():
        report = run_eval(
            _write_jsonl(tmp_path / "s.jsonl", rows),
            [_llm_arm()],
            tmp_path / "out",
            timeout=0.05,
            build_client=lambda arm: Slow([]),
        )
    assert report["arms"]["llm-a"]["outcomes"] == {"failed": 1}
    assert read_jsonl(tmp_path / "out/calls.jsonl")[0]["error"] == "TimeoutError"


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
    # A price or concurrency change is not a different arm.
    run_eval(
        sample,
        [_llm_arm(input_usd_per_mtok=3.0, concurrency=2)],
        out,
        build_client=_builder(calls),
    )
    # A different key variable is not a different arm either.
    run_eval(
        sample,
        [_llm_arm(api_key_env="OTHER_FAKE_KEY")],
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

    det_out = tmp_path / "det-out"
    run_eval(sample, [_det_arm()], det_out)
    with pytest.raises(EvalConfigError, match="different config"):
        run_eval(sample, [_det_arm(domain_keywords={"other": ["x"]})], det_out)

    _write_jsonl(sample, _EGRESS_ROWS[:3])
    with pytest.raises(EvalConfigError, match="sample_sha256"):
        run_eval(sample, [_llm_arm()], out, build_client=_builder(calls))
    assert len(calls) == 2


# --- inputs ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ({"id": "x", "text": "t", "expected": {}}, "expected names no facet"),
        ({"id": "x", "text": "t", "expected": {"scope": "galaxy"}}, "expected.scope"),
        (
            {"id": "x", "text": "t", "expected": {"scope": "org"}, "extra": 1},
            "<key>: Extra",
        ),
        ({"id": "x", "text": "", "expected": {"scope": "org"}}, "text"),
    ],
)
def test_a_bad_sample_row_is_refused_by_line_without_its_text(
    tmp_path: Path, row: dict[str, Any], problem: str
) -> None:
    good = {"id": "ok", "text": "private words", "expected": {"scope": "org"}}
    sample = _write_jsonl(tmp_path / "s.jsonl", [good, row])
    with pytest.raises(EvalConfigError, match="line 2") as caught:
        tv.load_sample(sample)
    assert problem in str(caught.value)
    assert "galaxy" not in str(caught.value)


def test_a_duplicate_sample_id_is_refused(tmp_path: Path) -> None:
    row = {"id": "same", "text": "t", "expected": {"scope": "org"}}
    with pytest.raises(EvalConfigError, match="line 2: duplicate id"):
        tv.load_sample(_write_jsonl(tmp_path / "s.jsonl", [row, row]))


def test_a_local_declaration_on_the_hosted_default_is_refused() -> None:
    with pytest.raises(EvalConfigError, match=r"arm .llm-a.*not usable"):
        tv.arm_route_is_local(_llm_arm(base_url=None, local=True))
    assert tv.arm_route_is_local(_llm_arm(local=True)) is True
    assert tv.arm_route_is_local(_llm_arm()) is False


_SENTINEL = "sk-fake-sentinel-7f3a9c"


@pytest.mark.parametrize(
    "arm_fields",
    [
        {"api_key": _SENTINEL},
        {"api_key_env": _SENTINEL},
        {"base_url": _SENTINEL, "model": ""},
        {"model": _SENTINEL, "kind": "llm", "local": "yes"},
        {"domain_keywords": {"a": _SENTINEL}, "kind": "deterministic"},
        {"api_key": _SENTINEL, "kind": "neither"},
        {"kind": _SENTINEL},
    ],
    ids=[
        "extra-field",
        "key-as-variable",
        "key-in-url-beside-an-error",
        "key-as-model-beside-an-error",
        "key-in-keywords",
        "unknown-kind",
        "key-as-kind",
    ],
)
def test_an_arm_file_error_never_prints_a_key(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arm_fields: dict[str, Any],
) -> None:
    # Sentinel fields first: pydantic cuts a long input's repr, so a later
    # value could escape this check by truncation alone.
    arm = {**arm_fields, **_llm_arm().model_dump(mode="json")}
    arm.update(arm_fields)
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [arm]}))
    with pytest.raises(EvalConfigError) as caught:
        tv.load_arms(arms)
    assert _SENTINEL not in str(caught.value)
    assert "arms.0" in str(caught.value)
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    with capture_logs():
        code = tv.eval_tags_main(
            [
                "--sample",
                str(sample),
                "--arms",
                str(arms),
                "--output",
                str(tmp_path / "out"),
            ]
        )
    captured = capsys.readouterr()
    assert code == 1
    assert json.loads(captured.out)["status"] == "error"
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err


def _det_arm_with(**fields: Any) -> dict[str, Any]:
    return {"name": "a", "kind": "deterministic", **fields}


@pytest.mark.parametrize(
    "arm_file",
    [
        {"arms": [_det_arm_with(domain_keywords={_SENTINEL: "not-a-list"})]},
        {"arms": [_det_arm_with(domain_keywords={_SENTINEL: ["ok", {}]})]},
        {"arms": [_det_arm_with(**{_SENTINEL: 1})]},
        {"arms": [_det_arm_with()], _SENTINEL: 1},
    ],
    ids=[
        "key-as-keywords-key-bad-value",
        "key-as-keywords-key-bad-item",
        "key-as-unknown-arm-field",
        "key-as-unknown-top-level-key",
    ],
)
@pytest.mark.parametrize("output_format", ["json", "text"])
def test_an_arm_file_error_never_prints_a_key_typed_as_a_name(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    arm_file: dict[str, Any],
    output_format: str,
) -> None:
    # pydantic's ``loc`` carries a dict key or an unknown field name as typed,
    # so the position is printed with that segment replaced, never as typed.
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps(arm_file))
    with pytest.raises(EvalConfigError, match="<key>") as caught:
        tv.load_arms(arms)
    assert _SENTINEL not in str(caught.value)
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    argv = ["--sample", str(sample), "--arms", str(arms)]
    with capture_logs() as logs:
        code = tv.eval_tags_main(
            [*argv, "--output", str(tmp_path / "out"), "--format", output_format]
        )
    captured = capsys.readouterr()
    assert code == 1
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert _SENTINEL not in payload["error"]
    assert _SENTINEL not in captured.out
    assert _SENTINEL not in captured.err
    assert _SENTINEL not in repr(logs)


def test_a_sample_row_error_never_prints_a_key_typed_as_a_name(
    tmp_path: Path,
) -> None:
    sample = _write_jsonl(
        tmp_path / "s.jsonl",
        [{"id": "r1", "text": "t", "expected": {"scope": "project", _SENTINEL: 1}}],
    )
    with pytest.raises(EvalConfigError, match=r"expected\.<key>") as caught:
        tv.load_sample(sample)
    assert _SENTINEL not in str(caught.value)


def test_a_yaml_error_beside_a_key_never_prints_it(tmp_path: Path) -> None:
    arms = tmp_path / "arms.yaml"
    arms.write_text(
        f"arms:\n  - name: a\n    kind: llm\n    api_key: {_SENTINEL}\n   bad: [\n"
    )
    with pytest.raises(EvalConfigError, match="YAML error at line") as caught:
        tv.load_arms(arms)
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
    arms.write_text(
        json.dumps(
            {"arms": [_llm_arm(api_key_env=_NAME_SHAPED_KEY).model_dump(mode="json")]}
        )
    )
    sample = _write_jsonl(tmp_path / "s.jsonl", _EGRESS_ROWS[:1])
    with capture_logs() as logs:
        code = tv.eval_tags_main(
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
    captured = capsys.readouterr()
    assert code == 1
    assert "named by api_key_env of arm 'llm-a' set?" in captured.err
    if output_format == "json":
        payload = json.loads(captured.out)
        assert payload["status"] == "error"
        assert _NAME_SHAPED_KEY not in json.dumps(payload)
    # The registry's debug event names the variable, so the build is refused
    # before the registry runs.
    for text in (captured.out, captured.err, repr(logs)):
        assert _NAME_SHAPED_KEY not in text
    assert _NAME_SHAPED_KEY not in captured.err


def test_local_must_be_a_real_boolean(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(
        json.dumps({"arms": [{**_llm_arm().model_dump(), "local": "true"}]})
    )
    with pytest.raises(EvalConfigError, match="local"):
        tv.load_arms(arms)
    yaml_arms = tmp_path / "arms.yaml"
    yaml_arms.write_text(
        "arms:\n"
        "  - name: a\n    kind: llm\n    model: m\n    api_key_env: K\n"
        "    local: true\n"
        "  - name: d\n    kind: deterministic\n"
    )
    loaded = tv.load_arms(yaml_arms)
    assert isinstance(loaded[0], LLMTagArm)
    assert loaded[0].local is True
    assert isinstance(loaded[1], DeterministicTagArm)


def test_arm_names_must_be_unique(tmp_path: Path) -> None:
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [{"name": "d", "kind": "deterministic"}] * 2}))
    with pytest.raises(EvalConfigError, match="unique"):
        tv.load_arms(arms)


# --- command line ------------------------------------------------------------


@pytest.mark.parametrize("output_format", ["json", "text"])
def test_the_command_exits_the_same_whatever_the_format(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    output_format: str,
) -> None:
    sample = _write_jsonl(tmp_path / "s.jsonl", _DET_ROWS)
    arms = tmp_path / "arms.json"
    arms.write_text(json.dumps({"arms": [_det_arm().model_dump(mode="json")]}))
    argv = ["--sample", str(sample), "--arms", str(arms), "--format", output_format]
    with capture_logs():
        ok = tv.eval_tags_main([*argv, "--output", str(tmp_path / "out")])
    out = capsys.readouterr().out
    assert ok == 0
    if output_format == "json":
        payload = json.loads(out)
        assert payload["status"] == "ok"
        assert payload["arms"]["det"]["rows_scored"] == 3
    else:
        assert "det (deterministic): empty=1 ok=2" in out
        assert "common rows (scored by every arm): 3" in out

    (tmp_path / "repo/.git").mkdir(parents=True)
    with capture_logs():
        refused = tv.eval_tags_main([*argv, "--output", str(tmp_path / "repo/o")])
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
    monkeypatch.setattr(entry, "eval_tags_main", lambda argv: seen.append(argv) or 0)
    assert entry.main(["eval-tags", "--sample", "x"]) == 0
    assert seen == [["--sample", "x"]]
