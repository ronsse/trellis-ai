"""The ``ignored`` verdict as a third, report-only count in the yield reports.

Pack feedback names a served item helpful, unhelpful or ignored
(``ignored_item_ids``). ``trellis analyze value``, ``memory-yield`` and
``unanswered-intents`` counted only the first two. These tests pin that

* each report now carries ignored as its own count, hand-counted on
  :mod:`tests.unit.analyze.yield_ignored_seed`;
* every field the reports had before is unchanged: the same seed, stripped of
  the new keys, equals the goldens captured on the commit before the change;
* each report resolves an id named more than one way with the rule it
  already used for helpful against unhelpful;
* a row from before the field existed reads as zero ignored and is not
  dropped, and the reports say how many rows carried the field;
* nothing that acts on feedback can read the new counts.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from tests.ast_rules import assert_hand_read_floor, iter_modules
from tests.cli_output import plain
from tests.structlog_isolation import IsolatedCliRunner
from tests.unit.analyze import yield_ignored_seed as seed_set
from trellis.stores.registry import StoreRegistry
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

_GOLDENS = Path(__file__).parent / "yield_reports_pre_ignored"

#: Every key this change adds, per report, at any depth.
NEW_VALUE_KEYS = frozenset(
    {
        "ignored_tokens",
        "ignored_token_fraction",
        "useful_token_fraction_judged_with_ignored",
        "feedback_rows_with_ignored_field",
        "pack_targeted_ignored_only",
        "ignored_servings",
        "ignored_per_serving",
        "ignored_items",
    }
)
NEW_YIELD_KEYS = frozenset(
    {
        "graded_ignored",
        "ignored_servings",
        "tokens_ignored",
        "served_ungraded_ignored",
        "feedback_with_ignored_field",
        "ignored_stray_citations",
    }
)
NEW_UNANSWERED_KEYS = frozenset(
    {
        "unanswered_named_ignored",
        "unanswered_not_named_ignored",
        "feedback_with_ignored_field",
    }
)
#: The judged-outcomes keys (#1441). Two are shared with the reports above.
NEW_JUDGED_KEYS = frozenset(
    {
        "named_ignored",
        "graded_uncited_ignored",
        "served_ungraded_ignored",
        "feedback_rows_with_ignored_field",
        "pack_targeted_ignored_only",
        "ignored_stray_citations",
    }
)
#: Value-report keys added after the goldens were captured, by later changes
#: that are not about the ignored verdict; stripped beside it.
LATER_VALUE_KEYS = frozenset({"graph_seed_namespaces_fallback_packs"})
_NEW_BY_REPORT = {
    "value": NEW_VALUE_KEYS | LATER_VALUE_KEYS,
    "memory_yield": NEW_YIELD_KEYS,
    "unanswered_intent": NEW_UNANSWERED_KEYS,
    "unanswered_domain": NEW_UNANSWERED_KEYS,
    "unanswered_family": NEW_UNANSWERED_KEYS,
}


@pytest.fixture
def registry(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    _reset_registry()
    return StoreRegistry(stores_dir=stores_dir)


@pytest.fixture
def seeded(registry: StoreRegistry) -> dict[str, Any]:
    seed_set.seed(registry)
    return seed_set.reports(registry)


def _keys(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, dict):
        for key, inner in value.items():
            found.add(key)
            found |= _keys(inner)
    elif isinstance(value, list):
        for inner in value:
            found |= _keys(inner)
    return found


# ---------------------------------------------------------------------------
# Differential: every pre-existing field is what main produced
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(_NEW_BY_REPORT))
def test_pre_existing_fields_equal_the_pre_change_golden(
    seeded: dict[str, Any], name: str
) -> None:
    golden = (_GOLDENS / f"{name}.json").read_text(encoding="utf-8").strip()
    new_keys = _NEW_BY_REPORT[name]
    assert seed_set.canonical(seeded[name], new_keys) == golden
    # The keys added are exactly the declared ones, so nothing renamed an old
    # key and slipped past the strip.
    before = _keys(json.loads(golden))
    after = _keys(seed_set.strip(seeded[name]))
    assert after - before == set(new_keys)
    assert before <= after


# ---------------------------------------------------------------------------
# analyze value: hand counts and precedence (helpful > unhelpful > ignored)
# ---------------------------------------------------------------------------


def test_value_counts_ignored_tokens_inside_the_unjudged_bucket(
    seeded: dict[str, Any],
) -> None:
    value = seeded["value"]
    # p0 c+trace 80, p1 b+chunk 70 (a is helpful), p2 c 30 (a is unhelpful),
    # p4 c+d 70, p11 b+c 50; p5 is ignored-only, so not attributed.
    assert value["ignored_tokens"] == 300
    assert value["ignored_tokens"] <= value["unjudged_tokens"] == 760
    assert value["ignored_token_fraction"] == round(300 / 900, 4)
    assert value["useful_token_fraction_judged_with_ignored"] == round(
        80 / (140 + 300), 4
    )
    # The old conditional keeps its own denominator.
    assert value["useful_token_fraction_judged"] == round(80 / 140, 4)
    assert value["pack_targeted_ignored_only"] == 1
    # p0 p1 p2(row 2) p4 p5 p6(empty list) p10 p11 and the pack-less row; the
    # held-out p8 is dropped and p2 row 1 / p3 / p7 carry no field.
    assert value["feedback_rows_with_ignored_field"] == 9


def test_value_axes_and_tiers_sum_to_the_headline(seeded: dict[str, Any]) -> None:
    value = seeded["value"]
    for axis in ("by_strategy", "by_item_type", "by_item_namespace"):
        assert sum(c["ignored_tokens"] for c in value[axis]) == 300, axis
        for cell in value[axis]:
            assert cell["ignored_tokens"] <= cell["unjudged_tokens"]
    assert sum(c["ignored_tokens"] for c in value["by_intent_family"]) == 300
    assert sum(c["ignored_tokens"] for c in value["by_tier"]) == 300
    # Servings: p0 2, p1 2, p2 1, p4 2, p11 2.
    assert sum(c["ignored_items"] for c in value["by_tier"]) == 9
    assert sum(c["ignored_servings"] for c in value["by_graph_selection"]) == 9
    for cell in value["by_graph_selection"]:
        assert cell["ignored_servings"] <= cell["unjudged_servings"]


def _value_report(registry: StoreRegistry) -> Any:
    from trellis.retrieve.pack_value import summarize_pack_value

    return summarize_pack_value(registry.operational.event_log, days=30)


def _five_plain_packs(registry: StoreRegistry) -> None:
    for index in range(5):
        seed_set._pack(registry, f"q{index}", [f"q{index}_x"], intent="i")
        seed_set._feedback(registry, f"q{index}", rating=1.0, helpful=(f"q{index}_x",))


def test_value_precedence_within_one_row_and_across_rows(
    registry: StoreRegistry,
) -> None:
    _five_plain_packs(registry)
    seed_set._pack(registry, "m", ["m_a", "m_b", "m_c"], intent="i")
    # One row names m_a helpful and ignored: helpful wins.
    seed_set._feedback(registry, "m", rating=0.5, helpful=("m_a",), ignored=("m_a",))
    # A later row names m_b unhelpful, an earlier one ignored: unhelpful wins.
    seed_set._feedback(registry, "m", rating=0.5, ignored=("m_b", "m_c"))
    seed_set._feedback(registry, "m", rating=0.5, unhelpful=("m_b",))
    report = _value_report(registry)
    # Only m_c (rank 2, 30 tokens) is left as ignored.
    assert report.ignored_tokens == 30
    assert report.helpful_tokens == 5 * 10 + 10
    assert report.unhelpful_tokens == 20


def test_value_legacy_rows_read_as_zero_ignored_and_are_kept(
    registry: StoreRegistry,
) -> None:
    _five_plain_packs(registry)
    report = _value_report(registry)
    assert report.attributed_packs == 5
    assert report.ignored_tokens == 0
    assert report.feedback_rows_with_ignored_field == 0
    assert report.useful_token_fraction_judged_with_ignored == 1.0


def _graph_cell_packs(registry: StoreRegistry) -> None:
    """Five attributed packs; rank 2 of each is an unstamped graph serving.

    Two of the five graph servings are named ignored, so the graph cell is
    not thin (five attributed packs) and its ``ignored_per_serving`` is 0.4.
    """
    for index in range(5):
        pack = f"g{index}"
        items = [f"{pack}_a", f"{pack}_b", f"{pack}_c"]
        seed_set._pack(registry, pack, items, intent="i")
        ignored = (f"{pack}_c",) if index < 2 else ()
        seed_set._feedback(
            registry, pack, rating=1.0, helpful=(f"{pack}_a",), ignored=ignored
        )


def test_value_non_thin_graph_cell_reports_ignored_per_serving(
    registry: StoreRegistry,
) -> None:
    from trellis.retrieve.pack_value import GRAPH_SELECTION_UNSTAMPED

    _graph_cell_packs(registry)
    report = _value_report(registry)
    cell = next(
        c for c in report.by_graph_selection if c.key == GRAPH_SELECTION_UNSTAMPED
    )
    assert not cell.suppressed
    assert (cell.attributed_packs, cell.servings) == (5, 5)
    assert (cell.unjudged_servings, cell.ignored_servings) == (5, 2)
    assert cell.ignored_per_serving == pytest.approx(0.4)


def test_text_graph_table_prints_the_ignored_count(
    registry: StoreRegistry, cli_runner: IsolatedCliRunner
) -> None:
    from trellis.retrieve.pack_value import GRAPH_SELECTION_UNSTAMPED

    _graph_cell_packs(registry)
    # Wide enough that no header or bucket name wraps or is ellipsised.
    result = cli_runner.invoke(
        app, ["analyze", "value", "--no-meta-trace"], env={"COLUMNS": "250"}
    )
    assert result.exit_code == 0, result.output
    lines = plain(result.output).splitlines()
    header = next(line for line in lines if "of which ignored" in line)
    columns = [c.strip() for c in header.split("\u2503")]
    row = next(line for line in lines if GRAPH_SELECTION_UNSTAMPED in line)
    cells = [c.strip() for c in row.split("\u2502")]
    assert len(cells) == len(columns), (header, row)
    named = dict(zip(columns, cells, strict=True))
    assert named["no verdict"] == "5"
    assert named["of which ignored"] == "2"


# ---------------------------------------------------------------------------
# analyze memory-yield: each claim counts on its own, as helpful/unhelpful do
# ---------------------------------------------------------------------------


def test_memory_yield_counts_ignored_servings_independently(
    seeded: dict[str, Any],
) -> None:
    totals = seeded["memory_yield"]["totals"]
    # Ignored servings, by pack: one in p0, three in p1 (p1_a as a row and
    # as its chunk, plus p1_b), two each in p2, p4, p5 and p11. The trace
    # serving goes to the trace block.
    assert totals["ignored_servings"] == 12
    assert totals["graded_ignored"] == 11
    # p1_a is also helpful and p2_a also unhelpful, so not "ungraded".
    assert totals["served_ungraded_ignored"] == 9
    assert totals["served_ungraded_ignored"] <= totals["served_ungraded"]
    assert totals["tokens_ignored"] == 300
    assert sum(p["ignored_servings"] for p in seeded["memory_yield"]["paths"]) == 12
    limits = seeded["memory_yield"]["limits"]
    assert limits["feedback_with_ignored_field"] == 9
    assert limits["ignored_stray_citations"] == 1  # p10's unserved id
    traces = seeded["memory_yield"]["traces"]["totals"]
    assert traces["ignored_servings"] == 1
    assert traces["graded_ignored"] == 1
    assert traces["served_ungraded_ignored"] == 1
    capture = seeded["memory_yield"]["capture_breakdown"]
    capture_row = next(
        p for p in seeded["memory_yield"]["paths"] if p["path"] == capture["path"]
    )
    assert capture["totals"]["ignored_servings"] == capture_row["ignored_servings"]
    assert (
        sum(r["ignored_servings"] for r in capture["by_session_kind"])
        == capture_row["ignored_servings"]
    )
    assert (
        sum(c["ignored_servings"] for c in capture["cross"])
        == capture_row["ignored_servings"]
    )


def test_memory_yield_helpful_and_ignored_on_one_id_count_in_both(
    registry: StoreRegistry,
) -> None:
    from trellis.analyze.memory_yield import summarize_memory_yield

    seed_set._put_doc(registry, "k_a", 0)
    seed_set._pack(registry, "k", ["k_a"], intent="i")
    seed_set._feedback(registry, "k", rating=0.5, helpful=("k_a",), ignored=("k_a",))
    report = summarize_memory_yield(
        registry.knowledge.document_store, registry.operational.event_log, days=30
    )
    assert report.totals.graded_helpful == 1
    assert report.totals.graded_ignored == 1
    assert report.totals.served_ungraded_ignored == 0
    assert report.totals.mixed == 0  # mixed stays helpful-and-unhelpful


def test_memory_yield_legacy_rows_read_as_zero_ignored(
    registry: StoreRegistry,
) -> None:
    from trellis.analyze.memory_yield import summarize_memory_yield

    seed_set._put_doc(registry, "k_a", 0)
    seed_set._pack(registry, "k", ["k_a"], intent="i")
    seed_set._feedback(registry, "k", rating=0.0, unhelpful=("k_a",))
    report = summarize_memory_yield(
        registry.knowledge.document_store, registry.operational.event_log, days=30
    )
    assert report.totals.graded_unhelpful == 1
    assert report.totals.ignored_servings == 0
    assert report.limits.feedback_with_ignored_field == 0
    assert report.limits.feedback_events == 1


# ---------------------------------------------------------------------------
# analyze unanswered-intents: an independent split, union over rows
# ---------------------------------------------------------------------------


def test_unanswered_splits_by_named_ignored(seeded: dict[str, Any]) -> None:
    groups = {g["key"]: g for g in seeded["unanswered_intent"]["groups"]}
    a = groups[next(k for k in groups if "frobnicator" in k)]
    b = groups[next(k for k in groups if "teapot" in k)]
    # A: p1 p4 p5 named ignored, p3 not. B: p11 named; p7 none; p10's id
    # was never served, so it names nothing the pack answered with.
    assert (a["unanswered_named_ignored"], a["unanswered_not_named_ignored"]) == (3, 1)
    assert (b["unanswered_named_ignored"], b["unanswered_not_named_ignored"]) == (1, 2)
    for group in (a, b):
        assert (
            group["unanswered_named_ignored"] + group["unanswered_not_named_ignored"]
            == group["unanswered"] - group["unanswered_empty"]
        )
    assert seeded["unanswered_intent"]["totals"]["unanswered_named_ignored"] == 4
    assert seeded["unanswered_intent"]["limits"]["feedback_with_ignored_field"] == 9


def test_unanswered_ignored_is_unioned_across_rows(registry: StoreRegistry) -> None:
    from trellis.analyze.unanswered_intents import (
        summarize_unanswered_intents,
    )

    seed_set._pack(registry, "u", ["u_a"], intent="i")
    # The ignored claim is on an earlier row; a later row decides the verdict
    # and names nothing. The claim is about the item and is not withdrawn.
    seed_set._feedback(registry, "u", rating=0.4, ignored=("u_a",))
    seed_set._feedback(registry, "u", rating=0.1)
    report = summarize_unanswered_intents(
        registry.operational.event_log, days=30, min_unanswered=0
    )
    (group,) = report.groups
    assert group.unanswered == 1
    assert group.unanswered_named_ignored == 1
    assert group.unanswered_named_unhelpful == 0


def test_unanswered_counts_ignored_ids_from_a_verdictless_row(
    registry: StoreRegistry,
) -> None:
    """A row with neither ``success`` nor ``rating`` still names ignored ids."""
    from trellis.analyze.unanswered_intents import summarize_unanswered_intents

    seed_set._pack(registry, "v", ["v_a"], intent="i")
    seed_set._feedback(registry, "v", rating=0.1)
    seed_set._feedback(registry, "v", ignored=("v_a",))  # no verdict
    report = summarize_unanswered_intents(
        registry.operational.event_log, days=30, min_unanswered=0
    )
    (group,) = report.groups
    assert report.limits.feedback_without_verdict == 1
    assert group.unanswered == 1
    assert group.unanswered_named_ignored == 1
    assert group.unanswered_not_named_ignored == 0


# ---------------------------------------------------------------------------
# The text output shows the new count
# ---------------------------------------------------------------------------


def test_text_output_prints_ignored_beside_unhelpful(
    registry: StoreRegistry, cli_runner: IsolatedCliRunner
) -> None:
    # ``cli_runner``, not a bare ``CliRunner()``: a CLI invocation outside
    # ``tests/unit/cli`` leaves its log level memoised in every structlog
    # proxy, and a later ``capture_logs`` test on the same worker sees nothing.
    seed_set.seed(registry)
    runner = cli_runner
    value = runner.invoke(app, ["analyze", "value", "--no-meta-trace"])
    assert value.exit_code == 0, value.output
    assert "ignored" in plain(value.output)
    yield_out = runner.invoke(app, ["analyze", "memory-yield", "--no-meta-trace"])
    assert yield_out.exit_code == 0, yield_out.output
    assert "ignored 11" in plain(yield_out.output)
    unanswered = runner.invoke(
        app, ["analyze", "unanswered-intents", "--min-unanswered", "1"]
    )
    assert unanswered.exit_code == 0, unanswered.output
    assert "named ignored 3" in plain(unanswered.output)


# ---------------------------------------------------------------------------
# Nothing that acts on feedback reads the new counts
# ---------------------------------------------------------------------------

_SRC = Path(__file__).resolve().parents[3] / "src"

#: The verdict field itself. Read today by the model, the row normaliser, the
#: JSONL writer and the MCP tool; this change adds the three reports.
_IGNORED_FIELD = frozenset({"ignored_item_ids"})
_MAY_NAME_FIELD = frozenset(
    {
        "trellis/feedback/models.py",
        "trellis/feedback/pack_rows.py",
        "trellis/feedback/recording.py",
        "trellis/mcp/tools/feedback.py",
        "trellis/retrieve/pack_value.py",
        "trellis/analyze/memory_yield.py",
        "trellis/analyze/unanswered_intents.py",
    }
)
#: The new report fields: only the readers and the CLI that prints them.
#: ``judged_outcomes.py`` joined in #1441, moved here from ``ACTUATORS``: it is
#: a report, read by the REST report route, the CLI and ``analyze trend``.
#: ``trend.py`` stays in ``ACTUATORS``, so this scan proves it copies none of
#: the new fields into its weekly rows. ``judged_outcomes`` reads the ids
#: through ``pack_value._collect_ignored``, so it never names
#: ``ignored_item_ids`` itself and that allowlist is unchanged; the reader's
#: own name is scanned instead (``_IGNORED_READER``).
_NEW_FIELDS = NEW_VALUE_KEYS | NEW_YIELD_KEYS | NEW_UNANSWERED_KEYS | NEW_JUDGED_KEYS
_MAY_NAME_NEW = frozenset(
    {
        "trellis/retrieve/pack_value.py",
        "trellis/analyze/memory_yield.py",
        "trellis/analyze/unanswered_intents.py",
        "trellis/learning/judged_outcomes.py",
        "trellis_cli/analyze.py",
    }
)
#: The private reader of the field, so importing it is no way around the scan.
_IGNORED_READER = frozenset({"_collect_ignored"})
_MAY_NAME_READER = frozenset(
    {"trellis/retrieve/pack_value.py", "trellis/learning/judged_outcomes.py"}
)
#: The modules that act on feedback, named so the proof is about them and not
#: only about an allowlist: demotion, noise tagging, promotion and precedent
#: gates, advisories, the feedback prior, replay and its scenario harness.
ACTUATORS = (
    "trellis/classify/demotion_gate.py",
    "trellis/classify/importance.py",
    "trellis/classify/feedback.py",
    "trellis/retrieve/effectiveness.py",
    "trellis/retrieve/advisory_generator.py",
    "trellis/retrieve/feedback_prior.py",
    "trellis/retrieve/pack_replay.py",
    "trellis/retrieve/pack_builder.py",
    "trellis/analyze/pack_scenario.py",
    "trellis/learning/pack_observations.py",
    "trellis/learning/evidence_gate.py",
    "trellis/learning/precedent_evidence_gate.py",
    "trellis/feedback/attribution.py",
    "trellis/analyze/trend.py",
)


def _references(tree: ast.AST, names: frozenset[str]) -> list[int]:
    """Lines where *tree* names one of *names*, however spelled."""
    lines: list[int] = []
    for node in ast.walk(tree):
        hit = (
            (isinstance(node, ast.Attribute) and node.attr in names)
            or (isinstance(node, ast.Name) and node.id in names)
            or (isinstance(node, ast.Constant) and node.value in names)
            or (isinstance(node, ast.keyword) and node.arg in names)
            or (isinstance(node, ast.arg) and node.arg in names)
            # ``from m import name as other`` hides every later use of the name.
            or (isinstance(node, ast.alias) and node.name.rpartition(".")[2] in names)
        )
        if hit:
            lines.append(getattr(node, "lineno", 0))
    return lines


def _hits(names: frozenset[str]) -> dict[str, list[int]]:
    found: dict[str, list[int]] = {}
    for path, tree in iter_modules(_SRC):
        lines = _references(tree, names)
        if lines:
            found[path.relative_to(_SRC).as_posix()] = lines
    return found


def test_actuators_exist_where_named() -> None:
    for module in ACTUATORS:
        assert (_SRC / module).is_file(), module


@pytest.mark.parametrize(
    ("names", "allowed"),
    [
        (_IGNORED_FIELD, _MAY_NAME_FIELD),
        (_NEW_FIELDS, _MAY_NAME_NEW),
        (_IGNORED_READER, _MAY_NAME_READER),
    ],
    ids=["ignored_item_ids", "new_report_fields", "ignored_reader"],
)
def test_no_actuator_reads_the_ignored_verdict(
    names: frozenset[str], allowed: frozenset[str]
) -> None:
    hits = _hits(names)
    stray = sorted(set(hits) - allowed)
    assert not stray, f"{stray} read {sorted(names)}; the count is report-only"
    assert not set(ACTUATORS) & set(hits)
    # Hand-read: every allowed module names them today. A scan that found
    # fewer has stopped matching.
    assert_hand_read_floor(len(hits), len(allowed), subject=f"readers of {names}")
    assert set(hits) == allowed


@pytest.mark.parametrize(
    "source",
    [
        "x = row.ignored_item_ids",
        "x = payload.get('ignored_item_ids')",
        "x = payload['ignored_item_ids']",
        "f(ignored_item_ids=[])",
        "def f(ignored_item_ids): pass",
        "x = report.ignored_tokens",
        "x = cell['ignored_servings']",
        "x = getattr(r, 'graded_ignored')",
        "x = g.unanswered_named_ignored",
    ],
)
def test_the_scan_sees_every_spelling(source: str) -> None:
    assert _references(ast.parse(source), _IGNORED_FIELD | _NEW_FIELDS), source


@pytest.mark.parametrize(
    "source",
    [
        "from m.pack_value import _collect_ignored\nx = _collect_ignored(f, p)",
        "from m.pack_value import _collect_ignored as ci\nx = ci(f, p).by_pack",
        "from m import pack_value as pv\nx = pv._collect_ignored(f, p)",
    ],
    ids=["plain", "aliased", "module_attribute"],
)
def test_the_scan_sees_the_reader_however_imported(source: str) -> None:
    assert _references(ast.parse(source), _IGNORED_READER), source


def test_the_scan_leaves_unrelated_code_alone() -> None:
    clean = "x = row.unhelpful_item_ids\ny = d.get('helpful_tokens')\nz = ignored\n"
    assert _references(ast.parse(clean), _IGNORED_FIELD | _NEW_FIELDS) == []
