"""Tests for analyze CLI commands."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import ClassVar

import pytest
from typer.testing import CliRunner

from tests.cli_output import assert_coloured, force_colour, plain
from tests.recovery_command import expected_recovery
from tests.structlog_isolation import clear_cached_logger_proxies
from trellis.errors import StaleStoreWriteError
from trellis.learning import PROMOTE_RECOMMENDATIONS
from trellis.logging import configure_stderr_logging
from trellis.ops import write_health
from trellis.ops.write_health import RECOVERY_WINDOW_SECONDS
from trellis.retrieve.token_pricing import _INPUT_PRICE_PER_MTOK
from trellis.schemas.advisory import (
    Advisory,
    AdvisoryCategory,
    AdvisoryEvidence,
)
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.event_log import Event, EventType
from trellis.stores.registry import StoreRegistry
from trellis_cli import analyze
from trellis_cli.exit_codes import EXIT_STORE
from trellis_cli.main import app
from trellis_cli.stores import _reset_registry

runner = CliRunner()


@pytest.fixture(autouse=True)
def _temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    """Point CLI stores at a temp directory and return the registry."""
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    _reset_registry()

    return StoreRegistry(stores_dir=stores_dir)


@pytest.fixture
def temp_stores(_temp_stores: StoreRegistry) -> StoreRegistry:
    """Expose the autouse registry for tests that need direct access."""
    return _temp_stores


def _emit_pack_and_feedback(registry: StoreRegistry, *, success: bool) -> None:
    """Emit a PACK_ASSEMBLED + FEEDBACK_RECORDED pair for testing."""
    event_log = registry.operational.event_log
    event_log.emit(
        EventType.PACK_ASSEMBLED,
        source="test",
        entity_id="pack_1",
        entity_type="pack",
        payload={
            "intent": "test intent",
            "item_ids": ["item_a", "item_b"],
            "total_items": 2,
        },
    )
    event_log.emit(
        EventType.FEEDBACK_RECORDED,
        source="test",
        entity_id="pack_1",
        entity_type="pack",
        payload={
            "success": success,
            "rating": 1.0 if success else 0.0,
        },
    )


class TestContextEffectiveness:
    def test_empty_events(self) -> None:
        result = runner.invoke(app, ["analyze", "context-effectiveness"])
        assert result.exit_code == 0
        assert "Effectiveness" in result.stdout or "0" in result.stdout

    def test_empty_events_json(self) -> None:
        result = runner.invoke(
            app, ["analyze", "context-effectiveness", "--format", "json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["total_packs"] == 0

    def test_with_days_option(self) -> None:
        result = runner.invoke(app, ["analyze", "context-effectiveness", "--days", "7"])
        assert result.exit_code == 0

    def test_with_min_appearances_option(self) -> None:
        result = runner.invoke(
            app, ["analyze", "context-effectiveness", "--min-appearances", "5"]
        )
        assert result.exit_code == 0

    @pytest.mark.parametrize("degraded", [0, 3])
    def test_failed_item_reads_are_printed_only_when_some_failed(
        self, monkeypatch: pytest.MonkeyPatch, degraded: int
    ) -> None:
        """#1448: the text report states the degraded count when non-zero."""
        from trellis.classify.demotion_gate import NoiseDemotionScreen
        from trellis.retrieve.effectiveness import EffectivenessReport

        report = EffectivenessReport(
            total_packs=1,
            total_feedback=1,
            success_rate=0.0,
            item_scores=[],
            noise_candidates=[],
            demotion_screen=NoiseDemotionScreen(),
            citation_scope_reads_degraded=degraded,
        )
        monkeypatch.setattr(analyze, "analyze_effectiveness", lambda *_a, **_k: report)
        result = runner.invoke(app, ["analyze", "context-effectiveness"])
        assert result.exit_code == 0
        lines = [
            line
            for line in plain(result.stdout).splitlines()
            if "Item project reads failed:" in line
        ]
        if degraded:
            assert len(lines) == 1
            assert lines[0].split("failed:")[1].split()[0] == str(degraded)
        else:
            assert lines == []


class TestApplyNoiseTags:
    def test_no_noise_candidates(self) -> None:
        result = runner.invoke(app, ["analyze", "apply-noise-tags"])
        assert result.exit_code == 0

    def test_no_noise_json(self) -> None:
        result = runner.invoke(app, ["analyze", "apply-noise-tags", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["total_packs"] == 0

    def test_with_options(self) -> None:
        result = runner.invoke(
            app,
            ["analyze", "apply-noise-tags", "--days", "14", "--min-appearances", "3"],
        )
        assert result.exit_code == 0

    @staticmethod
    def _seed_phantom_admission(registry: StoreRegistry) -> None:
        """Five packs citing a non-document id unhelpful — gate-admissible.

        Mirrors ``test_live_run_separates_written_from_refused_not_document``
        in ``tests/unit/cli/test_worker.py``: the demotion gate admits on
        citation evidence alone, with no notion of which store an id
        belongs to, so a trace id reaches ``apply_noise_tags`` here too.
        """
        event_log = registry.operational.event_log
        phantom = "ac:trace:phantom"
        for i in range(5):
            pack_id = f"ac-phantom-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "ac-test",
                    "domain": "ac-test",
                    "injected_item_ids": [phantom],
                    "injected_items": [
                        {
                            "item_id": phantom,
                            "item_type": "trace",
                            "rank": 0,
                            "strategy_source": "document",
                        }
                    ],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "run_id": f"ac-run-{i}",
                    "intent_family": "ac-test",
                    "outcome": "failure",
                    "success": False,
                    "helpful_item_ids": [],
                    "unhelpful_item_ids": [phantom],
                },
            )

    def test_json_reports_refused_not_document_for_a_non_document_admission(
        self, temp_stores: StoreRegistry
    ) -> None:
        """A gate-admitted trace id writes nothing and is named refused.

        Before this fix ``noise_candidates_tagged``-shaped counts (here,
        the bare ``model_dump()`` echoed the gate's admission) had no way
        to say that an admitted id was never a document; now the report
        carries ``noise_tags_written`` (0, not 1) and
        ``noise_refused_not_document`` (the id), the same fields
        ``run_effectiveness_feedback`` populates for every caller.
        """
        self._seed_phantom_admission(temp_stores)
        result = runner.invoke(app, ["analyze", "apply-noise-tags", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["demotion_screen"]["admitted"] == ["ac:trace:phantom"]
        assert data["noise_tags_written"] == 0
        assert data["noise_refused_not_document"] == ["ac:trace:phantom"]

    def test_text_shows_the_refused_not_document_line(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_phantom_admission(temp_stores)
        result = runner.invoke(app, ["analyze", "apply-noise-tags"])
        assert result.exit_code == 0, result.output
        rendered = plain(result.stdout)
        assert "Noise tags applied to 0 of 1 proposed item(s)" in rendered
        assert "1 admitted item(s) refused: not found in the document store" in rendered
        # The refused id is listed once, under "refused" — not also under
        # the corrected "applied" count, which lists only written ids.
        assert rendered.count("ac:trace:phantom") == 1


class TestTokenUsage:
    def test_empty_events(self) -> None:
        result = runner.invoke(app, ["analyze", "token-usage"])
        assert result.exit_code == 0

    def test_empty_events_json(self) -> None:
        result = runner.invoke(app, ["analyze", "token-usage", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["total_responses"] == 0

    def test_with_days_option(self) -> None:
        result = runner.invoke(app, ["analyze", "token-usage", "--days", "1"])
        assert result.exit_code == 0


class TestCost:
    def test_empty_events_json(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        result = runner.invoke(app, ["analyze", "cost", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["overhead_events"] == 0
        assert data["overhead_dollars"] == 0.0

    def test_prices_injected_overhead(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        from trellis.retrieve.token_tracker import track_token_usage

        log = temp_stores.operational.event_log
        for _ in range(10):
            track_token_usage(
                log, layer="mcp", operation="get_context", response_tokens=1500
            )
        result = runner.invoke(
            app,
            ["analyze", "cost", "--model", "claude-opus", "--format", "json"],
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["overhead_tokens"] == 15_000
        # The price itself is pinned in tests/unit/retrieve/test_token_pricing.py
        # against Anthropic's published list; this test owns the CLI plumbing,
        # so it reads the table rather than re-typing a stale number (#500).
        opus = _INPUT_PRICE_PER_MTOK["claude-opus"]
        assert data["price_per_mtok"] == opus
        assert data["overhead_dollars"] == pytest.approx(15_000 / 1e6 * opus)

    def test_text_output_shows_dollars(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        from trellis.retrieve.token_tracker import track_token_usage

        track_token_usage(
            temp_stores.operational.event_log,
            layer="mcp",
            operation="get_context",
            response_tokens=4000,
        )
        result = runner.invoke(app, ["analyze", "cost", "--price-per-mtok", "3"])
        assert result.exit_code == 0
        assert "Trellis Cost Overhead" in result.stdout
        assert "$" in result.stdout

    def test_text_output_renders_the_model_verbatim(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        force_colour(monkeypatch, analyze)
        result = runner.invoke(
            app,
            ["analyze", "cost", "--model", "[bold]m[/x]", "--price-per-mtok", "3"],
        )
        assert result.exit_code == 0, plain(result.output)
        rendered = " ".join(assert_coloured(result.stdout).split())
        assert "([bold]m[/x], explicit_override)" in rendered


class TestReplay:
    """``trellis analyze replay`` — the same window under a different policy."""

    @staticmethod
    def _seed(
        registry: StoreRegistry,
        count: int,
        *,
        items: int = 12,
        pointers: int = 0,
        session_dedup: bool = False,
    ) -> None:
        """Packs with a fat, uncited tail and a full budget_trace.

        ``pointers`` marks that many trailing rows as served by graduated
        disclosure, and cites the last of them helpful beside the first row.
        """
        event_log = registry.operational.event_log
        for index in range(count):
            pack_id = f"rpack_{index}"
            ids = [f"{pack_id}_{k}" for k in range(items)]
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "intent_family": "general_context",
                    "budget_max_tokens": 2000,
                    "injected_item_ids": ids,
                    **(
                        {
                            "rejected_items": [
                                {
                                    "item_id": f"{pack_id}_seen",
                                    "item_type": "vector",
                                    "relevance_score": 0.1,
                                    "reason": "session_dedup",
                                    "strategy_source": "semantic",
                                    "estimated_tokens": 120,
                                }
                            ]
                        }
                        if session_dedup
                        else {}
                    ),
                    **(
                        {
                            "disclosure": {
                                "mode": "graduated",
                                "body_items": items - pointers,
                                "pointer_item_ids": ids[items - pointers :],
                            }
                        }
                        if pointers
                        else {}
                    ),
                    "injected_items": [
                        {
                            "item_id": item_id,
                            "item_type": "vector",
                            "strategy_source": "semantic",
                            "estimated_tokens": 120,
                            "rank": rank,
                            "title": f"Memory {rank}",
                        }
                        for rank, item_id in enumerate(ids, start=1)
                    ],
                    "budget_trace": [
                        {
                            "item_id": item_id,
                            "item_tokens": 120,
                            "running_total": 120 * (rank + 1),
                            "included": True,
                        }
                        for rank, item_id in enumerate(ids)
                    ],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [ids[0], ids[-1]] if pointers else [ids[0]],
                    "unhelpful_item_ids": [] if pointers else [ids[-1]],
                    "intent_family": "general_context",
                    "rating": 0.5,
                    "success": True,
                },
            )

    def test_empty_events_refuse_the_ratio(self) -> None:
        result = runner.invoke(app, ["analyze", "replay", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["attributed_packs"] == 0
        assert data["suppressed"] is True
        assert data["baseline"]["useful_token_fraction"] is None

    def test_no_policy_is_an_identity(self, temp_stores: StoreRegistry) -> None:
        """Every delta is measured against this; it must be exact."""
        self._seed(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "replay", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["token_delta"] == 0.0
        assert data["fraction_delta"] == 0.0

    def test_graduation_saves_tokens_and_lifts_the_fraction(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores, 6)
        result = runner.invoke(
            app, ["analyze", "replay", "--body-items", "4", "--format", "json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["token_delta"] < 0
        assert data["fraction_delta"] > 0
        assert data["counterfactual"]["pointer_items_served"] > 0
        # The head was cited, so nothing useful lost its body.
        assert data["helpful_bodies_withheld"] == 0
        assert data["helpful_items_dropped"] == 0

    @pytest.mark.parametrize("session_dedup", [False, True])
    def test_session_dedup_note_rides_json_and_text(
        self, temp_stores: StoreRegistry, session_dedup: bool
    ) -> None:
        """A pointer-moving policy over deduped packs says it is an estimate."""
        self._seed(temp_stores, 6, session_dedup=session_dedup)
        args = ["analyze", "replay", "--body-items", "4"]
        data = json.loads(
            runner.invoke(app, [*args, "--format", "json"]).stdout.strip()
        )
        assert bool(data["session_dedup_note"]) is session_dedup
        text = runner.invoke(app, args)
        assert text.exit_code == 0
        # Joined on whitespace: Rich may wrap the note at any word.
        flat = " ".join(plain(text.stdout).split())
        assert flat.count("withheld items by session dedup") == (
            1 if session_dedup else 0
        )

    def test_text_output_prints_the_cost_beside_the_saving(
        self, temp_stores: StoreRegistry
    ) -> None:
        """A saving reported without its recall cost is the failure mode."""
        self._seed(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "replay", "--body-items", "4"])
        assert result.exit_code == 0
        assert "What the policy cost" in result.stdout
        assert "body withheld" in result.stdout
        assert "dropped" in result.stdout

    def test_a_disclosed_pack_replayed_under_its_own_policy_costs_nothing(
        self, temp_stores: StoreRegistry
    ) -> None:
        """The cost line is a delta against the arms printed above it (#993).

        Six packs of fourteen rows, the last two served as pointers and the
        last cited helpful. ``--body-items 12`` is the policy they were served
        with: both arms read twelve bodies and two pointers, and the line
        beneath them must read zero withheld, out of the one helpful body per
        pack, rather than one of two as it did while a helpful pointer counted.
        """
        self._seed(temp_stores, 6, items=14, pointers=2)
        args = ["analyze", "replay", "--body-items", "12"]

        data = json.loads(
            runner.invoke(app, [*args, "--format", "json"]).stdout.strip()
        )
        assert data["baseline"]["body_items_served"] == 72
        assert data["baseline"]["pointer_items_served"] == 12
        assert data["counterfactual"]["body_items_served"] == 72
        assert data["counterfactual"]["pointer_items_served"] == 12
        assert data["helpful_bodies_withheld"] == 0
        assert data["helpful_bodies_served"] == 6
        assert data["helpful_items_total"] == 12

        text = runner.invoke(app, args)
        assert text.exit_code == 0
        withheld = next(
            line for line in plain(text.stdout).splitlines() if "body withheld" in line
        )
        assert withheld.split()[-1] == "0/6"
        dropped = next(
            line for line in plain(text.stdout).splitlines() if "dropped" in line
        )
        assert dropped.split()[-1] == "0/12"

    def test_degenerate_policy_exits_two(self) -> None:
        result = runner.invoke(app, ["analyze", "replay", "--body-items", "0"])
        assert result.exit_code == 2

    @staticmethod
    def _seed_class_prior(registry: StoreRegistry) -> None:
        """One pack whose sole item matches the shipped default config
        (conversation form, keyword axis) and was cited unhelpful."""
        event_log = registry.operational.event_log
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="cpack_0",
            entity_type="pack",
            payload={
                "pack_id": "cpack_0",
                "injected_items": [
                    {
                        "item_id": "cpack_0_c1",
                        "item_type": "document",
                        "rank": 1,
                        "estimated_tokens": 40,
                        "relevance_score": 0.9,
                        "strategy_source": "keyword",
                        "document_form": "conversation",
                    }
                ],
                "budget_trace": [],
            },
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id="cpack_0",
            payload={
                "pack_id": "cpack_0",
                "helpful_item_ids": [],
                "unhelpful_item_ids": ["cpack_0_c1"],
                "rating": 0.0,
                "success": False,
            },
        )

    def test_class_prior_flag_with_no_events_reports_zero(self) -> None:
        result = runner.invoke(
            app, ["analyze", "replay", "--class-prior", "--format", "json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["attributed_packs"] == 0
        assert data["matched_servings"] == 0
        # Shipped default is "off", so the arm reports the off note even
        # though nothing was served — the config, not the data, is why.
        assert any('mode is "off"' in note for note in data["notes"])

    def test_class_prior_flag_text_output_names_the_config(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_class_prior(temp_stores)
        result = runner.invoke(app, ["analyze", "replay", "--class-prior"])
        assert result.exit_code == 0
        rendered = plain(result.stdout)
        assert "Class-Prior Replay" in rendered
        assert "mode=off" in rendered

    def test_authority_rank_flag_replays_a_real_pack(
        self, temp_stores: StoreRegistry
    ) -> None:
        from tests.unit.retrieve.replay_seeds import seed_authority_rank

        seed_authority_rank(temp_stores.operational.event_log)
        result = runner.invoke(
            app, ["analyze", "replay", "--authority-rank", "--format", "json"]
        )
        assert result.exit_code == 0, result.stdout
        data = json.loads(result.stdout.strip())
        assert data["replayed_packs"] == 1
        assert data["packs_order_changed"] == 1
        assert data["helpful_up"] == 1
        assert data["boosted_by_signal"] == {"curated_node": 1}

        text = runner.invoke(app, ["analyze", "replay", "--authority-rank"])
        assert text.exit_code == 0
        rendered = plain(text.stdout)
        assert "Authority-Rank Replay" in rendered
        assert "curated_node 1" in rendered

    @pytest.mark.parametrize("arm", ["--authority-rank", "--feedback-prior"])
    def test_reranking_arm_text_prints_the_session_dedup_note(
        self, temp_stores: StoreRegistry, tmp_path: Path, arm: str
    ) -> None:
        from tests.unit.retrieve.replay_seeds import (
            copy_with_dedup_rows,
            seed_authority_rank,
            seed_feedback_prior,
        )
        from trellis.stores.sqlite.event_log import SQLiteEventLog

        seed = seed_authority_rank if arm == "--authority-rank" else seed_feedback_prior
        source = SQLiteEventLog(tmp_path / "seed.db")
        try:
            seed(source)
            copy_with_dedup_rows(source, temp_stores.operational.event_log)
        finally:
            source.close()
        data = json.loads(
            runner.invoke(
                app, ["analyze", "replay", arm, "--format", "json"]
            ).stdout.strip()
        )
        assert data["session_dedup_note"]
        text = runner.invoke(app, ["analyze", "replay", arm])
        assert text.exit_code == 0
        # Joined on whitespace: Rich may wrap the note at any word.
        flat = " ".join(plain(text.stdout).split())
        assert flat.count("withheld items by session dedup") == 1

    @pytest.mark.parametrize("fmt", ["text", "json"])
    def test_authority_rank_refuses_another_arm_with_exit_two(self, fmt: str) -> None:
        result = runner.invoke(
            app,
            ["analyze", "replay", "--authority-rank", "--class-prior", "--format", fmt],
        )
        assert result.exit_code == 2
        assert "--class-prior" in plain(result.stdout)

    def test_feedback_prior_flag_replays_only_with_earlier_evidence(
        self, temp_stores: StoreRegistry
    ) -> None:
        from tests.unit.retrieve.replay_seeds import seed_feedback_prior

        seed_feedback_prior(temp_stores.operational.event_log)
        result = runner.invoke(
            app, ["analyze", "replay", "--feedback-prior", "--format", "json"]
        )
        assert result.exit_code == 0, result.stdout
        data = json.loads(result.stdout.strip())
        assert data["replayed_packs"] == 2
        assert data["packs_with_evidence"] == 1
        assert data["packs_order_changed"] == 1
        assert data["helpful_gained_body"] == 1

        text = runner.invoke(app, ["analyze", "replay", "--feedback-prior"])
        assert text.exit_code == 0
        rendered = plain(text.stdout)
        assert "Feedback-Prior Replay" in rendered
        assert "packs re-ordered:    1" in rendered

    @pytest.mark.parametrize("fmt", ["text", "json"])
    @pytest.mark.parametrize(
        "other", [["--authority-rank"], ["--class-prior"], ["--no-refill"]]
    )
    def test_feedback_prior_refuses_another_arm_with_exit_two(
        self, fmt: str, other: list[str]
    ) -> None:
        result = runner.invoke(
            app,
            ["analyze", "replay", "--feedback-prior", *other, "--format", fmt],
        )
        assert result.exit_code == 2
        assert other[0] in plain(result.stdout)

    def test_affinity_boost_reads_the_registry_document_store(
        self, temp_stores: StoreRegistry
    ) -> None:
        from tests.unit.retrieve.replay_seeds import seed_affinity

        seed_affinity(
            temp_stores.operational.event_log, temp_stores.knowledge.document_store
        )
        result = runner.invoke(
            app, ["analyze", "replay", "--affinity-boost", "--format", "json"]
        )
        assert result.exit_code == 0, result.stdout
        data = json.loads(result.stdout.strip())
        assert data["session_boost"] == 1.5
        assert data["project_boost"] == 1.15
        assert data["replayed_packs"] == 1
        assert data["own_session_candidates"] == 1
        assert data["own_session_cut_to_served"] == 1
        assert data["own_project_cut_to_served"] == 2
        assert data["newly_served"] == 2
        assert data["baseline"]["helpful_items"] == 1
        assert data["counterfactual"]["unjudged_items"] == 2

        unit = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--affinity-boost",
                "--session-boost",
                "1",
                "--project-boost",
                "1",
                "--format",
                "json",
            ],
        )
        assert json.loads(unit.stdout.strip())["packs_order_changed"] == 0

        text = runner.invoke(app, ["analyze", "replay", "--affinity-boost"])
        assert text.exit_code == 0
        rendered = plain(text.stdout)
        assert "Affinity Replay" in rendered
        assert "own-session cut->served / served->cut: 1 / 0" in rendered

    @pytest.mark.parametrize("fmt", ["text", "json"])
    @pytest.mark.parametrize(
        ("args", "named"),
        [
            (["--affinity-boost", "--feedback-prior"], "--feedback-prior"),
            (["--affinity-boost", "--relevance-cutoff"], "--relevance-cutoff"),
            (["--affinity-boost", "--body-items", "3"], "--body-items"),
            (["--session-boost", "2"], "--affinity-boost"),
            (["--affinity-boost", "--project-boost", "0"], "finite number above 0"),
            (["--affinity-boost", "--session-boost", "nan"], "finite number above 0"),
        ],
    )
    def test_affinity_boost_refusals_exit_two(
        self, fmt: str, args: list[str], named: str
    ) -> None:
        result = runner.invoke(app, ["analyze", "replay", *args, "--format", fmt])
        assert result.exit_code == 2
        assert named in plain(result.stdout)

    @staticmethod
    def _seed_chunk_serving(registry: StoreRegistry) -> None:
        """One pack serving a chunk whose own row records no form, over a
        parent stored as a conversation, and cited unhelpful (#986)."""
        registry.knowledge.document_store.put(
            "doc_conv", "parent", {"document_form": "conversation"}
        )
        registry.knowledge.document_store.put(
            "doc_conv#chunk-0000", "part", {"parent_doc_id": "doc_conv"}
        )
        event_log = registry.operational.event_log
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="kpack_0",
            entity_type="pack",
            payload={
                "pack_id": "kpack_0",
                "injected_items": [
                    {
                        "item_id": "doc_conv#chunk-0000",
                        "item_type": "document",
                        "rank": 1,
                        "estimated_tokens": 60,
                        "relevance_score": 0.9,
                        "strategy_source": "keyword",
                    }
                ],
                "budget_trace": [],
            },
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id="kpack_0",
            payload={
                "pack_id": "kpack_0",
                "helpful_item_ids": [],
                "unhelpful_item_ids": ["doc_conv#chunk-0000"],
                "rating": 0.0,
                "success": False,
            },
        )

    def test_class_prior_chunk_scope_prices_chunks_through_the_document_store(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._seed_chunk_serving(temp_stores)
        monkeypatch.setenv("TRELLIS_CLASS_PRIOR_MODE", "withhold")
        monkeypatch.setenv("TRELLIS_CLASS_PRIOR_SCOPE", "parents_and_chunks")

        result = runner.invoke(
            app, ["analyze", "replay", "--class-prior", "--format", "json"]
        )

        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["applied_config"].endswith("scope=parents_and_chunks")
        assert data["matched_servings"] == 1
        assert data["matched_via_parent"] == 1
        assert data["unhelpful_removed"] == 1
        assert data["tokens_freed"] == 60
        assert data["parent_lookups"] == 1
        assert data["parent_form_resolved"] == 1

        text = runner.invoke(app, ["analyze", "replay", "--class-prior"])
        assert text.exit_code == 0
        assert "parent lookups:" in plain(text.stdout)

    def test_class_prior_default_scope_prices_no_chunk(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._seed_chunk_serving(temp_stores)
        monkeypatch.setenv("TRELLIS_CLASS_PRIOR_MODE", "withhold")
        monkeypatch.delenv("TRELLIS_CLASS_PRIOR_SCOPE", raising=False)

        result = runner.invoke(
            app, ["analyze", "replay", "--class-prior", "--format", "json"]
        )

        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["matched_servings"] == 0
        assert data["parent_lookups"] == 0
        assert "scope" not in data["applied_config"]

    @staticmethod
    def _seed_graph_selection(registry: StoreRegistry, count: int) -> None:
        """Packs serving one recency-window graph item (cited unhelpful) and
        one semantic item (cited helpful), with a candidate the 250-token
        budget turned away that the freed 100 tokens would admit."""
        event_log = registry.operational.event_log
        for index in range(count):
            pack_id = f"gpack_{index}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "budget_max_tokens": 250,
                    "injected_items": [
                        {
                            "item_id": f"{pack_id}_g",
                            "item_type": "entity",
                            "rank": 1,
                            "estimated_tokens": 100,
                            "strategy_source": "graph",
                            "graph_selection": "recency_window",
                        },
                        {
                            "item_id": f"{pack_id}_s",
                            "item_type": "document",
                            "rank": 2,
                            "estimated_tokens": 100,
                            "strategy_source": "semantic",
                        },
                    ],
                    "rejected_items": [
                        {
                            "item_id": f"{pack_id}_t",
                            "item_type": "document",
                            "relevance_score": 0.1,
                            "reason": "token_budget",
                            "strategy_source": "semantic",
                        }
                    ],
                    "budget_trace": [
                        {
                            "item_id": f"{pack_id}_{suffix}",
                            "item_tokens": 100,
                            "running_total": 0,
                            "included": included,
                        }
                        for suffix, included in (("g", True), ("s", True), ("t", False))
                    ],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [f"{pack_id}_s"],
                    "unhelpful_item_ids": [f"{pack_id}_g"],
                    "rating": 0.5,
                    "success": True,
                },
            )

    def test_graph_selection_flag_with_no_events_reports_zero(self) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "recency_window",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["attributed_packs"] == 0
        assert data["matched_servings"] == 0
        assert data["graph_selection"] == "recency_window"

    def test_graph_selection_json_reports_what_was_withheld_and_refilled(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_graph_selection(temp_stores, 5)
        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "recency_window",
                "--format",
                "json",
                "--no-meta-trace",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["attributed_packs"] == 5
        assert data["matched_servings"] == 5
        assert data["unhelpful_removed"] == 5
        assert data["helpful_lost"] == 0
        assert data["tokens_freed"] == 500
        # 100 + 100 + 100 overflowed 250; without the graph item the turned-away
        # semantic candidate fits.
        assert data["refilled_packs"] == 5
        assert data["replacement_servings"] == 5
        assert data["replacement_by_strategy"] == {"semantic": 5}

    def test_graph_selection_text_output_names_the_value_and_the_refill(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_graph_selection(temp_stores, 5)
        result = runner.invoke(
            app,
            ["analyze", "replay", "--graph-selection", "recency_window"],
        )
        assert result.exit_code == 0, result.output
        rendered = " ".join(plain(result.stdout).split())
        assert "Graph-Selection Replay" in rendered
        assert "graph_selection=recency_window" in rendered
        assert "unhelpful removed: 5" in rendered
        assert "freed budget would admit: 5 serving(s)" in rendered
        assert "none of these were ever served, so none is graded" in rendered

    @pytest.mark.parametrize("output_format", ["text", "json"])
    def test_graph_selection_unknown_value_exits_two_in_either_format(
        self, output_format: str
    ) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "recency-window",
                "--format",
                output_format,
            ],
        )
        assert result.exit_code == 2
        assert "unknown graph_selection" in plain(result.output)

    @pytest.mark.parametrize("output_format", ["text", "json"])
    @pytest.mark.parametrize(
        "other",
        [
            ["--class-prior"],
            ["--body-items", "4"],
            ["--excerpt-max-chars", "200"],
            ["--max-items", "5"],
            ["--no-refill"],
        ],
    )
    def test_graph_selection_cannot_be_combined_with_another_arm(
        self, other: list[str], output_format: str
    ) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "seeded",
                *other,
                "--format",
                output_format,
            ],
        )
        assert result.exit_code == 2
        assert "cannot be combined" in " ".join(plain(result.output).split())

    def test_graph_selection_with_no_meta_trace_writes_nothing(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_graph_selection(temp_stores, 5)
        graph = temp_stores.knowledge.graph_store
        event_log = temp_stores.operational.event_log
        nodes_before = {n["node_id"] for n in graph.query(limit=10_000)}
        edges_before = graph.count_edges()
        events_before = event_log.count()

        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "seeded",
                "--no-meta-trace",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        assert {n["node_id"] for n in graph.query(limit=10_000)} == nodes_before
        assert graph.count_edges() == edges_before
        assert event_log.count() == events_before

    def test_graph_selection_default_run_records_its_activity_like_its_siblings(
        self, temp_stores: StoreRegistry
    ) -> None:
        """Parity with ``--class-prior``: unless ``--no-meta-trace`` is given
        the run is recorded as a meta-Activity, which is a graph write."""
        self._seed_graph_selection(temp_stores, 5)

        result = runner.invoke(
            app,
            [
                "analyze",
                "replay",
                "--graph-selection",
                "recency_window",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        activities = temp_stores.knowledge.graph_store.query(
            node_type="Activity",
            properties={"analyzer_name": "cli.analyze.replay-graph-selection"},
            limit=10,
        )
        assert len(activities) == 1


class TestValue:
    """``trellis analyze value`` — serving precision, with its coverage."""

    @staticmethod
    def _seed_attributed_packs(
        registry: StoreRegistry, count: int, *, helpful: bool = True
    ) -> None:
        event_log = registry.operational.event_log
        for index in range(count):
            pack_id = f"vpack_{index}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent_family": "general_context",
                    "injected_item_ids": [f"{pack_id}_a", f"{pack_id}_b"],
                    "injected_items": [
                        {
                            "item_id": f"{pack_id}_a",
                            "item_type": "vector",
                            "strategy_source": "semantic",
                            "estimated_tokens": 100,
                            "rank": 0,
                        },
                        {
                            "item_id": f"{pack_id}_b",
                            "item_type": "document",
                            "strategy_source": "keyword",
                            "estimated_tokens": 100,
                            "rank": 1,
                        },
                    ],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [f"{pack_id}_a"] if helpful else [],
                    "unhelpful_item_ids": [f"{pack_id}_b"]
                    if helpful
                    else [f"{pack_id}_a", f"{pack_id}_b"],
                    "intent_family": "general_context",
                    "rating": 0.5,
                    "success": True,
                },
            )

    def test_empty_events_json_refuses_ratio(self) -> None:
        result = runner.invoke(app, ["analyze", "value", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["attributed_packs"] == 0
        # Refused, not zero — the distinction the whole report turns on.
        assert data["useful_token_fraction"] is None
        assert data["suppressed"] is True
        assert data["min_attributed_packs"] > 0

    def test_reports_fraction_with_sample_size(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_attributed_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())

        assert data["attributed_packs"] == 6
        assert data["useful_token_fraction"] == 0.5
        assert data["suppressed"] is False
        # Coverage rides alongside the ratio, never separately.
        assert data["pack_targeted_feedback"] == 6
        assert data["pack_targeted_attributed"] == 6
        assert data["injected_tokens"] == 1200
        assert data["helpful_tokens"] == 600

    def test_json_carries_every_axis(self, temp_stores: StoreRegistry) -> None:
        self._seed_attributed_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value", "--format", "json"])
        data = json.loads(result.stdout.strip())

        assert {c["key"] for c in data["by_strategy"]} == {"semantic", "keyword"}
        assert {c["key"] for c in data["by_item_type"]} == {"vector", "document"}
        assert {c["key"] for c in data["by_intent_family"]} == {"general_context"}
        for cell in data["by_strategy"]:
            assert "attributed_packs" in cell

    def test_text_output_states_n_and_never_says_benefit(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_attributed_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value"])
        assert result.exit_code == 0
        rendered = plain(result.stdout)
        assert "useful-token fraction" in rendered
        assert "n=6" in rendered
        # Naming discipline: this is serving precision, not benefit. Rich
        # wraps, so normalise whitespace before reading the phrase — every
        # occurrence of the word must be the disclaimer denying it.
        flat = " ".join(rendered.split())
        assert flat.count("benefit") == flat.count("not benefit") >= 1

    def test_text_output_refuses_thin_sample_visibly(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_attributed_packs(temp_stores, 2)
        result = runner.invoke(app, ["analyze", "value"])
        assert result.exit_code == 0
        assert "Ratio refused" in result.stdout
        assert "minimum" in result.stdout

    @staticmethod
    def _seed_graph_selection_packs(registry: StoreRegistry, count: int) -> None:
        """Per pack: a recency-window graph item cited unhelpful, a seeded
        graph item cited helpful, and a semantic item with no verdict. The
        first two packs also serve a caller-seeded item, so that bucket is
        thin (2 packs) and has its rates refused."""
        event_log = registry.operational.event_log
        for index in range(count):
            pack_id = f"spack_{index}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "injected_items": [
                        {
                            "item_id": f"{pack_id}_{suffix}",
                            "item_type": "entity",
                            "strategy_source": axis,
                            "estimated_tokens": 100,
                            "rank": rank,
                            "graph_selection": stamp,
                        }
                        for rank, (suffix, axis, stamp) in enumerate(
                            (
                                ("r", "graph", "recency_window"),
                                ("s", "graph", "seeded"),
                                ("n", "semantic", None),
                                *(
                                    [("c", "graph", "caller_seeded")]
                                    if index < 2
                                    else []
                                ),
                            )
                        )
                    ],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="mcp",
                entity_id=pack_id,
                payload={
                    "pack_id": pack_id,
                    "helpful_item_ids": [f"{pack_id}_s"],
                    "unhelpful_item_ids": [f"{pack_id}_r"],
                    "rating": 0.5,
                    "success": True,
                },
            )

    def test_json_splits_servings_by_graph_selection_and_reconciles(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_graph_selection_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())

        cells = {c["key"]: c for c in data["by_graph_selection"]}
        assert list(cells) == [
            "recency_window",
            "seeded",
            "caller_seeded",
            "(graph, no stamp)",
            "(not graph axis)",
        ]
        recency = cells["recency_window"]
        assert (
            recency["servings"],
            recency["helpful_servings"],
            recency["unhelpful_servings"],
            recency["unjudged_servings"],
            recency["attributed_packs"],
        ) == (6, 0, 6, 0, 6)
        assert cells["seeded"]["helpful_servings"] == 6
        assert cells["(not graph axis)"]["unjudged_servings"] == 6
        assert cells["caller_seeded"]["servings"] == 2
        assert cells["caller_seeded"]["suppressed"] is True
        assert cells["caller_seeded"]["helpful_per_serving"] is None
        assert cells["(graph, no stamp)"]["servings"] == 0
        assert data["attributed_servings"] == 20
        assert sum(c["servings"] for c in cells.values()) == data["attributed_servings"]

    def test_text_prints_the_graph_selection_table_with_every_n(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_graph_selection_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value"], env={"COLUMNS": "200"})
        assert result.exit_code == 0
        rendered = plain(result.stdout)
        assert "Citations per serving by graph selection" in rendered
        for key in (
            "recency_window",
            "seeded",
            "caller_seeded",
            "(graph, no stamp)",
            "(not graph axis)",
        ):
            assert key in rendered
        assert "servings (n)" in rendered
        # An empty bucket prints its counts and refuses only its rates.
        assert "refused (n<5)" in rendered

    def test_rows_without_a_seed_record_count_as_unrecorded(
        self, temp_stores: StoreRegistry
    ) -> None:
        """These rows predate ``graph_seed_namespace``: counted, never dropped."""
        self._seed_graph_selection_packs(temp_stores, 6)
        result = runner.invoke(app, ["analyze", "value", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())

        cells = {c["key"]: c for c in data["by_graph_seed_namespace"]}
        assert cells["unrecorded"]["servings"] == 8
        assert cells["(recency window)"]["servings"] == 6
        assert cells["(not graph axis)"]["servings"] == 6
        assert sum(c["servings"] for c in cells.values()) == data["attributed_servings"]

        text = runner.invoke(app, ["analyze", "value"], env={"COLUMNS": "200"})
        assert text.exit_code == 0
        rendered = plain(text.stdout)
        assert "Citations per serving by graph seed namespace" in rendered
        assert "unrecorded" in rendered

    def test_text_omits_the_graph_selection_table_when_nothing_was_served(
        self,
    ) -> None:
        result = runner.invoke(app, ["analyze", "value"])
        assert result.exit_code == 0
        assert "graph selection" not in plain(result.stdout)

    def test_price_override_moves_dollars_per_cited_item(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        self._seed_attributed_packs(temp_stores, 6)
        cheap = json.loads(
            runner.invoke(
                app,
                ["analyze", "value", "--price-per-mtok", "3", "--format", "json"],
            ).stdout.strip()
        )
        dear = json.loads(
            runner.invoke(
                app,
                ["analyze", "value", "--price-per-mtok", "30", "--format", "json"],
            ).stdout.strip()
        )
        assert dear["dollars_per_cited_item"] == pytest.approx(
            cheap["dollars_per_cited_item"] * 10, rel=1e-6
        )

    def test_text_output_renders_the_model_verbatim(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_COST_PRICE_PER_MTOK", raising=False)
        self._seed_attributed_packs(temp_stores, 6)
        force_colour(monkeypatch, analyze)
        result = runner.invoke(
            app,
            ["analyze", "value", "--model", "[bold]m[/x]", "--price-per-mtok", "3"],
        )
        assert result.exit_code == 0, plain(result.output)
        rendered = " ".join(assert_coloured(result.stdout).split())
        assert "/Mtok [bold]m[/x], explicit_override)" in rendered


class TestJudgedOutcomes:
    """``trellis analyze judged-outcomes`` — what followed each judged operation."""

    @staticmethod
    def _seed_cited_row(
        registry: StoreRegistry, *, decision: str = "reference"
    ) -> None:
        # Emitted in the order production writes them: the judgment, then the
        # pack that served the memory, then the grader's citation.
        event_log = registry.operational.event_log
        event_log.emit(
            EventType.MEMORY_OP_JUDGED,
            source="test",
            entity_id="doc1",
            payload={
                "op_type": "classification",
                "model_id": "test-model",
                "input_digest": {"hash": "0123abcd", "length": 42, "source_refs": []},
                "decision": decision,
                "confidence": 0.9,
                "subject_ref": {"ref_type": "doc", "ref_id": "doc1"},
            },
        )
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="jpack",
            entity_type="pack",
            payload={
                "injected_items": [
                    {
                        "item_id": "doc1#chunk-0",
                        "item_type": "document",
                        "estimated_tokens": 100,
                        "rank": 0,
                    }
                ]
            },
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id="jpack",
            payload={
                "pack_id": "jpack",
                "helpful_item_ids": ["doc1#chunk-0"],
                "unhelpful_item_ids": [],
                "rating": 0.9,
                "success": True,
            },
        )

    def test_empty_log_json(self) -> None:
        result = runner.invoke(app, ["analyze", "judged-outcomes", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["totals"]["judged"] == 0
        assert data["gate_verdict"] == "fails_every_reading"
        assert data["gate_threshold"] == 500

    def test_a_cited_row_json(self, temp_stores: StoreRegistry) -> None:
        self._seed_cited_row(temp_stores)
        result = runner.invoke(app, ["analyze", "judged-outcomes", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["totals"]["cited_helpful"] == 1
        assert data["gate_readings"][0] == {
            "reading": "cited_rows",
            "count": 1,
            "per_30d": 1.0,
            "passes": False,
        }
        [cell] = data["cells"]
        assert (cell["op_type"], cell["decision"]) == ("classification", "reference")

    def test_text_names_the_gate_and_the_cell(self, temp_stores: StoreRegistry) -> None:
        self._seed_cited_row(temp_stores)
        result = runner.invoke(app, ["analyze", "judged-outcomes"])
        assert result.exit_code == 0
        rendered = plain(result.stdout)
        assert "Phase 1 gate: fails_every_reading" in rendered
        assert "classification / reference: judged 1" in rendered
        assert "cited helpful 1" in rendered

    def test_text_and_json_count_the_ignored_verdict(
        self, temp_stores: StoreRegistry
    ) -> None:
        """#1441: a cell names its ignored rows only when it has some."""
        self._seed_cited_row(temp_stores)
        plain_text = plain(runner.invoke(app, ["analyze", "judged-outcomes"]).stdout)
        assert "named ignored" not in plain_text
        temp_stores.operational.event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id="jpack",
            payload={
                "pack_id": "jpack",
                "helpful_item_ids": [],
                "unhelpful_item_ids": [],
                "ignored_item_ids": ["doc1#chunk-0"],
                "rating": 0.5,
                "success": True,
            },
        )
        # The helpful citation still wins, so seed a second, uncited subject.
        event_log = temp_stores.operational.event_log
        event_log.emit(
            EventType.MEMORY_OP_JUDGED,
            source="test",
            entity_id="doc2",
            payload={
                "op_type": "classification",
                "model_id": "test-model",
                "input_digest": {"hash": "0123abcd", "length": 42, "source_refs": []},
                "decision": "reference",
                "confidence": 0.9,
                "subject_ref": {"ref_type": "doc", "ref_id": "doc2"},
            },
        )
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="jpack2",
            entity_type="pack",
            payload={
                "injected_items": [
                    {
                        "item_id": "doc2",
                        "item_type": "document",
                        "estimated_tokens": 100,
                        "rank": 0,
                    }
                ]
            },
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp",
            entity_id="jpack2",
            payload={
                "pack_id": "jpack2",
                "helpful_item_ids": [],
                "unhelpful_item_ids": [],
                "ignored_item_ids": ["doc2"],
                "rating": 0.5,
                "success": True,
            },
        )
        data = json.loads(
            runner.invoke(
                app, ["analyze", "judged-outcomes", "--format", "json"]
            ).stdout.strip()
        )
        assert data["totals"]["cited_helpful"] == 1
        assert data["totals"]["named_ignored"] == 1
        assert data["totals"]["served_ungraded_ignored"] == 1
        assert data["feedback_rows_with_ignored_field"] == 2
        assert data["pack_targeted_ignored_only"] == 2
        rendered = plain(runner.invoke(app, ["analyze", "judged-outcomes"]).stdout)
        assert "classification / reference: judged 2" in rendered
        assert "named ignored 1" in rendered

    def test_text_on_an_empty_log_says_so(self) -> None:
        result = runner.invoke(app, ["analyze", "judged-outcomes"])
        assert result.exit_code == 0
        assert "No judged memory operations" in plain(result.stdout)

    def test_a_bracketed_decision_survives_rich_markup(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``decision`` is free text from a model, so it must not parse as markup."""
        force_colour(monkeypatch, analyze)
        self._seed_cited_row(temp_stores, decision="[staging]")
        result = runner.invoke(app, ["analyze", "judged-outcomes"])
        assert result.exit_code == 0
        rendered = assert_coloured(result.stdout)
        assert "classification / [staging]" in rendered

    def test_exit_code_does_not_depend_on_format(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed_cited_row(temp_stores)
        text = runner.invoke(app, ["analyze", "judged-outcomes"])
        machine = runner.invoke(app, ["analyze", "judged-outcomes", "--format", "json"])
        assert text.exit_code == machine.exit_code == 0


class TestAdvisoryEffectiveness:
    def test_empty_events(self) -> None:
        result = runner.invoke(app, ["analyze", "advisory-effectiveness"])
        assert result.exit_code == 0
        assert "Advisory Effectiveness" in result.stdout

    def test_empty_events_json(self) -> None:
        result = runner.invoke(
            app, ["analyze", "advisory-effectiveness", "--format", "json"]
        )
        assert result.exit_code == 0
        data = json.loads(result.stdout.strip())
        assert data["total_packs_with_advisories"] == 0

    def test_dry_run_flag(self) -> None:
        result = runner.invoke(app, ["analyze", "advisory-effectiveness", "--dry-run"])
        assert result.exit_code == 0

    def test_dry_run_adds_no_graph_node_or_edge(
        self, temp_stores: StoreRegistry
    ) -> None:
        """``--dry-run`` scores without adjusting, and records no meta-trace.

        Entering the meta-trace recorder writes an Agent node, an Activity
        node and an edge to the graph, so "without adjusting confidence" was
        true of the advisory store and false of the graph.
        """
        graph = temp_stores.knowledge.graph_store
        nodes_before = {n["node_id"] for n in graph.query(limit=10_000)}
        edges_before = graph.count_edges()

        result = runner.invoke(app, ["analyze", "advisory-effectiveness", "--dry-run"])

        assert result.exit_code == 0, result.output
        assert {n["node_id"] for n in graph.query(limit=10_000)} == nodes_before
        assert graph.count_edges() == edges_before

    def test_an_applied_run_still_records_its_activity(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["analyze", "advisory-effectiveness"])

        assert result.exit_code == 0, result.output
        activities = temp_stores.knowledge.graph_store.query(
            node_type="Activity",
            properties={"analyzer_name": "cli.analyze.advisory-effectiveness"},
            limit=10,
        )
        assert len(activities) == 1

    def test_with_options(self) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "advisory-effectiveness",
                "--days",
                "14",
                "--min-presentations",
                "5",
                "--suppress-below",
                "0.2",
                "--blend-weight",
                "0.5",
            ],
        )
        assert result.exit_code == 0


class TestRegistryWarningLogsOncePerProcess:
    """A config.yaml parse warning fires once per process, not per command.

    A plane block that is not a mapping (``knowledge: [graph]``) makes
    ``StoreRegistry.from_config_dir`` log
    ``registry_config_plane_not_mapping`` once per call.
    ``generate-advisories`` and ``advisory-effectiveness`` used to resolve
    their advisory store via ``trellis_cli.config.get_data_dir``, which
    builds a *second* registry and re-parses config.yaml on every call --
    so one command logged it twice (once for ``get_event_log()``'s
    registry, once for ``get_data_dir()``'s), and a second command logged
    it again. The fix resolves ``stores_dir`` off the one cached registry
    instead, so both commands together log it exactly once in this
    process.
    """

    def test_two_commands_log_the_warning_once_between_them(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config_dir = tmp_path / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "config.yaml").write_text(
            "knowledge: [graph]\n", encoding="utf-8"
        )

        monkeypatch.setenv("TRELLIS_LOG_LEVEL", "WARNING")
        configure_stderr_logging()
        clear_cached_logger_proxies()
        try:
            first = runner.invoke(app, ["analyze", "generate-advisories"])
            second = runner.invoke(app, ["analyze", "advisory-effectiveness"])
        finally:
            monkeypatch.setenv("TRELLIS_LOG_LEVEL", "CRITICAL")
            configure_stderr_logging()
            clear_cached_logger_proxies()

        assert first.exit_code == 0, first.output
        assert second.exit_code == 0, second.output

        event = "registry_config_plane_not_mapping"
        combined = plain(first.output) + plain(second.output)
        matching_lines = [line for line in combined.splitlines() if event in line]
        assert len(matching_lines) == 1, combined


class TestAdvisoryCommandsOnADegradedStore:
    """#393 — the two operator-facing advisory commands must not lie or crash.

    ``generate-advisories`` refuses, and its zeros need an explanation
    beside them or they read as "nothing found". ``advisory-effectiveness``
    calls the fitness loop, whose writes raise on a degraded store — the
    guard turns a traceback into the recovery command.
    """

    @staticmethod
    def _corrupt(tmp_path: Path) -> Path:
        path = tmp_path / "data" / "stores" / "advisories.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"advisories": [ torn', encoding="utf-8")
        return path

    def test_generate_reports_the_degradation_in_text(self, tmp_path: Path) -> None:
        path = self._corrupt(tmp_path)
        before = path.read_text(encoding="utf-8")

        result = runner.invoke(app, ["analyze", "generate-advisories"])

        assert result.exit_code == EXIT_STORE, result.output
        assert "ADVISORY STORE DEGRADED" in result.stdout
        assert path.read_text(encoding="utf-8") == before

    def test_generate_does_not_also_blame_missing_feedback(
        self, tmp_path: Path
    ) -> None:
        """A refused run reports ``total_feedback=0`` because it never looked.

        Left ungated, the trailing hint fires and tells the operator to go
        record feedback — the exact misdiagnosis the banner exists to
        prevent, printed directly underneath it.
        """
        self._corrupt(tmp_path)

        result = runner.invoke(app, ["analyze", "generate-advisories"])

        assert "ADVISORY STORE DEGRADED" in result.stdout
        assert "No feedback recorded yet" not in plain(result.stdout)

    def test_generate_reports_the_degradation_in_json(self, tmp_path: Path) -> None:
        """Both formats or neither — a JSON-only warning is invisible."""
        path = self._corrupt(tmp_path)

        result = runner.invoke(
            app, ["analyze", "generate-advisories", "--format", "json"]
        )

        assert result.exit_code == EXIT_STORE, result.output
        data = json.loads(result.stdout.strip())
        assert data["store_degradation"]["reason"] == "malformed_json"
        assert data["store_degradation"]["recovery"] == expected_recovery(path)
        assert data["advisories_stored"] == 0

    def test_effectiveness_exits_store_rather_than_traceback(
        self, tmp_path: Path
    ) -> None:
        """A cron wrapper that only reads the status code has to see this."""
        path = self._corrupt(tmp_path)

        result = runner.invoke(app, ["analyze", "advisory-effectiveness"])

        assert result.exit_code == EXIT_STORE, result.output
        assert "ADVISORY STORE DEGRADED" in result.stdout
        assert path.read_text(encoding="utf-8") == '{"advisories": [ torn'

    def test_effectiveness_json_stays_parseable(self, tmp_path: Path) -> None:
        self._corrupt(tmp_path)

        result = runner.invoke(
            app, ["analyze", "advisory-effectiveness", "--format", "json"]
        )

        assert result.exit_code == EXIT_STORE
        assert json.loads(result.stdout.strip())["status"] == "degraded"

    def test_effectiveness_dry_run_stops_too(self, tmp_path: Path) -> None:
        """``--dry-run`` is read-only, so it would not raise — and must stop.

        It would score a set missing whatever failed to parse and report
        that as the deployment's advisory fitness. The guard sits before the
        ``dry_run`` branch deliberately; a refactor that moved it inside
        would silently reintroduce that, which is what this pins.
        """
        result = runner.invoke(app, ["analyze", "advisory-effectiveness", "--dry-run"])
        assert result.exit_code == 0, result.output  # clean store: unaffected

        self._corrupt(tmp_path)
        degraded = runner.invoke(
            app, ["analyze", "advisory-effectiveness", "--dry-run"]
        )
        assert degraded.exit_code == EXIT_STORE, degraded.output
        assert "ADVISORY STORE DEGRADED" in degraded.stdout

    def test_a_bracketed_path_still_yields_a_runnable_command(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rich reads ``[...]`` as markup, and the recovery line is the point.

        An unescaped path under ``/tmp/my [staging] dir/`` renders as
        ``mv /tmp/my  dir/advisories.json`` — a command that does not run,
        printed as the fix. Silently: nothing errors, the text is just wrong.

        Colour is **forced**, and that is the load-bearing half (#495). The
        same renderer that eats brackets also splits a path into several
        SGR-wrapped runs, so an assertion read off raw ``stdout`` fails on a
        coloured build for a reason that has nothing to do with markup —
        and this test's own message then blames a renderer that is fine. It
        asserts three separate things: colour really happened, the bracketed
        segment survived it, and the printed command still runs.

        The bracketed segment on its own was **not** enough, and that is
        measured rather than argued: deleting the ``escape()`` around the
        recovery command leaves this test green on ``origin/main``, because
        ``[staging]`` still appears in the separately-escaped ``file:``
        line printed above it. The shell-parse below is what kills that
        mutant.
        """
        force_colour(monkeypatch, analyze)
        data_dir = tmp_path / "d [staging]" / "data"
        (data_dir / "stores").mkdir(parents=True)
        advisory_file = data_dir / "stores" / "advisories.json"
        advisory_file.write_text('{"advisories": [ torn', encoding="utf-8")
        import os
        import shlex

        os.environ["TRELLIS_DATA_DIR"] = str(data_dir)
        _reset_registry()
        try:
            result = runner.invoke(app, ["analyze", "generate-advisories"])
        finally:
            os.environ.pop("TRELLIS_DATA_DIR", None)
            _reset_registry()

        # 1. The coloured branch really ran — otherwise stripping proves
        #    nothing about the path CI and a real terminal take.
        rendered = assert_coloured(result.stdout)
        # 2. The bracketed segment survived rendering.
        assert "[staging]" in rendered, (
            "the bracketed path segment was eaten by Rich markup, so the "
            "recovery command printed to the operator does not run"
        )
        # 3. And the line an operator copies is still one runnable command
        #    with exactly two operands — brackets intact is necessary, not
        #    sufficient (wrapping and word-splitting break it too).
        line = next(
            ln for ln in rendered.splitlines() if ln.strip().startswith("To reset:")
        )
        command = line.split("To reset:", 1)[1].strip()
        assert shlex.split(command) == [
            "mv",
            str(advisory_file),
            f"{advisory_file}.corrupt",
        ], f"the printed recovery command does not parse as `mv src dst`: {command!r}"


class TestPackSections:
    def test_empty_events(self) -> None:
        result = runner.invoke(app, ["analyze", "pack-sections"])
        assert result.exit_code == 0
        assert "Sectioned packs analyzed: 0" in plain(result.stdout)

    def test_json_format_empty(self) -> None:
        result = runner.invoke(app, ["analyze", "pack-sections", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["total_sectioned_packs"] == 0
        assert data["section_stats"] == []
        assert data["empty_section_flags"] == []

    def test_reports_section_stats(self, temp_stores: StoreRegistry) -> None:
        temp_stores.operational.event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="pack_builder",
            entity_id="pk",
            entity_type="sectioned_pack",
            payload={
                "intent": "test",
                "sections": [
                    {"name": "domain", "items_count": 2, "item_ids": ["a", "b"]},
                    {"name": "tactical", "items_count": 0, "item_ids": []},
                ],
            },
        )
        result = runner.invoke(app, ["analyze", "pack-sections", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout)
        assert data["total_sectioned_packs"] == 1
        names = {row["name"] for row in data["section_stats"]}
        assert {"domain", "tactical"} <= names
        assert "tactical" in data["empty_section_flags"]


class TestPackQualityAssembly:
    """``analyze pack-quality``'s live assembly mirrors production wiring.

    #259: the eval harness must assemble packs the way the MCP server / API
    do — with near-duplicate suppression enabled. Without the wire-up, a
    scenario containing a cross-source near-dup pair scores 2 items in eval
    while production ships 1, and every pack-quality score silently measures
    a pack shape production never serves.
    """

    #: Synthetic fact + frontmatter-wrapped copy (the F14 pair shape).
    _FACT = (
        "The staging deployment pipeline runs the full migration suite before "
        "promoting a build, then validates the schema against a read replica "
        "and posts a summary to the release channel. Rollbacks trigger "
        "automatically when the post-deploy smoke tests fail. The pipeline "
        "config is reviewed by two engineers before any change merges."
    )
    _CORPUS_COPY = (
        "---\n"
        "source: notes-import\n"
        "tags: [deploy, pipeline]\n"
        "---\n"
        "# Note: staging deployment pipeline\n\n" + _FACT
    )

    def test_assembly_suppresses_near_duplicates(
        self, temp_stores: StoreRegistry
    ) -> None:
        from trellis.retrieve.evaluate import EvaluationScenario
        from trellis_cli.analyze import _assemble_pack_for_scenario

        doc_store = temp_stores.knowledge.document_store
        doc_store.put("sm-pipeline", self._FACT)
        doc_store.put("corpus-pipeline", self._CORPUS_COPY)

        pack = _assemble_pack_for_scenario(
            EvaluationScenario(
                name="near-dup-pair",
                intent="staging deployment pipeline migration rollback",
            )
        )
        served = {item.item_id for item in pack.items}  # type: ignore[attr-defined]
        survivors = served & {"sm-pipeline", "corpus-pipeline"}
        assert len(survivors) == 1, f"expected one survivor, got {survivors}"


class TestLearningCandidates:
    def _seed_promote_signal(
        self,
        registry: StoreRegistry,
        *,
        item_id: str = "lc:doc:helpful",
        rounds: int = 3,
    ) -> None:
        """Emit ``rounds`` graded packs marking ``item_id`` as helpful + successful."""
        event_log = registry.operational.event_log
        for i in range(rounds):
            pack_id = f"lc-pack-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "domain": "lc-test",
                    "injected_items": [
                        {
                            "item_id": item_id,
                            "item_type": "document",
                            "rank": 0,
                            "strategy_source": "document",
                        }
                    ],
                    "injected_item_ids": [item_id],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "outcome": "success",
                    "success": True,
                    "helpful_item_ids": [item_id],
                },
            )

    def test_empty_event_log_writes_artifacts(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "ok"
        assert data["observation_count"] == 0
        assert data["candidate_count"] == 0
        assert data["candidates"] == []
        assert Path(data["candidates_path"]).exists()
        assert Path(data["decisions_template_path"]).exists()

    def test_promote_signal_surfaces_candidate(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["candidate_count"] == 1, data
        candidate = data["candidates"][0]
        assert candidate["item_id"] == "lc:doc:helpful"
        assert candidate["recommendation_type"] in PROMOTE_RECOMMENDATIONS
        decisions = json.loads(
            Path(data["decisions_template_path"]).read_text(encoding="utf-8")
        )
        ids = {d["candidate_id"] for d in decisions["decisions"]}
        assert candidate["candidate_id"] in ids

    def test_text_surface_singular_candidate_wording(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """One promotion-ready candidate reads as singular, not '1 candidates'."""
        # Mirrors ``_seed_promote_signal`` but reports ``had_retry`` on every
        # round, so ``retry_rate`` is measured (``0.0``) rather than ``None``
        # — unrelated to this fix, but the candidates table the text surface
        # renders below the promotion-ready line formats ``retry_rate`` as a
        # percentage and has no None-guard, which an unmeasured rate trips.
        item_id = "lc:doc:helpful"
        event_log = temp_stores.operational.event_log
        for i in range(3):
            pack_id = f"lc-pack-retry-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "domain": "lc-test",
                    "injected_items": [
                        {
                            "item_id": item_id,
                            "item_type": "document",
                            "rank": 0,
                            "strategy_source": "document",
                        }
                    ],
                    "injected_item_ids": [item_id],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "outcome": "success",
                    "success": True,
                    "helpful_item_ids": [item_id],
                    "had_retry": False,
                },
            )
        out_dir = tmp_path / "review"

        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(out_dir)],
        )

        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "1 candidate promotion-ready" in rendered
        assert "1 candidates" not in rendered

    def test_text_surface_renders_unmeasured_retry_rate_as_na(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """An unmeasured ``retry_rate`` must not crash the text-mode table.

        ``_seed_promote_signal`` emits ``FEEDBACK_RECORDED`` payloads with
        no ``had_retry`` key at all, so scoring.py's ``retry_observed_count``
        stays 0 and ``retry_rate`` is ``None`` (a sparse-signal fact, never
        a measured zero — see the ``metrics_coverage`` comments in
        ``src/trellis/learning/scoring.py``). Formatting ``None`` with
        ``:.1%`` raises ``TypeError``; the Rich table must show a
        placeholder instead.
        """
        self._seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"

        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(out_dir)],
        )

        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "n/a" in rendered
        assert "Candidates by Recommendation" in rendered

    def test_title_less_candidate_named_from_its_document(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        # The command hands its document store to the artifact write
        # (#845), so a resolvable title-less item gets a readable name.
        temp_stores.knowledge.document_store.put(
            "lc:doc:named",
            "---\nkind: note\n---\n# Readable Doc Heading\n\nBody line.",
            {},
        )
        self._seed_promote_signal(temp_stores, item_id="lc:doc:named")
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        name = data["candidates"][0]["precedent_name"]
        assert name.endswith(":: Readable Doc Heading"), name

    def test_min_support_filters(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_promote_signal(temp_stores, rounds=1)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--min-support",
                "5",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["candidate_count"] == 0, data


class TestLearningCandidatesBreakdown:
    """``by_recommendation_type`` and ``promotion_ready_count`` on both surfaces."""

    @staticmethod
    def _serve(
        registry: StoreRegistry,
        *,
        item_id: str,
        rounds: int,
        item_type: str = "document",
        success: bool = True,
        helpful: bool = False,
        unhelpful: bool = False,
    ) -> None:
        """Serve ``item_id`` in ``rounds`` graded packs, citing it as asked."""
        event_log = registry.operational.event_log
        for i in range(rounds):
            pack_id = f"bd-{item_id}-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "breakdown intent",
                    "domain": "bd-test",
                    "injected_items": [
                        {
                            "item_id": item_id,
                            "item_type": item_type,
                            "rank": 0,
                            "strategy_source": "document",
                        }
                    ],
                    "injected_item_ids": [item_id],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "pack_id": pack_id,
                    "outcome": "success" if success else "failure",
                    "success": success,
                    "helpful_item_ids": [item_id] if helpful else [],
                    "unhelpful_item_ids": [item_id] if unhelpful else [],
                },
            )

    def _seed_mixed(self, registry: StoreRegistry) -> None:
        """One ready candidate, and four that are listed without being ready."""
        # promote_guidance, one helpful citation per serving, none unhelpful.
        self._serve(registry, item_id="bd:doc:ready", rounds=2, helpful=True)
        # promote_guidance by success rate, but nobody cited it helpful.
        self._serve(registry, item_id="bd:doc:uncited", rounds=2)
        # promote_guidance with a helpful citation AND an unhelpful one.
        self._serve(registry, item_id="bd:doc:contested", rounds=1, helpful=True)
        self._serve(registry, item_id="bd:doc:contested", rounds=1, unhelpful=True)
        # promote_precedent: helpful, unhelpful-free, but not promote_guidance.
        self._serve(
            registry,
            item_id="bd:prec:one",
            rounds=2,
            item_type="precedent",
            helpful=True,
        )
        # investigate_noise: every serving failed.
        self._serve(registry, item_id="bd:doc:noisy", rounds=2, success=False)

    @staticmethod
    def _run_json(out_dir: Path, *extra: str) -> dict:
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
                *extra,
            ],
        )
        assert result.exit_code == 0, result.output
        return json.loads(result.stdout.strip())

    def test_empty_event_log_reports_zero(self, tmp_path: Path) -> None:
        data = self._run_json(tmp_path / "review")
        assert data["candidate_count"] == 0
        assert data["by_recommendation_type"] == {}
        assert data["promotion_ready_count"] == 0

    def test_mix_of_types_is_counted_per_type(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_mixed(temp_stores)
        data = self._run_json(tmp_path / "review")
        assert data["candidate_count"] == 5, data
        assert data["by_recommendation_type"] == {
            "investigate_noise": 1,
            "promote_guidance": 3,
            "promote_precedent": 1,
        }
        # The counts add up to the list that is printed, not to a subset.
        assert sum(data["by_recommendation_type"].values()) == data["candidate_count"]
        assert sum(data["by_recommendation_type"].values()) == len(data["candidates"])

    def test_listed_but_unready_candidates_are_not_counted_ready(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_mixed(temp_stores)
        data = self._run_json(tmp_path / "review")
        by_item = {c["item_id"]: c for c in data["candidates"]}
        # Every one of these is on the list...
        assert set(by_item) == {
            "bd:doc:ready",
            "bd:doc:uncited",
            "bd:doc:contested",
            "bd:prec:one",
            "bd:doc:noisy",
        }
        # ...and exactly one passes the predicate: an uncited, a contested, a
        # precedent-typed and a noise candidate are listed without being ready.
        assert data["promotion_ready_count"] == 1

    def test_promotion_ready_count_is_the_digest_and_review_ready_set(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """One predicate: the JSON count, the artifact digest and review-ready agree."""
        from trellis.learning.review_ready import build_review_rows

        self._seed_mixed(temp_stores)
        out_dir = tmp_path / "review"
        data = self._run_json(out_dir)
        artifact = json.loads(Path(data["candidates_path"]).read_text(encoding="utf-8"))
        rows = build_review_rows(
            data["candidates"], document_store=None, is_promoted=lambda _eid: False
        )
        assert data["promotion_ready_count"] == artifact["promotion_ready"]["count"]
        assert data["promotion_ready_count"] == len(rows) == 1
        assert rows[0]["item_id"] == "bd:doc:ready"

    def test_min_support_changes_the_count_it_describes(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The count describes this run's list, so a higher floor removes the row."""
        self._serve(temp_stores, item_id="bd:doc:once", rounds=1, helpful=True)
        out_dir = tmp_path / "review"
        # Default ``--min-support 2``: a once-served item is not a candidate.
        default = self._run_json(out_dir)
        assert default["by_recommendation_type"] == {}
        assert default["promotion_ready_count"] == 0
        # The same event log under ``--min-support 1`` has one ready candidate.
        lowered = self._run_json(out_dir, "--min-support", "1")
        assert lowered["by_recommendation_type"] == {"promote_guidance": 1}
        assert lowered["promotion_ready_count"] == 1

    def test_existing_keys_keep_their_meaning(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_mixed(temp_stores)
        data = self._run_json(tmp_path / "review")
        assert {
            "status",
            "observation_count",
            "candidate_count",
            "candidates_path",
            "decisions_template_path",
            "candidates",
        } <= set(data)
        assert data["status"] == "ok"
        assert data["observation_count"] == 10
        assert data["candidate_count"] == len(data["candidates"]) == 5

    def test_text_surface_prints_the_breakdown(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_mixed(temp_stores)
        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(tmp_path / "r")],
        )
        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert (
            "By recommendation: investigate_noise 1, promote_guidance 3, "
            "promote_precedent 1" in rendered
        )
        assert "1 candidate promotion-ready" in rendered

    def test_text_surface_says_zero_when_none_are_ready(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._serve(temp_stores, item_id="bd:doc:uncited", rounds=2)
        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(tmp_path / "r")],
        )
        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "By recommendation: promote_guidance 1" in rendered
        assert "0 candidates promotion-ready" in rendered
        assert "review with" not in rendered

    def test_text_surface_empty_state_says_zero(self, tmp_path: Path) -> None:
        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(tmp_path / "r")],
        )
        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "0 candidates promotion-ready" in rendered
        assert "By recommendation" not in rendered

    def test_text_and_json_exit_alike(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        self._seed_mixed(temp_stores)
        codes = {
            fmt: runner.invoke(
                app,
                [
                    "analyze",
                    "learning-candidates",
                    "--output-dir",
                    str(tmp_path / fmt),
                    "--format",
                    fmt,
                ],
            ).exit_code
            for fmt in ("text", "json")
        }
        assert codes == {"text": 0, "json": 0}

    def test_item_type_with_markup_survives_the_table(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        # ``item_type`` is whatever the serving pack's payload carried; Rich
        # would delete ``[tag]`` from it rather than print it.
        self._serve(
            temp_stores, item_id="bd:doc:odd", rounds=2, item_type="odd[tag]type"
        )
        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(tmp_path / "r")],
        )
        assert result.exit_code == 0, result.output
        assert "odd[tag]type" in plain(result.output)

    def test_type_names_are_escaped_in_the_breakdown_line(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            analyze,
            "summarize_learning_candidates",
            lambda _candidates: {
                "by_recommendation_type": {"a[tag]b": 2, "x:zap:y": 1},
                "promotion_ready_count": 0,
            },
        )
        result = runner.invoke(
            app,
            ["analyze", "learning-candidates", "--output-dir", str(tmp_path / "r")],
        )
        assert result.exit_code == 0, result.output
        assert "By recommendation: a[tag]b 2, x:zap:y 1" in plain(result.output)


class TestLearningParameterRegistry:
    """CLI-side wiring for the registry-required scoring path.

    Plan §6 in docs/design/plan-parameter-registry-wiring.md requires the
    CLI to (a) load a config-file registry when present and (b) WARN
    when it falls back to in-module seed defaults. Library-side TypeError
    / KeyError tests live in tests/unit/learning/test_scoring.py.
    """

    def test_cli_warns_on_default_registry(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Capture the structlog warning emitted when no learning_params.yaml
        # is present. The CliRunner muting (TRELLIS_LOG_LEVEL=CRITICAL via
        # tests/unit/cli/conftest.py) means we must reach past the muted
        # logger and capture the call directly.
        from trellis_cli import analyze as analyze_module

        captured: list[dict[str, object]] = []

        def _capture(event: str, **kwargs: object) -> None:
            captured.append({"event": event, **kwargs})

        monkeypatch.setattr(analyze_module.logger, "warning", _capture)

        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        assert captured, "expected a WARN entry when no learning_params.yaml exists"
        events = [entry["event"] for entry in captured]
        assert "learning.parameter_registry.seeded_defaults" in events

    def test_cli_uses_config_registry_when_present(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Write a config file. Set the noise_success_threshold high enough
        # that an otherwise-neutral 0.6 success rate flips to
        # investigate_noise — proves the file values actually drive
        # decisions and the WARN path is bypassed.
        import yaml as _yaml

        from trellis_cli import analyze as analyze_module
        from trellis_cli.config import get_config_dir

        config_dir = get_config_dir()
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "learning_params.yaml").write_text(
            _yaml.dump(
                {
                    "promote_success_threshold": 0.75,
                    "promote_retry_threshold": 0.25,
                    "noise_success_threshold": 0.99,
                    "noise_retry_threshold": 0.5,
                }
            ),
            encoding="utf-8",
        )

        captured: list[dict[str, object]] = []
        monkeypatch.setattr(
            analyze_module.logger,
            "warning",
            lambda event, **kwargs: captured.append({"event": event, **kwargs}),
        )

        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "analyze",
                "learning-candidates",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        events = [entry["event"] for entry in captured]
        assert "learning.parameter_registry.seeded_defaults" not in events, (
            "config-loaded registry must not emit the defaults WARN"
        )


class TestAnalyzeDomains:
    """`trellis analyze domains` — domain usage report (WP7)."""

    def _seed(self, registry: StoreRegistry) -> None:
        from trellis.schemas.enums import TraceSource
        from trellis.schemas.trace import Trace, TraceContext

        trace_store = registry.operational.trace_store
        document_store = registry.knowledge.document_store
        event_log = registry.operational.event_log

        for _ in range(2):
            trace_store.append(
                Trace(
                    source=TraceSource.AGENT,
                    intent="x",
                    steps=[],
                    context=TraceContext(agent_id="a", domain="payments"),
                )
            )
        trace_store.append(
            Trace(
                source=TraceSource.AGENT,
                intent="x",
                steps=[],
                context=TraceContext(agent_id="a", domain=None),
            )
        )
        document_store.put("d1", "doc", {"content_tags": {"domain": ["payments"]}})
        document_store.put("d2", "doc", {"author": "alice"})

        for pid in ("p1", "p2"):
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pid,
                entity_type="pack",
                payload={"domain": "payments", "intent": "x"},
            )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="test",
            entity_id="p1",
            entity_type="pack",
            payload={"pack_id": "p1", "success": True},
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="test",
            entity_id="p2",
            entity_type="pack",
            payload={"pack_id": "p2", "success": False},
        )

    def test_empty_text(self) -> None:
        result = runner.invoke(app, ["analyze", "domains"])
        assert result.exit_code == 0, result.output
        assert "Domains observed: 0" in plain(result.stdout)

    def test_json_shape_and_counts(self, temp_stores: StoreRegistry) -> None:
        self._seed(temp_stores)
        result = runner.invoke(app, ["analyze", "domains", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "ok"
        rows = {row["domain"]: row for row in data["domains"]}

        payments = rows["payments"]
        assert payments["trace_count"] == 2
        assert payments["document_count"] == 1
        assert payments["packs_served"] == 2
        assert payments["graded_packs"] == 2
        assert payments["graded_successes"] == 1
        assert payments["success_rate"] == 0.5

        none_row = rows["(none)"]
        assert none_row["trace_count"] == 1
        assert none_row["document_count"] == 1
        assert none_row["success_rate"] is None

    def test_text_table_renders(self, temp_stores: StoreRegistry) -> None:
        self._seed(temp_stores)
        result = runner.invoke(app, ["analyze", "domains"])
        assert result.exit_code == 0, result.output
        assert "payments" in result.stdout
        assert "(none)" in result.stdout

    def _seed_capture(self, registry: StoreRegistry) -> None:
        registry.knowledge.document_store.put(
            "capture:claude-code:abc",
            "memory",
            {
                "domain_resolution": {
                    "raw": "[widget]_app",
                    "resolved": "[widget]-app",
                    "how": "new",
                }
            },
        )

    def test_json_carries_the_resolution_counts(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores)
        self._seed_capture(temp_stores)
        result = runner.invoke(app, ["analyze", "domains", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["capture_domain_resolution"] == {
            "captures": 1,
            "by_how": {"new": 1},
            "by_resolved": {"[widget]-app": 1},
            "by_version": {"unversioned": 1},
        }
        assert data["pack_domain_resolution"] == {
            "packs": 2,
            "by_how": {"unrecorded": 2},
        }

    def test_text_prints_the_resolution_counts_unmangled(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores)
        self._seed_capture(temp_stores)
        result = runner.invoke(app, ["analyze", "domains"])
        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        assert "Capture project records (1 captures, recording only)" in out
        assert "by resolved: [widget]-app 1" in out
        assert "Pack domain records (2 packs): unrecorded 2" in out

    def test_text_caps_a_long_bucket_line_and_json_keeps_every_bucket(
        self, temp_stores: StoreRegistry
    ) -> None:
        store = temp_stores.knowledge.document_store
        for i in range(13):
            store.put(
                f"capture:claude-code:n{i}",
                f"memory {i}",
                {
                    "domain_resolution": {
                        "raw": f"proj-{i:02d}",
                        "resolved": f"proj-{i:02d}",
                        "how": "new",
                        "v": 1,
                    }
                },
            )
        text = plain(runner.invoke(app, ["analyze", "domains"]).stdout)
        assert "proj-09 1, and 3 more (--format json lists all)" in text
        assert "proj-10" not in text
        result = runner.invoke(app, ["analyze", "domains", "--format", "json"])
        data = json.loads(result.stdout.strip())
        assert len(data["capture_domain_resolution"]["by_resolved"]) == 13

    @pytest.mark.parametrize(("buckets", "hidden"), [(10, 0), (11, 1)])
    def test_text_cap_boundary(
        self, temp_stores: StoreRegistry, buckets: int, hidden: int
    ) -> None:
        store = temp_stores.knowledge.document_store
        for i in range(buckets):
            store.put(
                f"capture:claude-code:b{i}",
                f"memory {i}",
                {
                    "domain_resolution": {
                        "raw": f"proj-{i:02d}",
                        "resolved": f"proj-{i:02d}",
                        "how": "new",
                        "v": 1,
                    }
                },
            )
        text = plain(runner.invoke(app, ["analyze", "domains"]).stdout)
        shown = [i for i in range(buckets) if f"proj-{i:02d} 1" in text]
        assert shown == list(range(10))
        if hidden:
            assert f"and {hidden} more" in text
        else:
            assert " more (" not in text
        result = runner.invoke(app, ["analyze", "domains", "--format", "json"])
        data = json.loads(result.stdout.strip())
        assert len(data["capture_domain_resolution"]["by_resolved"]) == buckets


class TestAnalyzeHelp:
    def test_help(self) -> None:
        result = runner.invoke(app, ["analyze", "--help"])
        assert result.exit_code == 0
        for cmd in [
            "context-effectiveness",
            "apply-noise-tags",
            "token-usage",
            "advisory-effectiveness",
            "pack-sections",
            "domains",
            "learning-candidates",
            "schema-evolution",
        ]:
            assert cmd in result.stdout


# ---------------------------------------------------------------------------
# Schema-evolution CLI tests (self-improvement item 5)
# ---------------------------------------------------------------------------


def _seed_schema_evolution_candidate(registry: StoreRegistry) -> None:
    """Plant 30 ``metric`` nodes across two extractors / two domains."""
    graph_store = registry.knowledge.graph_store
    event_log = registry.operational.event_log
    for i in range(15):
        nid = graph_store.upsert_node(
            node_id=f"metric_{i}",
            node_type="metric",
            properties={
                "content_tags": {
                    "domain": ["analytics"],
                    "signal_quality": "standard",
                },
            },
        )
        event_log.emit(
            EventType.MUTATION_EXECUTED,
            source="mutation_executor",
            entity_id=nid,
            entity_type="metric",
            payload={"requested_by": "worker:dbt"},
        )
    for i in range(15, 30):
        nid = graph_store.upsert_node(
            node_id=f"metric_{i}",
            node_type="metric",
            properties={
                "content_tags": {
                    "domain": ["finance"],
                    "signal_quality": "standard",
                },
            },
        )
        event_log.emit(
            EventType.MUTATION_EXECUTED,
            source="mutation_executor",
            entity_id=nid,
            entity_type="metric",
            payload={"requested_by": "worker:lineage"},
        )


def _override_schema_evolution_thresholds(registry: StoreRegistry) -> None:
    """Persist a low-threshold snapshot so 30 synthetic nodes surface."""
    from trellis.learning.schema_evolution import (
        PARAM_COMPONENT_ID,
        RECOMMENDED_SEED_VALUES,
    )
    from trellis.schemas.parameters import ParameterScope, ParameterSet

    values: dict[str, float | int | str | bool] = dict(RECOMMENDED_SEED_VALUES)
    values["well_known_count_threshold"] = 20
    values["well_known_window_days"] = 0
    registry.operational.parameter_store.put(
        ParameterSet(
            scope=ParameterScope(component_id=PARAM_COMPONENT_ID),
            values=values,
            source="test:cli_schema_evolution",
        )
    )


class TestSchemaEvolutionCLI:
    def test_empty_graph_no_candidates_text(self, temp_stores: StoreRegistry) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        result = runner.invoke(app, ["analyze", "schema-evolution"])
        assert result.exit_code == 0, result.output
        assert "0 surfaced" in plain(result.output)

    def test_empty_graph_no_candidates_json(self, temp_stores: StoreRegistry) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        result = runner.invoke(app, ["analyze", "schema-evolution", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "ok"
        assert data["candidate_count"] == 0
        assert data["candidates"] == []
        assert data["emitted"] is False

    def test_surfaces_candidate_and_emits_event(
        self, temp_stores: StoreRegistry
    ) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        _seed_schema_evolution_candidate(temp_stores)
        result = runner.invoke(app, ["analyze", "schema-evolution", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["candidate_count"] == 1
        assert data["candidates"][0]["open_string_value"] == "metric"
        assert data["candidates"][0]["suggested_canonical_name"] == "Metric"
        assert data["emitted"] is True
        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.WELL_KNOWN_CANDIDATE, limit=5
        )
        assert len(events) == 1

    def test_dry_run_no_events_emitted(self, temp_stores: StoreRegistry) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        _seed_schema_evolution_candidate(temp_stores)
        result = runner.invoke(
            app,
            ["analyze", "schema-evolution", "--no-emit", "--format", "json"],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["candidate_count"] == 1
        assert data["emitted"] is False
        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.WELL_KNOWN_CANDIDATE, limit=5
        )
        assert events == []

    def test_strict_exits_nonzero_when_candidate_surfaces(
        self, temp_stores: StoreRegistry
    ) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        _seed_schema_evolution_candidate(temp_stores)
        result = runner.invoke(
            app, ["analyze", "schema-evolution", "--strict", "--format", "json"]
        )
        assert result.exit_code == 1, result.output

    def test_invalid_kinds_rejected(self, temp_stores: StoreRegistry) -> None:
        _override_schema_evolution_thresholds(temp_stores)
        result = runner.invoke(
            app, ["analyze", "schema-evolution", "--kinds", "not_a_kind"]
        )
        assert result.exit_code != 0


class TestAnalyzeHealthCaptureSection:
    """E2 + #365 reach the operator surface, in both output formats."""

    def _emit_sweep(self, registry: StoreRegistry, **payload: object) -> None:
        base: dict[str, object] = {
            "dry_run": False,
            "sessions_seen": 40,
            "sessions_parsed": 20,
            "sessions_triggered": 20,
            "sessions_skipped_watermark": 20,
            "sessions_skipped_empty": 0,
            "sessions_sampled_out": 0,
            "sessions_judge_unavailable": 0,
            "sessions_with_memory": 12,
        }
        base.update(payload)
        registry.operational.event_log.emit(
            EventType.CAPTURE_SWEEP_COMPLETED,
            source="worker:session-capture",
            payload=base,
        )

    def test_json_carries_capture_and_availability_fields(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_sweep(temp_stores)
        temp_stores.operational.event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp:record_feedback",
            payload={"rating": 0.9, "success": True},
        )

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])
        assert result.exit_code == 0
        data = json.loads(result.stdout)

        assert data["capture"]["state"] == "measured"
        assert data["capture"]["capture_rate"] == pytest.approx(0.6)
        assert data["capture"]["eligible_sessions"] == 20
        assert data["capture"]["funnel"]["sessions_seen"] == 40
        assert "#365" in data["serve"]["retrieval_availability_note"]
        assert data["serve"]["retrieval_availability_measured"] is False

    def test_text_output_prints_the_rate_and_the_funnel(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_sweep(temp_stores)
        result = runner.invoke(app, ["analyze", "health"])
        assert result.exit_code == 0
        assert "Capture:" in result.stdout
        assert "funnel:" in result.stdout

    def test_absent_capture_data_prints_a_state_not_a_zero(
        self, temp_stores: StoreRegistry
    ) -> None:
        """The whole point: no sweeps must not render as 0% coverage."""
        result = runner.invoke(app, ["analyze", "health"])
        assert result.exit_code == 0
        capture_line = next(
            line for line in result.stdout.splitlines() if "Capture:" in line
        )
        assert "unobserved" in capture_line
        assert "%" not in capture_line

    def test_json_capture_rate_is_null_when_unobserved(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["analyze", "health", "--format", "json"])
        data = json.loads(result.stdout)
        assert data["capture"]["capture_rate"] is None
        assert data["capture"]["state"] == "unobserved"

    def _emit_labelled_sweep(self, registry: StoreRegistry) -> None:
        self._emit_sweep(
            registry,
            memories_written=7,
            memories_label_inherited=3,
            memories_label_inherited_by_level={"confidential": 1, "restricted": 2},
        )

    def test_json_carries_inherited_labels_by_level(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_labelled_sweep(temp_stores)
        result = runner.invoke(app, ["analyze", "health", "--format", "json"])
        assert result.exit_code == 0
        funnel = json.loads(result.stdout)["capture"]["funnel"]
        assert funnel["memories_label_inherited"] == 3
        assert funnel["memories_label_inherited_by_level"] == {
            "confidential": 1,
            "restricted": 2,
        }
        assert funnel["sweeps_reporting_label_inheritance"] == 1

    def test_text_prints_inherited_labels_by_level(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_labelled_sweep(temp_stores)
        result = runner.invoke(app, ["analyze", "health"])
        assert result.exit_code == 0
        out = " ".join(plain(result.stdout).split())
        # Rich wraps at the console width, so read the flattened text after
        # the label marker rather than one physical line.
        line = out[out.index("labels:") :]
        assert "3 of 7" in line
        assert "1 confidential" in line
        assert "2 restricted" in line
        assert "reported by" not in line

    def test_text_prints_no_label_line_when_nothing_inherited(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_sweep(
            temp_stores,
            memories_label_inherited=0,
            memories_label_inherited_by_level={},
        )
        result = runner.invoke(app, ["analyze", "health"])
        assert result.exit_code == 0
        assert "funnel:" in plain(result.stdout)
        assert "labels:" not in plain(result.stdout)

    def test_text_says_how_many_sweeps_report_the_counter(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_labelled_sweep(temp_stores)
        self._emit_sweep(temp_stores)
        result = runner.invoke(app, ["analyze", "health"])
        assert result.exit_code == 0
        out = " ".join(plain(result.stdout).split())
        # Rich wraps at the console width, so read the flattened text after
        # the label marker rather than one physical line.
        line = out[out.index("labels:") :]
        assert "reported by 1 of 2 sweeps" in line


class TestTruncationReachesTheOperator:
    """A capped report must say so on the surface a human reads (#374).

    `tests/unit/ops/test_analyzer_truncation.py` pins the note into
    `report.notes` / `report.scan`. That is not the same claim. Both
    `pack-telemetry` and `extractor-fallbacks` rendered `report.notes` only
    inside their `== 0` early return — and a truncated scan has
    `total_packs == limit`, so the branch that printed the caveat was
    exactly the branch truncation guarantees is not taken. The note was
    reachable in text mode only in the one state where it cannot exist.

    Asserting a value lands in a model is not asserting an operator sees it,
    so these drive the real CLI and read stdout.
    """

    @staticmethod
    def _flood(registry: StoreRegistry, event_type: EventType, count: int) -> None:
        event_log = registry.operational.event_log
        for index in range(count):
            event_log.emit(
                event_type,
                source="test",
                entity_id=f"e_{index}",
                payload={
                    "injected_items": [],
                    "rejected_items": [],
                    "source_hint": "src",
                },
            )

    def test_pack_telemetry_prints_the_truncation_note(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._flood(temp_stores, EventType.PACK_ASSEMBLED, 5001)
        result = runner.invoke(app, ["analyze", "pack-telemetry", "--days", "30"])
        assert result.exit_code == 0
        rendered = plain(result.stdout)
        assert "TRUNCATED" in rendered
        # And the paired negative: an uncapped window makes no such claim.
        assert "Packs assembled: 5000" in rendered

    def test_pack_telemetry_makes_no_truncation_claim_when_uncapped(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._flood(temp_stores, EventType.PACK_ASSEMBLED, 3)
        result = runner.invoke(app, ["analyze", "pack-telemetry", "--days", "30"])
        assert result.exit_code == 0
        assert "TRUNCATED" not in plain(result.stdout)

    def test_extractor_fallbacks_prints_the_truncation_note(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._flood(temp_stores, EventType.EXTRACTION_DISPATCHED, 5001)
        result = runner.invoke(app, ["analyze", "extractor-fallbacks", "--days", "30"])
        assert result.exit_code == 0
        assert "TRUNCATED" in result.stdout

    def test_extractor_fallbacks_makes_no_claim_when_uncapped(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._flood(temp_stores, EventType.EXTRACTION_DISPATCHED, 3)
        result = runner.invoke(app, ["analyze", "extractor-fallbacks", "--days", "30"])
        assert result.exit_code == 0
        assert "TRUNCATED" not in plain(result.stdout)

    def test_cost_prints_the_truncation_note_before_the_dollar_figure(
        self, temp_stores: StoreRegistry
    ) -> None:
        """The one surface that prices a capped read.

        `analyze cost` reads `TOKEN_TRACKED` through `analyze_token_usage`
        and renders a dollar total. A silently shortened window understates
        spend — the direction nobody investigates.
        """
        event_log = temp_stores.operational.event_log
        for index in range(5001):
            event_log.emit(
                EventType.TOKEN_TRACKED,
                source="test",
                entity_id=f"t_{index}",
                payload={
                    "layer": "mcp",
                    "operation": "get_context",
                    "response_tokens": 10,
                },
            )
        result = runner.invoke(app, ["analyze", "cost", "--days", "30"])
        assert result.exit_code == 0
        assert "TRUNCATED" in result.stdout

    def test_judged_outcomes_prints_the_truncation_note(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._flood(temp_stores, EventType.PACK_ASSEMBLED, 4)
        capped = runner.invoke(
            app, ["analyze", "judged-outcomes", "--days", "30", "--limit", "3"]
        )
        # ``--limit 4`` would still read as capped: a scan that fills its
        # limit cannot tell whether a fifth event existed.
        uncapped = runner.invoke(
            app, ["analyze", "judged-outcomes", "--days", "30", "--limit", "5"]
        )
        assert capped.exit_code == uncapped.exit_code == 0
        assert "TRUNCATED" in plain(capped.stdout)
        assert "evidence covers" in plain(capped.stdout)
        assert "TRUNCATED" not in plain(uncapped.stdout)
        assert "evidence covers" not in plain(uncapped.stdout)

    def test_limit_option_raises_the_cap(self, temp_stores: StoreRegistry) -> None:
        """The lever the note now tells the operator to reach for."""
        self._flood(temp_stores, EventType.PACK_ASSEMBLED, 5001)
        capped = runner.invoke(app, ["analyze", "pack-telemetry", "--days", "30"])
        raised = runner.invoke(
            app, ["analyze", "pack-telemetry", "--days", "30", "--limit", "6000"]
        )
        assert "TRUNCATED" in plain(capped.stdout)
        # Stripped for the negative too: a highlighted token split across
        # SGR runs satisfies a raw ``not in`` for the wrong reason.
        assert "TRUNCATED" not in plain(raised.stdout)
        assert "Packs assembled: 5001" in plain(raised.stdout)


_REFUSAL_MESSAGE = "Refusing to write the Trellis advisory file: it changed."


class TestAdvisoryCommandsOnAStaleStore:
    """#438 — the refusal no pre-check can see.

    ``_exit_if_advisory_store_degraded`` runs once, at load time, against a
    file that was healthy. Another process writing it afterwards is a
    second, transient way the in-memory view stops being the file, and
    before this the command would have replaced that process's rows. It
    must arrive as a rendered refusal at the same exit code as its degraded
    sibling, not as a traceback.
    """

    @staticmethod
    def _advisory(message: str) -> object:
        return Advisory(
            category=AdvisoryCategory.ENTITY,
            confidence=0.7,
            message=message,
            evidence=AdvisoryEvidence(
                sample_size=10,
                success_rate_with=0.8,
                success_rate_without=0.4,
                effect_size=0.4,
            ),
            scope="global",
        )

    def _seed_scored_advisory(self, registry: StoreRegistry, path: Path) -> str:
        """One advisory in the file, plus enough graded packs to score it.

        The fitness loop writes once per scored advisory, so this is what
        makes the command reach a write at all — without it the refusal
        would never fire and the test would pass vacuously.
        """
        advisory = self._advisory("seeded advisory")
        AdvisoryStore(path).put(advisory)  # type: ignore[arg-type]

        event_log = registry.operational.event_log
        for i in range(4):  # > _ADVISORY_MIN_PRESENTATIONS
            pack_id = f"an-adv-pack-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "advisory probe",
                    "advisory_ids": [advisory.advisory_id],  # type: ignore[attr-defined]
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={"pack_id": pack_id, "success": True, "rating": 1.0},
            )
        return advisory.advisory_id  # type: ignore[attr-defined,no-any-return]

    def _second_writer_after_load(
        self, monkeypatch: pytest.MonkeyPatch, path: Path
    ) -> str:
        """Another process appends a row between the command's load and save.

        Patched at the store constructor the command calls, not at any
        guard: the command gets a real store that really loaded the file,
        and the file really moves on underneath it.
        """
        theirs = self._advisory("written by the other process")

        def _racing_store(store_path: Path) -> AdvisoryStore:
            store = AdvisoryStore(store_path)
            AdvisoryStore(path).put(theirs)  # type: ignore[arg-type]
            return store

        monkeypatch.setattr(analyze, "AdvisoryStore", _racing_store)
        return theirs.advisory_id  # type: ignore[attr-defined,no-any-return]

    def test_effectiveness_exits_store_rather_than_traceback(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Same exit code as the degraded refusal: a cron wrapper branches on it."""
        path = tmp_path / "data" / "stores" / "advisories.json"
        self._seed_scored_advisory(temp_stores, path)
        theirs = self._second_writer_after_load(monkeypatch, path)

        result = runner.invoke(app, ["analyze", "advisory-effectiveness"])

        assert result.exit_code == EXIT_STORE, result.output
        assert "ADVISORY WRITE REFUSED" in result.stdout
        # The refusal names the retry, not just the fact of refusing.
        flat = result.stdout.replace("\n", "")
        assert "trellis analyze advisory-effectiveness --dry-run" in flat
        # The other process's advisory is still there.
        assert AdvisoryStore(path).get(theirs) is not None

    def test_effectiveness_json_stays_parseable(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``--format json`` is a machine contract; a traceback is not one."""
        path = tmp_path / "data" / "stores" / "advisories.json"
        self._seed_scored_advisory(temp_stores, path)
        self._second_writer_after_load(monkeypatch, path)

        result = runner.invoke(
            app, ["analyze", "advisory-effectiveness", "--format", "json"]
        )

        assert result.exit_code == EXIT_STORE, result.output
        payload = json.loads(result.stdout.strip())
        assert payload["status"] == "refused"
        assert payload["code"] == "STALE_STORE_WRITE"
        assert payload["path"] == str(path)

    def test_a_clean_run_is_not_reported_as_refused(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The negative control — no second writer, no refusal."""
        path = tmp_path / "data" / "stores" / "advisories.json"
        self._seed_scored_advisory(temp_stores, path)

        result = runner.invoke(app, ["analyze", "advisory-effectiveness"])

        assert result.exit_code == 0, result.output
        assert "ADVISORY WRITE REFUSED" not in plain(result.stdout)

    def test_generate_advisories_renders_the_refusal_too(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``generate-advisories`` writes through ``put_many`` and can refuse.

        Driven by making the generator raise rather than by racing a real
        one: generation only writes when the window actually yields
        advisories, and a seed engineered to clear the effect-size and
        sample floors would pin the generator's statistics rather than this
        command's handling of a refusal from below. The claim under test is
        the surface's — a refusal arrives rendered, at ``EXIT_STORE``, in both
        formats — and the store's own guard is pinned in
        ``tests/unit/stores/test_advisory_store.py``.
        """
        path = tmp_path / "data" / "stores" / "advisories.json"

        class _RefusingGenerator:
            def __init__(self, *args: object, **kwargs: object) -> None:
                pass

            def generate(self, *, days: int = 30) -> None:
                raise StaleStoreWriteError(
                    _REFUSAL_MESSAGE,
                    store="advisory",
                    path=str(path),
                    recovery="trellis analyze advisory-effectiveness --dry-run",
                )

        monkeypatch.setattr(analyze, "AdvisoryGenerator", _RefusingGenerator)

        text = runner.invoke(app, ["analyze", "generate-advisories"])
        assert text.exit_code == EXIT_STORE, text.output
        assert "ADVISORY WRITE REFUSED" in text.stdout

        json_run = runner.invoke(
            app, ["analyze", "generate-advisories", "--format", "json"]
        )
        assert json_run.exit_code == EXIT_STORE, json_run.output
        payload = json.loads(json_run.stdout.strip())
        assert payload["status"] == "refused"
        assert payload["code"] == "STALE_STORE_WRITE"


class TestAnalyzeHealthStraySection:
    """#574 reaches the operator surface, in both output formats.

    The measurement only pays for itself if someone reads it. The stray
    block renders directly under the citation rate it qualifies, because
    a reader who sees ``69/74 cited (93%)`` has no reason to suspect that
    some of those verdicts reached nothing.
    """

    def _seed(self, registry: StoreRegistry, *, cited: list[str]) -> None:
        event_log = registry.operational.event_log
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="pack_1",
            entity_type="pack",
            payload={
                "injected_item_ids": ["trace:a", "doc:b"],
                "injected_items": [{"item_id": "trace:a"}, {"item_id": "doc:b"}],
            },
        )
        event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="mcp:record_feedback",
            payload={"pack_id": "pack_1", "helpful_item_ids": cited},
        )

    def test_text_names_the_count_the_rate_and_the_shapes(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores, cited=["trace:a", "entity:doc:b", "ghost"])

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        assert "stray 2/3 cited ids (66.7%) were never served" in out
        assert "across 1 pack(s)" in out
        # The shape partition is the actionable half: an operator who sees
        # ``prefix_added`` knows to fix a caller's id spelling, not
        # retrieval.
        assert "1 prefix_added" in out
        assert "1 foreign" in out

    def test_nothing_is_printed_when_every_cited_id_was_served(
        self, temp_stores: StoreRegistry
    ) -> None:
        """A line that always prints is one that stops being read."""
        self._seed(temp_stores, cited=["trace:a", "doc:b"])

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        assert "stray" not in out
        # The surface it qualifies is still there, so this is an absent
        # caveat rather than an absent section.
        assert "of which pack-targeted:" in out

    def test_json_carries_every_stray_field(self, temp_stores: StoreRegistry) -> None:
        self._seed(temp_stores, cited=["trace:a", "entity:doc:b", "ghost"])

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        serve = json.loads(result.stdout)["serve"]
        assert serve["cited_ids"] == 3
        assert serve["stray_cited_ids"] == 2
        assert serve["stray_citation_rate"] == pytest.approx(round(2 / 3, 4))
        assert serve["packs_with_stray_citations"] == 1
        assert serve["stray_citations_by_namespace"] == {"entity": 1, "(none)": 1}
        assert serve["stray_citations_by_shape"] == {"prefix_added": 1, "foreign": 1}
        # The pre-existing rate is reported unchanged beside it: the caller
        # did cite, which is exactly why one number cannot carry both facts.
        assert serve["pack_attribution_rate"] == pytest.approx(1.0)


class TestAnalyzeHealthFailedStrategySection:
    """A failed strategy reaches ``analyze health``; its exception text never does."""

    def _seed(self, registry: StoreRegistry, *, strategy: str = "semantic") -> None:
        event_log = registry.operational.event_log
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id="pack_1",
            entity_type="pack",
            payload={
                "strategy_failures": [
                    {
                        "strategy": strategy,
                        "error_class": "RuntimeError",
                        "message": "synthetic/secret/path.db never-a-real-dsn",
                    }
                ]
            },
        )

    def test_text_warns_with_the_strategy_name_verbatim(
        self, temp_stores: StoreRegistry
    ) -> None:
        # A markup-shaped name must neither crash Rich nor lose its tag text.
        self._seed(temp_stores, strategy="[bold]sem[/x]")

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "WARN" in out
        assert "failed retrieval strategy ([bold]sem[/x]: 1)" in out
        assert "synthetic/secret/path.db" not in out
        assert "RuntimeError" not in out

    def test_json_carries_the_failed_strategy_fields(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores, strategy="graph")

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["status"] == "warn"
        assert any("graph" in reason for reason in payload["reasons"])
        failed = payload["serve"]["failed_strategies"]
        assert failed["packs"] == 1
        assert failed["by_strategy"] == {"graph": 1}
        assert failed["latest_at"] is not None
        # Counts and strategy names only — never the exception text, in
        # either the dedicated block or anywhere else in the payload.
        dumped = result.stdout
        assert "synthetic/secret/path.db" not in dumped
        assert "RuntimeError" not in dumped


class TestAnalyzeHealthMemoryExtraction:
    """A flag-on, extractor-less deployment is named by ``analyze health`` (#987)."""

    def _seed(
        self, registry: StoreRegistry, state: str, reason: str | None = None
    ) -> None:
        registry.operational.event_log.emit(
            EventType.MEMORY_EXTRACTION_STATE,
            source="mcp:memory_extraction",
            payload={"state": state, "reason": reason, "error_type": None},
        )

    def test_text_warns_that_extraction_is_enabled_but_unavailable(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores, "unavailable", "no_llm_client")

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "WARN" in out
        assert "Memory extraction: unavailable (no_llm_client) since" in out
        assert "the most recent extraction-state report says unavailable" in out
        assert "saves on that process are stored without entity/edge extraction" in out

    def test_json_carries_the_state_and_the_warning(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._seed(temp_stores, "unavailable", "no_llm_client")

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["status"] == "warn"
        assert payload["memory_extraction"]["state"] == "unavailable"
        assert payload["memory_extraction"]["reason"] == "no_llm_client"
        assert any("memory extraction" in r for r in payload["reasons"])

    def test_a_deployment_that_never_enabled_it_prints_nothing_about_it(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "Memory extraction" not in plain(result.stdout)

    def test_recovery_clears_the_warning(self, temp_stores: StoreRegistry) -> None:
        self._seed(temp_stores, "unavailable", "no_llm_client")
        self._seed(temp_stores, "available")

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        payload = json.loads(result.stdout)
        assert payload["memory_extraction"]["state"] == "available"
        assert not any("memory extraction" in r for r in payload["reasons"])

    def test_failed_extraction_calls_are_counted_with_their_documents(
        self, temp_stores: StoreRegistry
    ) -> None:
        """#1424: an extractor that was built but whose replies fail is named."""
        self._seed(temp_stores, "available")
        temp_stores.operational.event_log.emit(
            EventType.EXTRACTION_FAILED,
            source="extraction_failure_helper",
            payload={
                "extractor_id": "LLMExtractor",
                "extractor_tier": "llm",
                "failure_kind": "parse_error",
                "source_hint": "save_memory",
                "document_id": "doc-1424",
            },
        )

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["status"] == "warn"
        block = payload["memory_extraction"]
        assert block["failures_by_kind"] == {"parse_error": 1}
        assert block["lost_extractions"] == 1
        assert block["lost_document_ids"] == ["doc-1424"]
        assert any("extraction call(s) failed" in r for r in payload["reasons"])

        text = runner.invoke(app, ["analyze", "health"])
        assert text.exit_code == 0, text.output
        out = " ".join(plain(text.stdout).split())
        assert "1 memory extraction call(s) failed (parse_error 1)" in out


class TestAnalyzeHealthServingBuilds:
    """``analyze health`` names the builds that served packs, and warns on a mix."""

    _OLD: ClassVar[dict[str, str]] = {
        "version": "0.9.1.dev100+gaaaaaaa",
        "commit": "aaaaaaa",
    }
    _NEW: ClassVar[dict[str, str]] = {
        "version": "0.9.1.dev200+gbbbbbbb",
        "commit": "bbbbbbb",
    }

    def _pack(
        self, registry: StoreRegistry, stamp: dict[str, object] | None, *, n: int = 1
    ) -> None:
        event_log = registry.operational.event_log
        for _ in range(n):
            if stamp is None:
                # ``emit`` stamps the writing process, so an unstamped row
                # (an old build, a replayed row) has to be appended whole.
                event_log.append(
                    Event(
                        event_type=EventType.PACK_ASSEMBLED,
                        source="test",
                        entity_type="pack",
                    )
                )
                continue
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_type="pack",
                payload={},
                metadata={"write_provenance": stamp},
            )

    def test_json_carries_the_full_section_for_a_mix(
        self, temp_stores: StoreRegistry
    ) -> None:
        # Emitted in this order, so the old build and the unstamped group both
        # assemble a pack after the new build's first one.
        self._pack(temp_stores, self._OLD)
        self._pack(temp_stores, None)
        self._pack(temp_stores, self._NEW)
        self._pack(temp_stores, self._OLD)
        self._pack(temp_stores, None)
        self._pack(temp_stores, self._NEW)

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        builds = payload["serve"]["serving_builds"]
        assert builds["mixed_builds"] is True
        assert builds["packs"] == 6
        assert {g["label"]: g["packs"] for g in builds["groups"]} == {
            "0.9.1.dev100+gaaaaaaa @ aaaaaaa": 2,
            "0.9.1.dev200+gbbbbbbb @ bbbbbbb": 2,
            "no provenance": 2,
        }
        assert builds["latest_build"] == "0.9.1.dev200+gbbbbbbb @ bbbbbbb"
        assert builds["packs_from_other_builds"] == 2
        assert payload["status"] == "warn"
        assert any(reason.startswith("mixed builds") for reason in payload["reasons"])

    def test_text_prints_a_table_and_the_warning(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._pack(temp_stores, self._OLD)
        self._pack(temp_stores, self._NEW)
        self._pack(temp_stores, self._OLD)
        self._pack(temp_stores, self._NEW)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "Serving builds (UTC): 4 pack(s) from 2 builds" in out
        # A label may fold at its " @ " in a narrow table, so each token is
        # asserted whole rather than the joined label.
        for token in ("0.9.1.dev100+gaaaaaaa", "aaaaaaa", "0.9.1.dev200+gbbbbbbb"):
            assert token in out
        assert "warn mixed builds: 1 of 4 pack(s)" in out

    def test_a_clean_redeploy_prints_both_builds_and_no_warning(
        self, temp_stores: StoreRegistry
    ) -> None:
        # The old build stops before the new one starts: a redeploy, not a mix.
        self._pack(temp_stores, self._OLD, n=3)
        self._pack(temp_stores, self._NEW, n=2)

        text = runner.invoke(app, ["analyze", "health"])
        as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert text.exit_code == as_json.exit_code == 0
        out = " ".join(plain(text.stdout).split())
        assert "Serving builds (UTC): 5 pack(s) from 2 builds" in out
        assert "mixed builds" not in out
        builds = json.loads(as_json.stdout)["serve"]["serving_builds"]
        assert builds["mixed_builds"] is False
        assert builds["packs_from_other_builds"] == 0
        assert len(builds["groups"]) == 2

    def test_one_build_prints_the_table_and_no_warning(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._pack(temp_stores, self._NEW, n=2)

        text = runner.invoke(app, ["analyze", "health"])
        as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert text.exit_code == 0, text.output
        out = " ".join(plain(text.stdout).split())
        assert "Serving builds (UTC): 2 pack(s) from 1 build" in out
        assert "0.9.1.dev200+gbbbbbbb" in out
        assert "mixed builds" not in out
        builds = json.loads(as_json.stdout)["serve"]["serving_builds"]
        assert builds["mixed_builds"] is False
        assert builds["packs_from_other_builds"] == 0

    def test_a_window_with_no_packs_prints_no_table(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "Serving builds" not in plain(result.stdout)

    def test_a_mix_is_a_warning_and_the_exit_code_ignores_the_format(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._pack(temp_stores, self._OLD)
        self._pack(temp_stores, self._NEW)
        self._pack(temp_stores, self._OLD)

        text = runner.invoke(app, ["analyze", "health"])
        as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert text.exit_code == as_json.exit_code == 0
        assert json.loads(as_json.stdout)["status"] == "warn"

    def test_markup_shaped_build_names_survive_rich(
        self, temp_stores: StoreRegistry
    ) -> None:
        # A version is operator-copyable; Rich must neither delete the
        # bracketed text nor read it as a style tag.
        self._pack(temp_stores, {"version": "[bold]1.0[/x]", "commit": "[red]abc"})
        self._pack(temp_stores, self._NEW)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "[bold]1.0[/x] @ [red]abc" in out

    def test_a_stale_stamp_is_marked_in_the_table(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._pack(temp_stores, {**self._OLD, "stamp_stale": True})

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "stale stamp, the commit is what the install metadata said" in out


class TestAnalyzeHealthPrecedentSync:
    """``analyze health`` reports reinstatements whose re-stamp did not land."""

    #: Markup- and emoji-shaped on purpose (#994). Rich deletes ``[x]`` as a
    #: style tag and rewrites ``:fire:`` to a glyph, so an id without them cannot
    #: tell an escaped reason line from a raw one.
    _ID = "precedent://learning/fixture-[x]-:fire:"

    def _reinstate(self, registry: StoreRegistry, **flags: bool) -> None:
        registry.operational.event_log.emit(
            EventType.PRECEDENT_REINSTATED,
            source="mutation_executor",
            entity_id=self._ID,
            entity_type="precedent",
            payload={"target_id": self._ID, "reason": "fixture", **flags},
        )

    def test_json_carries_the_section_and_the_warning(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reinstate(temp_stores, document_sync_failed=True)

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        sync = payload["precedent_sync"]
        assert sync["reinstatements"] == 1
        assert sync["failed_reinstatements"] == 1
        assert sync["document_unresolved"] == [self._ID]
        assert sync["vector_unresolved"] == []
        assert payload["status"] == "warn"
        assert any("document_sync_failed" in r for r in payload["reasons"])

    def test_text_prints_the_counts_and_the_escaped_id(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reinstate(temp_stores, vector_sync_failed=True)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert (
            "Precedent re-stamps: 1/1 reinstatement(s) reported a failed "
            "re-stamp, 0 document / 1 vector still unresolved"
        ) in out
        assert "vector_sync_failed" in out
        assert self._ID in out

    def test_the_exit_code_does_not_depend_on_the_format(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reinstate(temp_stores, document_sync_failed=True)

        text = runner.invoke(app, ["analyze", "health"])
        as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert text.exit_code == as_json.exit_code

    def test_a_window_with_no_reinstatement_prints_no_line(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "Precedent re-stamps" not in plain(result.stdout)


class TestAnalyzeHealthWriteSurfaceTable:
    """Per-surface accept/reject table: operation breakdown + bypass note."""

    def _emit_executed(
        self, registry: StoreRegistry, *, requested_by: str, operation: str
    ) -> None:
        registry.operational.event_log.emit(
            EventType.MUTATION_EXECUTED,
            source="mutation_executor",
            payload={"requested_by": requested_by, "operation": operation},
        )

    def test_multi_operation_surface_gets_a_breakdown_line(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_executed(
            temp_stores, requested_by="mcp:save_experience", operation="trace.ingest"
        )
        for _ in range(2):
            self._emit_executed(
                temp_stores,
                requested_by="mcp:save_experience",
                operation="entity.create",
            )
        # A single-operation surface must NOT get a breakdown line -- only
        # a fan-out across more than one operation is worth naming.
        self._emit_executed(
            temp_stores, requested_by="worker:dbt", operation="trace.ingest"
        )

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        assert "entity.create=2" in out
        assert "trace.ingest=1" in out
        assert "mcp:save_experience by operation" in out
        assert "worker:dbt by operation" not in out

    def test_json_carries_accepted_by_operation(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_executed(
            temp_stores, requested_by="mcp:save_experience", operation="trace.ingest"
        )
        for _ in range(2):
            self._emit_executed(
                temp_stores,
                requested_by="mcp:save_experience",
                operation="entity.create",
            )

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        stats = payload["write"]["by_tool"]["mcp:save_experience"]
        assert stats["accepted_by_operation"] == {
            "trace.ingest": 1,
            "entity.create": 2,
        }

    def test_record_feedback_shows_its_real_accepted_count(
        self, temp_stores: StoreRegistry
    ) -> None:
        """The tool's accept is the ``FEEDBACK_RECORDED`` row it writes as ``mcp``."""
        event_log = temp_stores.operational.event_log
        for _ in range(2):
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="mcp",
                payload={"pack_id": "pack-1", "rating": 0.5},
            )
        event_log.emit(
            EventType.WRITE_REJECTED,
            source="test",
            payload={"tool": "record_feedback", "rejections": []},
        )

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        (row,) = [line for line in out.splitlines() if "mcp:record_feedback" in line]
        cells = [cell.strip() for cell in row.strip("│ ").split("│")]
        assert cells[:3] == ["mcp:record_feedback", "2", "1"]
        assert "bypass" not in out
        assert "accepted=0" not in out

    def test_feedback_from_another_source_is_not_this_surfaces_accept(
        self, temp_stores: StoreRegistry
    ) -> None:
        """The REST and CLI routes emit the same event type under other sources."""
        temp_stores.operational.event_log.emit(
            EventType.FEEDBACK_RECORDED,
            source="feedback.record",
            payload={"pack_id": "pack-1", "rating": 0.5},
        )

        result = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert "mcp:record_feedback" not in payload["write"]["by_tool"]

    def test_a_non_bypass_surface_gets_no_pointer_note(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._emit_executed(
            temp_stores, requested_by="worker:dbt", operation="trace.ingest"
        )

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "bypass" not in plain(result.stdout)

    def test_answers_without_writing_are_named_under_the_table(
        self, temp_stores: StoreRegistry
    ) -> None:
        for _ in range(3):
            temp_stores.operational.event_log.emit(
                EventType.WRITE_NOOP,
                source="mcp:save_memory",
                payload={"tool": "save_memory", "reason": "exact_duplicate"},
            )

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "3 answered without writing" in out
        assert (
            "mcp:save_memory: 3 call(s) answered success without writing "
            "(duplicates), counted as attempts but not as accepted"
        ) in out


def _append_backdated(
    registry: StoreRegistry,
    event_type: EventType,
    source: str,
    payload: dict[str, object],
    *,
    age_s: float,
) -> None:
    registry.operational.event_log.append(
        Event(
            event_type=event_type,
            source=source,
            occurred_at=datetime.now(UTC) - timedelta(seconds=age_s),
            payload=payload,
        )
    )


class TestAnalyzeHealthRecoveryAndTaxonomyPrinting:
    """The two sections an operator reads to tell a fixable payload from a dead one."""

    #: Past the window a tracked rejection waits in, so none of them is pending.
    _SETTLED = RECOVERY_WINDOW_SECONDS + 60

    def _reject(
        self,
        registry: StoreRegistry,
        *,
        age_s: float,
        loc: str = "item_ids",
        tracked: bool = True,
    ) -> None:
        payload: dict[str, object] = {
            "tool": "record_feedback",
            "rejections": [{"kind": "extra_forbidden", "loc": loc}],
        }
        if tracked:
            payload["recovery_window_s"] = RECOVERY_WINDOW_SECONDS
        _append_backdated(
            registry,
            EventType.WRITE_REJECTED,
            "mcp:record_feedback",
            payload,
            age_s=age_s,
        )

    def _recover(self, registry: StoreRegistry, *, age_s: float) -> None:
        _append_backdated(
            registry,
            EventType.WRITE_RECOVERED,
            "mcp:record_feedback",
            {
                "tool": "record_feedback",
                "rejected_attempts": 1,
                "window_s": RECOVERY_WINDOW_SECONDS,
            },
            age_s=age_s,
        )

    def test_a_settled_recovery_share_is_printed_with_its_note(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=self._SETTLED + 30)
        self._reject(temp_stores, age_s=self._SETTLED + 20)
        self._recover(temp_stores, age_s=self._SETTLED + 10)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert (
            "recovered: 1/2 tracked boundary rejections followed by an "
            "accepted call (50%)"
        ) in out
        assert "either side of the truth" in out
        assert "more still inside the window" not in out

    def test_a_rejection_still_inside_the_window_is_named_and_not_rated(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=self._SETTLED + 20)
        self._recover(temp_stores, age_s=self._SETTLED + 10)
        self._reject(temp_stores, age_s=5)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert (
            "recovered: 1/1 tracked boundary rejections followed by an "
            "accepted call (100%), 1 more still inside the window"
        ) in out

    def test_only_pending_rejections_are_not_yet_measurable(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=5)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert (
            "recovered: not measurable yet, 1 tracked boundary rejection(s) "
            "still inside the window"
        ) in out
        assert "followed by an accepted call" not in out

    def test_no_tracked_rejection_prints_no_recovery_line(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=self._SETTLED, tracked=False)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "recovered:" not in plain(result.stdout)

    def test_the_note_is_printed_as_text_and_not_as_markup(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Whatever the note says, the printer must not read it as Rich markup."""
        monkeypatch.setattr(
            write_health,
            "RECOVERY_APPROXIMATION_NOTE",
            "see [bold]this[/bold] and [red]that[/red] :warning: {window}",
        )
        self._reject(temp_stores, age_s=self._SETTLED + 30)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = " ".join(plain(result.stdout).split())
        assert "see [bold]this[/bold] and [red]that[/red] :warning:" in out

    def test_the_taxonomy_header_says_it_counts_error_elements(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=self._SETTLED)

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        out = plain(result.stdout)
        assert "Boundary rejection taxonomy (error elements, not calls):" in out
        assert "extra_forbidden@item_ids" in out

    def test_a_taxonomy_row_prints_a_bracketed_location_literally(
        self, temp_stores: StoreRegistry
    ) -> None:
        """``[red]steps[/red]`` is a location, not a style; Rich would eat it."""
        self._reject(temp_stores, age_s=self._SETTLED, loc="[red]steps[/red]")

        result = runner.invoke(app, ["analyze", "health"])

        assert result.exit_code == 0, result.output
        assert "extra_forbidden@[red]steps[/red]" in plain(result.stdout)

    def test_the_exit_code_does_not_depend_on_the_format(
        self, temp_stores: StoreRegistry
    ) -> None:
        self._reject(temp_stores, age_s=self._SETTLED, loc="[red]steps[/red]")

        text = runner.invoke(app, ["analyze", "health"])
        as_json = runner.invoke(app, ["analyze", "health", "--format", "json"])

        assert text.exit_code == as_json.exit_code


class TestGenerateAdvisoriesQueryFilter:
    """#960 — the QUERY filter is visible, and tunable, from the command."""

    def test_json_reports_what_each_rule_withheld_and_retired(self) -> None:
        result = runner.invoke(
            app, ["analyze", "generate-advisories", "--format", "json"]
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["query_keywords_withheld"] == {
            "stop_list": 0,
            "document_frequency": 0,
        }
        assert data["query_rows_retired"] == {
            "stop_list": 0,
            "document_frequency": 0,
            "unnormalised_keyword": 0,
        }
        assert data["query_rows_unretired"] == 0
        # Off by default, and said so rather than left as a bare null.
        assert data["query_keyword_df_ceiling"] is None
        assert data["query_keyword_df_rule"] == "off"
        assert data["query_keyword_df_preview"] is None

    def test_text_says_the_frequency_rule_is_off(self) -> None:
        result = runner.invoke(app, ["analyze", "generate-advisories"])

        assert result.exit_code == 0, result.output
        assert "Document-frequency rule: off" in plain(result.stdout)

    def test_the_suggested_ceiling_is_accepted(self) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "generate-advisories",
                "--max-keyword-df",
                "0.25",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        # No packs in the fixture store, so a set ceiling has nothing to enforce on.
        assert data["query_keyword_df_rule"] == "stood_down"

    @pytest.mark.parametrize("bad", ["0", "-0.1", "1.5", "nan"])
    def test_a_ceiling_outside_the_open_unit_interval_is_a_usage_error(
        self, bad: str
    ) -> None:
        result = runner.invoke(
            app,
            [
                "analyze",
                "generate-advisories",
                "--max-keyword-df",
                bad,
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 2, result.output
        assert "--max-keyword-df" in plain(result.output)
