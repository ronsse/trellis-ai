"""Tests for ``trellis worker`` — config plumbing for tier-1 auto-promotion.

The store-touching behaviour of ``worker tune`` is exercised end-to-end in
``tests/unit/learning/tuners/test_auto_promote.py`` (the library it calls).
These tests pin the CLI-side contract: the ``learning.auto_promote`` config
section parses correctly, is absent-safe (disabled default), rejects
malformed input loudly, and never weakens the gate below the manual floor.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import MagicMock

import pytest
import typer
from structlog.testing import capture_logs
from typer.testing import CliRunner

from tests.cli_output import assert_coloured, force_colour, plain
from tests.document_recency import fake_document_clock
from tests.recovery_command import expected_recovery
from tests.structlog_isolation import clear_cached_logger_proxies
from trellis.core.vector_metadata import vector_metadata_diverges
from trellis.errors import BackendNotInstalledError
from trellis.llm import LLMResponse, Message
from trellis.llm.routing import LLMConsumer
from trellis.logging import configure_stderr_logging
from trellis.ops.capture_health import check_capture_health, is_capture_surface
from trellis.ops.write_health import WriteHealthReport, summarize_write_health
from trellis.schemas.advisory import (
    Advisory,
    AdvisoryCategory,
    AdvisoryEvidence,
    AdvisoryStatus,
)
from trellis.schemas.enums import OutcomeStatus, TraceSource
from trellis.schemas.trace import Outcome, Trace, TraceContext
from trellis.stores.advisory_source import (
    ADVISORY_FILENAME,
    ADVISORY_WRITER_SURFACE,
)
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis.stores.settings_store import SettingsStore, resolve_settings_path
from trellis_cli import worker
from trellis_cli.exit_codes import EXIT_STORE
from trellis_cli.main import app, worker_app
from trellis_cli.stores import _get_registry, _reset_registry
from trellis_workers.session_capture import sweep as capture_sweep
from trellis_workers.session_capture.models import CaptureReport

if TYPE_CHECKING:
    from click.testing import Result

runner = CliRunner()


def _write_config(config_dir: Path, body: str) -> None:
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / worker.CONFIG_FILENAME).write_text(body, encoding="utf-8")


@pytest.fixture
def config_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path))
    return tmp_path


# ---------------------------------------------------------------------------
# Shared fixtures + stubs for the WP3 curate / enrich / mine-precedents tests.
# These point the CLI store getters at temp SQLite stores (same pattern as
# tests/unit/cli/test_analyze.py) and provide canned LLM clients.
# ---------------------------------------------------------------------------


@pytest.fixture
def temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    """Point CLI stores at a temp directory and return the registry."""
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    _reset_registry()
    return StoreRegistry(stores_dir=stores_dir)


def _seed_promote_signal(
    registry: StoreRegistry,
    *,
    item_id: str = "wc:doc:helpful",
    rounds: int = 3,
) -> None:
    """Emit ``rounds`` graded packs marking ``item_id`` helpful + successful.

    Produces both the learning-observation signal and the noise/effectiveness
    signal the curate cycle consumes.
    """
    event_log = registry.operational.event_log
    for i in range(rounds):
        pack_id = f"wc-pack-{i}"
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "intent": "test intent",
                "domain": "wc-test",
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


class _StubLLM:
    """LLMClient stub returning a canned ``LLMResponse``."""

    def __init__(self, content: str) -> None:
        self._content = content

    async def generate(
        self,
        *,
        messages: list[Message],
        temperature: float = 0.3,
        max_tokens: int = 500,
        model: str | None = None,
    ) -> LLMResponse:
        return LLMResponse(content=self._content, model=model or "test-model")


def _make_feedback(*, outcome: str, items: list[str]):
    """Build a minimal PackFeedback for the JSONL audit log."""
    from trellis.feedback.models import PackFeedback

    return PackFeedback(
        run_id="run-1",
        phase="execute",
        intent="test intent",
        outcome=outcome,
        items_served=items,
    )


_CURATE_KEPT = "wc:doc:kept"
_CURATE_NOISY = "wc:doc:noisy"
#: A second real document, admitted and written alongside ``_CURATE_NOISY``
#: so the written and refused counts differ (2 vs 1) and a mutant that
#: swaps them, or inverts the dry-run predicate, fails on the count
#: itself rather than only incidentally on another assertion.
_CURATE_NOISY_2 = "wc:doc:noisy2"
#: A trace id, never put into the document store, used by
#: ``test_live_run_separates_written_from_refused_not_document`` to stand
#: in for an id the demotion gate admits on citation evidence alone
#: (#833).
_CURATE_PHANTOM = "wc:trace:phantom"
_CURATE_FINDINGS = frozenset(
    {"NoiseTagsApplied", "AdvisoryCycleReport", "LearningCandidatesReport"}
)


def _seed_curate_signal(registry: StoreRegistry) -> None:
    """Seed a store on which a live curate cycle writes in every stage.

    Five successful packs serve both docs and cite the noisy one unhelpful;
    five failed packs serve the noisy one alone. On this store a live cycle
    noise-tags the noisy doc, changes the advisory file, writes both review
    files and records one finding per stage, so a dry run that leaves each
    of them alone is evidence rather than an empty fixture.
    """
    event_log = registry.operational.event_log
    for outcome, served in (
        ("success", [_CURATE_KEPT, _CURATE_NOISY]),
        ("failure", [_CURATE_NOISY]),
    ):
        for i in range(5):
            pack_id = f"wc-curate-{outcome}-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "wc-curate",
                    "domain": "wc-test",
                    "injected_item_ids": served,
                    "injected_items": [
                        {
                            "item_id": item_id,
                            "item_type": "document",
                            "rank": rank,
                            "strategy_source": "document",
                        }
                        for rank, item_id in enumerate(served)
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
                    "run_id": f"wc-run-{outcome}-{i}",
                    "intent_family": "wc-curate",
                    "outcome": outcome,
                    "success": outcome == "success",
                    "helpful_item_ids": [_CURATE_KEPT] if outcome == "success" else [],
                    "unhelpful_item_ids": [_CURATE_NOISY],
                },
            )
    registry.knowledge.document_store.put(
        _CURATE_NOISY,
        "noisy test content",
        {"content_tags": {"signal_quality": "standard"}},
    )


def _seed_second_noisy_document(registry: StoreRegistry, pack_prefix: str) -> None:
    """Seed a second real document the gate admits and the writer resolves.

    Mirrors ``_seed_curate_signal``'s evidence shape for ``_CURATE_NOISY``
    but for ``_CURATE_NOISY_2``, so a live or dry curate cycle alongside a
    refused non-document id writes (or previews) two documents, not one.
    """
    event_log = registry.operational.event_log
    for i in range(5):
        pack_id = f"{pack_prefix}-{i}"
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "intent": "test intent",
                "intent_family": "wc-curate",
                "domain": "wc-test",
                "injected_item_ids": [_CURATE_NOISY_2],
                "injected_items": [
                    {
                        "item_id": _CURATE_NOISY_2,
                        "item_type": "document",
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
                "run_id": f"{pack_prefix}-run-{i}",
                "intent_family": "wc-curate",
                "outcome": "failure",
                "success": False,
                "helpful_item_ids": [],
                "unhelpful_item_ids": [_CURATE_NOISY_2],
            },
        )
    registry.knowledge.document_store.put(
        _CURATE_NOISY_2,
        "second noisy test content",
        {"content_tags": {"signal_quality": "standard"}},
    )


_ENTITY_GOOD = "wc:ent:good"


def _seed_entity_correlation_signal(registry: StoreRegistry) -> None:
    """Seed packs that only clear the advisory gate below the module default.

    ``wc:ent:good`` appears in 3 successful packs (rate_with=1.0); 3 more
    packs without it all fail (rate_without=0.0, baseline 0 -> effect
    1.0, comfortably above the 0.15 default floor). ``AdvisoryGenerator``
    refuses both arms below ``min_sample_size`` packs
    (``_supported_effect``), so at the module default (5) neither the
    3-pack presence arm nor the 3-pack comparison arm qualifies; an
    override of 3 lets both through.
    """
    event_log = registry.operational.event_log
    for i in range(3):
        pack_id = f"wc-ent-with-{i}"
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "intent": "test intent",
                "domain": "wc-test",
                "injected_item_ids": [_ENTITY_GOOD],
                "injected_items": [
                    {
                        "item_id": _ENTITY_GOOD,
                        "item_type": "document",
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
                "outcome": "success",
                "success": True,
                "helpful_item_ids": [_ENTITY_GOOD],
            },
        )
    for i in range(3):
        pack_id = f"wc-ent-without-{i}"
        event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="test",
            entity_id=pack_id,
            entity_type="pack",
            payload={
                "intent": "test intent",
                "domain": "wc-test",
                "injected_item_ids": [f"wc:ent:other{i}"],
                "injected_items": [
                    {
                        "item_id": f"wc:ent:other{i}",
                        "item_type": "document",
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
                "outcome": "failure",
                "success": False,
                "helpful_item_ids": [],
            },
        )


def _graph_shape(registry: StoreRegistry) -> dict[str, int]:
    """Current nodes counted by type, plus the edge total under ``"edges"``."""
    graph = registry.knowledge.graph_store
    shape = {"edges": graph.count_edges()}
    for node in graph.query(limit=1000):
        shape[node["node_type"]] = shape.get(node["node_type"], 0) + 1
    return shape


def _file_state(path: Path) -> bytes | None:
    """``path``'s bytes, or ``None`` while it does not exist."""
    return path.read_bytes() if path.exists() else None


# ---------------------------------------------------------------------------
# worker_app moved here from main; tune is its sole subcommand today.
# ---------------------------------------------------------------------------


def test_worker_app_exposes_tune() -> None:
    names = {
        cmd.name or cmd.callback.__name__ for cmd in worker_app.registered_commands
    }
    assert "tune" in names


def test_main_imports_worker_app_from_module() -> None:
    # worker_app on main is the same object defined in trellis_cli.worker.
    assert worker_app is worker.worker_app


# ---------------------------------------------------------------------------
# Config absent => disabled default (global default OFF).
# ---------------------------------------------------------------------------


def test_absent_config_yields_disabled_policy(config_dir: Path) -> None:
    policy = worker._build_auto_promote_policy()
    assert policy.enabled is False
    # Still armed with monitoring, still stricter than manual.
    assert policy.post_promotion.auto_demote is True
    assert policy.min_sample_size >= 30


def test_section_absent_yields_disabled_policy(config_dir: Path) -> None:
    _write_config(config_dir, "learning:\n  scoring:\n    foo: 1\n")
    policy = worker._build_auto_promote_policy()
    assert policy.enabled is False


# ---------------------------------------------------------------------------
# Config present and well-formed.
# ---------------------------------------------------------------------------


def test_enabled_config_parses(config_dir: Path) -> None:
    _write_config(
        config_dir,
        "learning:\n"
        "  auto_promote:\n"
        "    enabled: true\n"
        "    min_sample_size: 50\n"
        "    min_effect_size: 0.30\n"
        "    post_min_samples: 40\n"
        "    post_regression_threshold: 0.15\n"
        "    post_lookback_days: 14\n",
    )
    policy = worker._build_auto_promote_policy()
    assert policy.enabled is True
    assert policy.min_sample_size == 50
    assert policy.min_effect_size == 0.30
    assert policy.post_promotion.min_samples_post_promote == 40
    assert policy.post_promotion.regression_threshold == 0.15
    assert policy.post_promotion.lookback_window.days == 14
    assert policy.post_promotion.auto_demote is True


def test_partial_config_uses_defaults(config_dir: Path) -> None:
    _write_config(config_dir, "learning:\n  auto_promote:\n    enabled: true\n")
    policy = worker._build_auto_promote_policy()
    assert policy.enabled is True
    assert policy.min_sample_size == 30  # default
    assert policy.min_effect_size == 0.25  # default


# ---------------------------------------------------------------------------
# Loud on malformed input.
# ---------------------------------------------------------------------------


def test_unknown_key_rejected(config_dir: Path) -> None:
    _write_config(
        config_dir,
        "learning:\n  auto_promote:\n    enabled: true\n    bogus: 1\n",
    )
    with pytest.raises(typer.BadParameter, match="unknown key"):
        worker._build_auto_promote_policy()


def test_non_bool_enabled_rejected(config_dir: Path) -> None:
    _write_config(config_dir, "learning:\n  auto_promote:\n    enabled: yesplease\n")
    with pytest.raises(typer.BadParameter, match="true/false"):
        worker._build_auto_promote_policy()


def test_non_numeric_threshold_rejected(config_dir: Path) -> None:
    _write_config(
        config_dir,
        "learning:\n  auto_promote:\n    min_effect_size: abc\n",
    )
    with pytest.raises(typer.BadParameter, match="not a number"):
        worker._build_auto_promote_policy()


def test_section_not_mapping_rejected(config_dir: Path) -> None:
    _write_config(config_dir, "learning:\n  auto_promote: 7\n")
    with pytest.raises(typer.BadParameter, match="must be a mapping"):
        worker._build_auto_promote_policy()


def test_looser_than_manual_rejected_via_exit(config_dir: Path) -> None:
    # min_sample_size below the manual floor (5) must be rejected — the
    # AutoPromotePolicy constructor raises ValueError, surfaced as Exit.
    _write_config(
        config_dir,
        "learning:\n  auto_promote:\n    enabled: true\n    min_sample_size: 2\n",
    )
    with pytest.raises(typer.Exit):
        worker._build_auto_promote_policy_or_exit()


@pytest.mark.parametrize("raw", ["inf", "1e999", "nan"])
def test_non_finite_env_threshold_rejected_via_exit_not_overflow(
    config_dir: Path, monkeypatch: pytest.MonkeyPatch, raw: str
) -> None:
    # A non-finite TRELLIS_AUTO_PROMOTE_MIN_SAMPLE_SIZE must surface the
    # same clean typer.Exit every other malformed config value gets here
    # — never an uncaught OverflowError escaping past the
    # `except ValueError` in _build_auto_promote_policy_or_exit.
    monkeypatch.setenv("TRELLIS_AUTO_PROMOTE_MIN_SAMPLE_SIZE", raw)
    with pytest.raises(typer.Exit):
        worker._build_auto_promote_policy_or_exit()


def test_invalid_env_threshold_message_is_value_free(
    config_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # `worker tune`'s message used to interpolate str(exc), which embeds
    # the raw rejected value (e.g. "not a number: '<raw>'"). Plant a
    # secret-shaped value and assert it never reaches the printed message
    # — only the exception type name may appear.
    secret = "SEKRETtune0d0d"  # noqa: S105 - synthetic test placeholder, not a credential
    monkeypatch.setenv("TRELLIS_AUTO_PROMOTE_MIN_SAMPLE_SIZE", secret)
    with pytest.raises(typer.Exit):
        worker._build_auto_promote_policy_or_exit()
    captured = capsys.readouterr()
    assert secret not in captured.out
    assert secret not in captured.err
    assert "ValueError" in captured.out


# ===========================================================================
# worker curate — full cycle (WP3)
# ===========================================================================


class TestWorkerCurate:
    def test_curation_cycle_requires_an_explicit_vector_store(self) -> None:
        """``vector_store`` must have no default — omission has to be loud.

        #381: the nightly cron is the only *automated* demotion path, and
        it called ``run_effectiveness_feedback`` without a vector store for
        the whole life of #338's fix. Every tag it wrote reached the
        document store and no vector row, so the semantic axis — 65% of
        injected tokens — kept serving the pre-demotion snapshot.

        A default of ``None`` is what made that omission invisible, so the
        parameter is required keyword-only. ``None`` remains a legal
        *value* (a deployment may have no vector store); what is not legal
        is declining to say. This test exists so the next person who hits
        the ``TypeError`` fixes the call site rather than the signature.
        """
        import inspect

        params = inspect.signature(worker.run_curation_cycle).parameters
        assert "vector_store" in params, (
            "run_curation_cycle must accept a vector_store — without it the "
            "nightly demotion cannot reach the semantic axis (#381)"
        )
        vector_store = params["vector_store"]
        assert vector_store.kind is inspect.Parameter.KEYWORD_ONLY
        assert vector_store.default is inspect.Parameter.empty, (
            "vector_store must not default to None — that is exactly how "
            "#381 stayed invisible. Pass resolve_vector_store(registry), or "
            "an explicit None on a deployment that has no vector store."
        )

    def test_worker_app_exposes_new_subcommands(self) -> None:
        names = {
            cmd.name or cmd.callback.__name__ for cmd in worker_app.registered_commands
        }
        assert {"curate", "enrich", "mine-precedents", "capture-sessions"} <= names

    def test_full_cycle_happy_path(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        _seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            ["worker", "curate", "--output-dir", str(out_dir), "--format", "json"],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "ok"
        assert data["dry_run"] is False
        assert data["learning_observations"] >= 3
        assert data["learning_candidates"] >= 1
        # Promote-half artifacts are written for human review.
        assert data["candidates_path"] is not None
        assert Path(data["candidates_path"]).exists()
        # Promotion-ready digest (#845): this seed's one candidate has 3
        # helpful citations and 0 unhelpful, so it is promotion-ready end
        # to end through the real JSON CLI payload, not just the unit
        # tests on the pure digest builder.
        promotion_ready = data["learning_promotion_ready"]
        assert promotion_ready["count"] == 1
        assert len(promotion_ready["top"]) == 1
        top_row = promotion_ready["top"][0]
        assert top_row["helpful_count"] == 3
        assert top_row["times_served"] == 3
        assert top_row["success_rate"] == 1.0
        # The item ("wc:doc:helpful") was only ever referenced in event
        # payloads, never put into the document store, so the
        # readable-name fallback can't resolve it and the bare item id
        # survives in the name.
        assert top_row["precedent_name"].endswith("wc:doc:helpful")
        candidates_payload = json.loads(Path(data["candidates_path"]).read_text())
        assert candidates_payload["promotion_ready"] == promotion_ready
        assert Path(data["decisions_path"]).exists()
        assert data["skipped_stages"] == []

    def test_full_cycle_emits_curate_cycle_completed_event(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A live cycle leaves a durable, API-readable health record.

        Before this, the cycle's only record was a structlog line a cron
        wrapper piped to a host-only log file the API container cannot
        read. ``GET /admin/loops`` and every other API-side reader can
        only see what the EventLog carries.
        """
        _seed_promote_signal(temp_stores)
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())

        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.CURATE_CYCLE_COMPLETED, limit=10
        )
        assert len(events) == 1, "exactly one cycle ran, so exactly one event"
        payload = events[0].payload
        assert payload["status"] == data["status"]
        assert payload["learning_candidates"] == data["learning_candidates"]
        assert payload["noise_tagged"] == data["noise_tagged"]
        assert payload["advisories_generated"] == data["advisories_generated"]
        assert payload["skipped_stages"] == data["skipped_stages"]
        assert isinstance(payload["duration_seconds"], float)
        assert payload["duration_seconds"] >= 0
        # emit() stamps write_provenance on every event; the brief names
        # it explicitly as one of the counters a reader should get for
        # free rather than this test re-deriving it.
        assert "write_provenance" in events[0].metadata

    def test_text_surface_singular_candidate_wording(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """One promotion-ready candidate reads as singular, not '1 candidates'."""
        _seed_promote_signal(temp_stores)

        result = runner.invoke(
            app, ["worker", "curate", "--output-dir", str(tmp_path / "review")]
        )

        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "1 candidate promotion-ready" in rendered
        assert "1 candidates" not in rendered

    def test_full_cycle_names_title_less_candidate_from_its_document(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        # The nightly path must hand its document store to the artifact
        # write (#845): a title-less candidate whose item resolves carries
        # the readable name into the digest and the decisions template.
        temp_stores.knowledge.document_store.put(
            "wc:doc:named",
            "---\nkind: note\n---\n# Readable Doc Heading\n\nBody line.",
            {},
        )
        _seed_promote_signal(temp_stores, item_id="wc:doc:named")
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            ["worker", "curate", "--output-dir", str(out_dir), "--format", "json"],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        top_row = data["learning_promotion_ready"]["top"][0]
        name = top_row["precedent_name"]
        assert name.endswith(":: Readable Doc Heading"), name
        decisions = json.loads(Path(data["decisions_path"]).read_text("utf-8"))
        by_id = {d["candidate_id"]: d["promotion_name"] for d in decisions["decisions"]}
        assert by_id[top_row["candidate_id"]] == name

    def test_skip_noise_tags(self, tmp_path: Path, temp_stores: StoreRegistry) -> None:
        _seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--skip-noise-tags",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert "noise_tags" in data["skipped_stages"]
        assert data["noise_tagged"] == 0
        # Other stages still ran.
        assert data["learning_candidates"] >= 1

    def test_skip_advisories(self, tmp_path: Path, temp_stores: StoreRegistry) -> None:
        _seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--skip-advisories",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert "advisories" in data["skipped_stages"]
        assert data["advisories_generated"] == 0

    def test_skip_learning(self, tmp_path: Path, temp_stores: StoreRegistry) -> None:
        _seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--skip-learning",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert "learning" in data["skipped_stages"]
        assert data["learning_candidates"] == 0
        assert data["candidates_path"] is None
        # No artifacts written when the learning stage is skipped.
        assert not (out_dir / "intent_learning_candidates.json").exists()

    @pytest.mark.parametrize("output_format", ["json", "text"])
    @pytest.mark.parametrize(
        ("meta_args", "graph_after"),
        [
            # Each stage that runs records its Activity: a curate dry run
            # passes ``dry_run=False`` to the wrapper on purpose (#663).
            # No stage records a finding.
            ([], {"edges": 2, "Agent": 1, "Activity": 2}),
            # The documented way to a dry run that writes nothing at all.
            (["--no-meta-trace"], {"edges": 0}),
        ],
        ids=["meta-trace", "no-meta-trace"],
    )
    def test_dry_run_writes_no_finding_and_nothing_else(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        output_format: str,
        meta_args: list[str],
        graph_after: dict[str, int],
    ) -> None:
        """``--dry-run`` writes nothing but the meta-Activities its help names.

        It recorded a ``NoiseTagsApplied`` and a ``LearningCandidatesReport``
        finding for tags and review files it never wrote. A live cycle on
        this seed writes in every stage (pinned by
        ``test_live_run_keeps_meta_trace_and_reconcile``), so the graph,
        advisory, document and review-file checks below each have something
        to catch. The event count is only a guard: a live cycle on this seed
        emits no event either.
        """
        _seed_curate_signal(temp_stores)
        out_dir = tmp_path / "review"
        advisory_path = Path(temp_stores.stores_dir) / ADVISORY_FILENAME
        events_before = temp_stores.operational.event_log.count()
        advisories_before = _file_state(advisory_path)
        noisy_before = temp_stores.knowledge.document_store.get(_CURATE_NOISY)

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--dry-run",
                *meta_args,
                "--format",
                output_format,
            ],
        )

        assert result.exit_code == 0, result.output
        if output_format == "json":
            data = json.loads(result.stdout.strip())
            assert data["dry_run"] is True
            # Advisories are skipped wholesale in dry-run (they mutate the store).
            assert "advisories" in data["skipped_stages"]
            assert data["candidates_path"] is None
            # A live run would have tagged and written candidates here.
            assert data["noise_tagged"] >= 1
            assert data["learning_candidates"] >= 1
        assert _graph_shape(temp_stores) == graph_after
        assert temp_stores.operational.event_log.count() == events_before
        assert _file_state(advisory_path) == advisories_before
        assert temp_stores.knowledge.document_store.get(_CURATE_NOISY) == noisy_before
        assert not out_dir.exists()

    def test_reconcile_first_backfills(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        # Write a pack_feedback.jsonl row that is NOT yet in the event log.
        from trellis.feedback.recording import record_feedback

        data_dir = Path(temp_stores.stores_dir).parent
        record_feedback(
            _make_feedback(outcome="success", items=["x"]),
            log_dir=data_dir,
        )
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--reconcile-first",
                "--skip-advisories",
                "--skip-learning",
                "--skip-noise-tags",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        # The reconcile pass should have emitted the missing FEEDBACK_RECORDED.
        fb_events = temp_stores.operational.event_log.get_events(
            event_type=EventType.FEEDBACK_RECORDED, limit=10
        )
        assert len(fb_events) >= 1

    @staticmethod
    def _invoke_curate(out_dir: Path) -> Result:
        """Run one reconcile-first curate cycle with the analyses skipped."""
        return runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--reconcile-first",
                "--skip-advisories",
                "--skip-learning",
                "--skip-noise-tags",
                "--format",
                "json",
            ],
        )

    def test_reconcile_first_backfills_stores_feedback_dir(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The MCP / REST surfaces write to ``<stores_dir>/feedback``.

        Rows landing there are the common case in a live deployment, so
        the cycle has to scan that directory and not only ``<data_dir>``.
        """
        from trellis.feedback.recording import feedback_log_dir, record_feedback

        registry = _get_registry()
        assert registry.stores_dir is not None
        record_feedback(
            _make_feedback(outcome="success", items=["x"]),
            log_dir=feedback_log_dir(registry.stores_dir),
        )
        result = self._invoke_curate(tmp_path / "review")
        assert result.exit_code == 0, result.output
        fb_events = temp_stores.operational.event_log.get_events(
            event_type=EventType.FEEDBACK_RECORDED, limit=10
        )
        assert len(fb_events) == 1

    def test_reconcile_first_honours_config_yaml_data_dir(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """``config.yaml``'s ``data_dir`` beats ``$TRELLIS_DATA_DIR``.

        ``trellis admin init --data-dir`` always writes that key, and
        ``StoreRegistry.from_config_dir`` lets it override the
        environment — so the writers land the row under the *config's*
        stores dir. A worker that re-derived the path from the
        environment would scan an empty directory and log a clean no-op,
        which is indistinguishable from "there was nothing to do".
        """
        from trellis.feedback.recording import feedback_log_dir, record_feedback

        custom_data = tmp_path / "custom-data"
        (custom_data / "stores").mkdir(parents=True)
        config_dir = tmp_path / "config"
        config_dir.mkdir(parents=True, exist_ok=True)
        (config_dir / "config.yaml").write_text(
            f"data_dir: {custom_data}\n", encoding="utf-8"
        )
        _reset_registry()

        registry = _get_registry()
        # Precondition: the two derivations genuinely disagree, so the
        # assertion below can actually fail if the worker uses the wrong one.
        assert registry.stores_dir == custom_data / "stores"
        assert registry.stores_dir != Path(str(temp_stores.stores_dir))

        record_feedback(
            _make_feedback(outcome="success", items=["x"]),
            log_dir=feedback_log_dir(registry.stores_dir),
        )
        result = self._invoke_curate(tmp_path / "review")
        assert result.exit_code == 0, result.output
        fb_events = registry.operational.event_log.get_events(
            event_type=EventType.FEEDBACK_RECORDED, limit=10
        )
        assert len(fb_events) == 1

    def test_reconcile_first_recovers_pack_association(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A replayed row keeps the pack it was recorded against.

        The MCP/REST writers stamp ``metadata['pack_id']`` precisely so a
        soft-failed emit can be replayed with the association the
        advisory/effectiveness joins need.
        """
        from trellis.feedback.models import PackFeedback
        from trellis.feedback.recording import feedback_log_dir, record_feedback

        registry = _get_registry()
        assert registry.stores_dir is not None
        record_feedback(
            PackFeedback.from_agent_signal(
                run_id="pack-assoc", rating=0.3, pack_id="pack-assoc"
            ),
            log_dir=feedback_log_dir(registry.stores_dir),
        )
        result = self._invoke_curate(tmp_path / "review")
        assert result.exit_code == 0, result.output
        (event,) = temp_stores.operational.event_log.get_events(
            event_type=EventType.FEEDBACK_RECORDED, limit=10
        )
        assert event.entity_id == "pack-assoc"
        assert event.entity_type == "pack"
        assert event.payload["pack_id"] == "pack-assoc"
        assert event.payload["rating"] == 0.3

    @pytest.mark.parametrize("output_format", ["json", "text"])
    @pytest.mark.parametrize(
        "loop_args", [[], ["--interval", "60"]], ids=["one-shot", "interval"]
    )
    def test_dry_run_refuses_reconcile_first(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        output_format: str,
        loop_args: list[str],
    ) -> None:
        """``--dry-run --reconcile-first`` exits 2 before anything is written.

        Reconcile emits a ``FEEDBACK_RECORDED`` event per feedback row the
        EventLog lacks, which is a write the dry run promises not to make.
        The ``--interval`` path reconciles before its first cycle too, so
        the refusal must sit above both.
        """
        from trellis.feedback.recording import feedback_log_dir, record_feedback

        def _no_loop(*_args: object, **_kwargs: object) -> None:
            msg = "the refusal must come before the loop"
            raise AssertionError(msg)

        # Also keeps the pre-fix run from sleeping in the loop forever.
        monkeypatch.setattr(worker, "_run_curate_loop", _no_loop)
        log_dir = feedback_log_dir(Path(temp_stores.stores_dir))
        record_feedback(_make_feedback(outcome="success", items=["x"]), log_dir=log_dir)
        log_before = {path: path.read_bytes() for path in log_dir.iterdir()}
        events_before = temp_stores.operational.event_log.count()
        out_dir = tmp_path / "review"

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--dry-run",
                "--reconcile-first",
                *loop_args,
                "--format",
                output_format,
            ],
        )

        assert result.exit_code == 2, result.output
        assert result.stdout == ""
        # The refusal names the read-only preview that already exists.
        assert "reconcile-feedback" in plain(result.output)
        assert {path: path.read_bytes() for path in log_dir.iterdir()} == log_before
        assert temp_stores.operational.event_log.count() == events_before
        assert _graph_shape(temp_stores) == {"edges": 0}
        assert not out_dir.exists()

    @pytest.mark.parametrize("output_format", ["json", "text"])
    def test_live_run_keeps_meta_trace_and_reconcile(
        self, tmp_path: Path, temp_stores: StoreRegistry, output_format: str
    ) -> None:
        """A live ``--reconcile-first`` run, the documented nightly shape, is unchanged.

        It reconciles, records every stage's Activity and finding, and
        writes in all three stages. That last part is also what gives the
        dry-run test's write checks something to catch.
        """
        from trellis.feedback.recording import feedback_log_dir, record_feedback

        _seed_curate_signal(temp_stores)
        record_feedback(
            _make_feedback(outcome="success", items=["x"]),
            log_dir=feedback_log_dir(Path(temp_stores.stores_dir)),
        )
        advisory_path = Path(temp_stores.stores_dir) / ADVISORY_FILENAME
        advisories_before = _file_state(advisory_path)
        out_dir = tmp_path / "review"

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--reconcile-first",
                "--format",
                output_format,
            ],
        )

        assert result.exit_code == 0, result.output
        reconciled = [
            event
            for event in temp_stores.operational.event_log.get_events(
                event_type=EventType.FEEDBACK_RECORDED, limit=100
            )
            if event.source == "feedback.reconcile"
        ]
        assert len(reconciled) == 1
        shape = _graph_shape(temp_stores)
        assert shape["Activity"] == 3
        assert {kind: shape.get(kind, 0) for kind in _CURATE_FINDINGS} == dict.fromkeys(
            _CURATE_FINDINGS, 1
        )
        assert _file_state(advisory_path) != advisories_before
        noisy = temp_stores.knowledge.document_store.get(_CURATE_NOISY)
        assert noisy is not None
        assert noisy["metadata"]["content_tags"]["signal_quality"] == "noise"
        assert (out_dir / "intent_learning_candidates.json").is_file()
        assert (out_dir / "promotion_decisions.template.json").is_file()

    def test_live_run_separates_written_from_refused_not_document(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """``noise_tagged`` counts writes, not gate admissions.

        The demotion gate admits on citation evidence alone, with no
        notion of which store an id belongs to. A phantom id cited
        unhelpful just as often as the real noisy documents is admitted
        right alongside them, but it was never put into the document
        store, so ``apply_noise_tags`` writes nothing for it. A second
        real document is seeded beside ``_CURATE_NOISY`` so the written
        (2) and refused (1) counts differ: before the fix, ``noise_tagged``
        reported all three as demoted (3); it has to report 2 and name
        the other refused (#833).
        """
        _seed_curate_signal(temp_stores)
        _seed_second_noisy_document(temp_stores, "wc-curate-noisy2")
        event_log = temp_stores.operational.event_log
        for i in range(5):
            pack_id = f"wc-curate-phantom-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "wc-curate",
                    "domain": "wc-test",
                    "injected_item_ids": [_CURATE_PHANTOM],
                    "injected_items": [
                        {
                            "item_id": _CURATE_PHANTOM,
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
                    "run_id": f"wc-run-phantom-{i}",
                    "intent_family": "wc-curate",
                    "outcome": "failure",
                    "success": False,
                    "helpful_item_ids": [],
                    "unhelpful_item_ids": [_CURATE_PHANTOM],
                },
            )
        # Deliberately never put _CURATE_PHANTOM into the document
        # store — it stands in for a trace id or other non-document id
        # the gate still admits.
        assert temp_stores.knowledge.document_store.get(_CURATE_PHANTOM) is None

        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["noise_tagged"] == 2
        assert data["noise_refused_non_document"] == 1
        noisy = temp_stores.knowledge.document_store.get(_CURATE_NOISY)
        assert noisy is not None
        assert noisy["metadata"]["content_tags"]["signal_quality"] == "noise"
        noisy2 = temp_stores.knowledge.document_store.get(_CURATE_NOISY_2)
        assert noisy2 is not None
        assert noisy2["metadata"]["content_tags"]["signal_quality"] == "noise"

    def test_dry_run_separates_written_from_refused_not_document(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A dry run previews the same split, from a read, not a write.

        Mirrors ``test_live_run_separates_written_from_refused_not_document``
        but with ``--dry-run``: nothing is written either way, so
        ``_curate_stage_noise_tags`` recomputes both counts with a
        read-only ``document_store.get`` check per admitted id instead of
        reading ``report.noise_tags_written`` (which a dry run never sets).
        A second real document is seeded beside ``_CURATE_NOISY`` so the
        would-be-written (2) and refused (1) counts differ. Before that
        recomputation existed, a dry run reported the gate's raw
        admission count (3) under ``noise_tagged`` with no way to see
        that one of the three would refuse; it has to report 2 and 1,
        same as the live run would, without writing anything.
        """
        _seed_curate_signal(temp_stores)
        _seed_second_noisy_document(temp_stores, "wc-curate-noisy2-dry")
        event_log = temp_stores.operational.event_log
        for i in range(5):
            pack_id = f"wc-curate-phantom-dry-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "wc-curate",
                    "domain": "wc-test",
                    "injected_item_ids": [_CURATE_PHANTOM],
                    "injected_items": [
                        {
                            "item_id": _CURATE_PHANTOM,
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
                    "run_id": f"wc-run-phantom-dry-{i}",
                    "intent_family": "wc-curate",
                    "outcome": "failure",
                    "success": False,
                    "helpful_item_ids": [],
                    "unhelpful_item_ids": [_CURATE_PHANTOM],
                },
            )
        assert temp_stores.knowledge.document_store.get(_CURATE_PHANTOM) is None
        noisy_before = temp_stores.knowledge.document_store.get(_CURATE_NOISY)
        noisy2_before = temp_stores.knowledge.document_store.get(_CURATE_NOISY_2)

        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--dry-run",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["dry_run"] is True
        assert data["noise_tagged"] == 2
        assert data["noise_refused_non_document"] == 1
        # A dry run writes nothing — the split above is a preview.
        docs = temp_stores.knowledge.document_store
        assert docs.get(_CURATE_NOISY) == noisy_before
        assert docs.get(_CURATE_NOISY_2) == noisy2_before
        assert docs.get(_CURATE_PHANTOM) is None
        assert not out_dir.exists()


# ===========================================================================
# worker curate --interval — loop mode (WP3)
# ===========================================================================


class TestCurateSurvivesADegradedAdvisoryStore:
    """#393 — the nightly surface is where a corrupt file goes unnoticed.

    Two failures live here. The fitness loop's ``put`` / ``suppress`` /
    ``restore`` all raise on a degraded store, so an unguarded cycle dies
    mid-stage and takes the learning stage with it. And a cycle that simply
    reported zeros for the advisory counts would be indistinguishable from
    a quiet night — which is how a corrupt file survives for weeks.
    """

    @staticmethod
    def _corrupt_advisory_file(tmp_path: Path) -> Path:
        """Write an unreadable advisories.json where the CLI will resolve it."""
        path = tmp_path / "data" / "stores" / ADVISORY_FILENAME
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"advisories": [ torn write', encoding="utf-8")
        return path

    def test_the_cycle_completes_and_the_file_is_untouched(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        _seed_promote_signal(temp_stores)
        path = self._corrupt_advisory_file(tmp_path)
        before = path.read_text(encoding="utf-8")

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
            ],
        )

        # Non-zero, and the same ``EXIT_STORE`` the ``analyze`` advisory
        # surfaces use (#448, #489). The JSON headline below and this code
        # have to agree — #437 is what happens when they do not.
        assert result.exit_code == EXIT_STORE, result.output
        data = json.loads(result.stdout.strip())
        # The headline, not just the body: a wrapper reading only ``status``
        # would otherwise record a clean nightly run (#393).
        assert data["status"] == "degraded"
        assert data["advisory_store_degraded"] is not None
        assert data["advisory_store_degraded"]["reason"] == "malformed_json"
        assert data["advisory_store_degraded"]["recovery"] == expected_recovery(path)
        assert "advisories" in data["skipped_stages"]
        # The rest of the cycle still ran — this is a skip, not a crash.
        assert data["learning_observations"] >= 3
        assert path.read_text(encoding="utf-8") == before

    def test_the_text_surface_says_so_too(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A warning honest only in ``--format json`` is a warning nobody reads."""
        _seed_promote_signal(temp_stores)
        path = self._corrupt_advisory_file(tmp_path)

        result = runner.invoke(
            app,
            ["worker", "curate", "--output-dir", str(tmp_path / "review")],
        )

        assert result.exit_code == EXIT_STORE, result.output
        rendered = plain(result.output)
        assert "ADVISORY STORE DEGRADED" in rendered
        assert expected_recovery(path) in rendered.replace("\n", "")

    def test_a_clean_cycle_carries_no_degradation(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The field must stay ``None`` on the happy path, or it means nothing."""
        _seed_promote_signal(temp_stores)

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["advisory_store_degraded"] is None
        assert data["status"] == "ok"

    def test_a_clean_text_cycle_prints_no_banner(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The negative control for the *text* renderer.

        Asserting the banner's absence from a ``--format json`` run is
        vacuous — that renderer never runs there.
        """
        _seed_promote_signal(temp_stores)

        result = runner.invoke(
            app, ["worker", "curate", "--output-dir", str(tmp_path / "review")]
        )

        assert result.exit_code == 0, result.output
        assert "ADVISORY STORE DEGRADED" not in plain(result.output)

    def test_a_dry_run_still_reports_the_degradation(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A dry run is the natural "is my nightly healthy?" probe.

        The advisory stages are skipped on a dry run anyway, so a guard
        keyed on "were we going to write?" reported a perfectly clean
        cycle — silent in exactly the command an operator runs to look for
        this.
        """
        _seed_promote_signal(temp_stores)
        self._corrupt_advisory_file(tmp_path)

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--dry-run",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == EXIT_STORE, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "degraded"
        assert data["advisory_store_degraded"]["reason"] == "malformed_json"

    def test_a_bracketed_path_survives_the_banner(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Rich eats ``[...]``, and the recovery command is the whole point.

        An unescaped path under ``/tmp/d [staging]/`` renders the fix as
        ``mv /tmp/d /data/...`` — a command that does not run, printed to
        an operator as the thing to type. Silently: nothing errors.

        Colour is **forced**, and that is the half this test was missing
        (#495). Reading raw ``result.output`` made it fail on a coloured
        build with its own "Rich ate the bracketed path" message, which
        sends the next reader after a renderer that is not broken. It now
        asserts three things: colour really happened, the bracketed segment
        survived it, and the printed command still runs.

        The bracketed segment on its own was **not** enough, and that is
        measured rather than argued: deleting the ``escape()`` around the
        recovery command leaves this test green on ``origin/main``, because
        ``[staging]`` still appears in the separately-escaped ``file:``
        line printed above it. The shell-parse below is what kills that
        mutant.
        """
        import shlex

        force_colour(monkeypatch, worker)
        data_dir = tmp_path / "d [staging]" / "data"
        (data_dir / "stores").mkdir(parents=True)
        advisory_file = data_dir / "stores" / ADVISORY_FILENAME
        advisory_file.write_text('{"advisories": [ torn', encoding="utf-8")
        monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
        monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
        _reset_registry()

        result = runner.invoke(
            app, ["worker", "curate", "--output-dir", str(tmp_path / "review")]
        )

        # 1. The coloured branch really ran.
        rendered = assert_coloured(result.output)
        assert "ADVISORY STORE DEGRADED" in rendered
        # 2. The bracketed segment survived rendering.
        assert "[staging]" in rendered, (
            "Rich ate the bracketed path segment, so the recovery command "
            "printed to the operator does not run"
        )
        # 3. And the copied line is still one runnable command with exactly
        #    two operands — brackets intact is necessary, not sufficient.
        line = next(
            ln for ln in rendered.splitlines() if ln.strip().startswith("To reset:")
        )
        command = line.split("To reset:", 1)[1].strip()
        assert shlex.split(command) == [
            "mv",
            str(advisory_file),
            f"{advisory_file}.corrupt",
        ], f"the printed recovery command does not parse as `mv src dst`: {command!r}"


class TestWorkerCurateSettingsWiring:
    """Re-gate #867 M13/M14: ``trellis worker curate`` must thread a
    *stored* settings override through to both the advisory-generation
    stage and the noise-tag (demotion) stage end to end — not just at the
    resolver level (that is pinned in ``test_advisory_generator.py`` /
    ``test_demotion_gate.py``) and not just at the ``run_curation_cycle``
    call-signature level, but through the real CLI command this is the
    production nightly cron's entry point.
    """

    def test_a_stored_sample_size_override_admits_an_advisory(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        _seed_entity_correlation_signal(temp_stores)

        default_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
                "--skip-noise-tags",
                "--skip-learning",
            ],
        )
        assert default_result.exit_code == 0, default_result.output
        default_data = json.loads(default_result.stdout.strip())
        assert default_data["advisories_generated"] == 0

        settings_path = resolve_settings_path(temp_stores.stores_dir)
        assert settings_path is not None
        SettingsStore(settings_path).set("advisory_min_sample_size", 3)

        overridden_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review2"),
                "--format",
                "json",
                "--skip-noise-tags",
                "--skip-learning",
            ],
        )
        assert overridden_result.exit_code == 0, overridden_result.output
        overridden_data = json.loads(overridden_result.stdout.strip())
        assert overridden_data["advisories_generated"] >= 1

    def test_a_stored_coverage_floor_override_admits_a_noise_tag(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """Same proof, noise-tag stage: the thin-coverage shape (2 packs)
        sits below the module default coverage floor (5) until a stored
        ``noise_demotion_min_attributed_packs`` override of 2 lowers it.
        """
        event_log = temp_stores.operational.event_log
        doc_id = "wc:doc:thin-cli"
        for i in range(2):
            pack_id = f"wc-thin-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "wc-thin",
                    "domain": "wc-test",
                    "injected_item_ids": [doc_id],
                    "injected_items": [
                        {
                            "item_id": doc_id,
                            "item_type": "document",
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
                    "run_id": f"wc-thin-run-{i}",
                    "intent_family": "wc-thin",
                    "outcome": "failure",
                    "success": False,
                    "helpful_item_ids": [],
                    "unhelpful_item_ids": [doc_id],
                },
            )
        temp_stores.knowledge.document_store.put(
            doc_id,
            "thin coverage cli test content",
            {"content_tags": {"signal_quality": "standard"}},
        )

        default_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
                "--skip-advisories",
                "--skip-learning",
            ],
        )
        assert default_result.exit_code == 0, default_result.output
        default_data = json.loads(default_result.stdout.strip())
        assert default_data["noise_tagged"] == 0

        settings_path = resolve_settings_path(temp_stores.stores_dir)
        assert settings_path is not None
        SettingsStore(settings_path).set("noise_demotion_min_attributed_packs", 2)

        overridden_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review2"),
                "--format",
                "json",
                "--skip-advisories",
                "--skip-learning",
            ],
        )
        assert overridden_result.exit_code == 0, overridden_result.output
        overridden_data = json.loads(overridden_result.stdout.strip())
        assert overridden_data["noise_tagged"] == 1
        noisy = temp_stores.knowledge.document_store.get(doc_id)
        assert noisy is not None
        assert noisy["metadata"]["content_tags"]["signal_quality"] == "noise"

    def test_a_stored_coverage_floor_override_is_honoured_in_dry_run_too(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """Re-gate #867 M14b: ``--dry-run`` reads the noise-tag stage
        through the read-only :func:`analyze_effectiveness`
        (``_curate_stage_noise_tags``'s ``if dry_run:`` arm), a second,
        independent call site from the live arm the test above pins —
        a mutant that drops that call's ``demotion_settings=settings``
        argument (passing ``None`` instead) is invisible to that test,
        since dry-run never reaches ``run_effectiveness_feedback``. Same
        thin-coverage shape (2 packs, below the module default floor of
        5) and the same stored override of 2, but asserting the
        dry-run report and the complete absence of a write — ``--dry-run``
        touches nothing.
        """
        event_log = temp_stores.operational.event_log
        doc_id = "wc:doc:thin-cli-dry"
        for i in range(2):
            pack_id = f"wc-thin-dry-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "test intent",
                    "intent_family": "wc-thin-dry",
                    "domain": "wc-test",
                    "injected_item_ids": [doc_id],
                    "injected_items": [
                        {
                            "item_id": doc_id,
                            "item_type": "document",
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
                    "run_id": f"wc-thin-dry-run-{i}",
                    "intent_family": "wc-thin-dry",
                    "outcome": "failure",
                    "success": False,
                    "helpful_item_ids": [],
                    "unhelpful_item_ids": [doc_id],
                },
            )
        temp_stores.knowledge.document_store.put(
            doc_id,
            "thin coverage cli dry-run test content",
            {"content_tags": {"signal_quality": "standard"}},
        )

        default_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--dry-run",
                "--output-dir",
                str(tmp_path / "review-dry"),
                "--format",
                "json",
                "--skip-advisories",
                "--skip-learning",
            ],
        )
        assert default_result.exit_code == 0, default_result.output
        default_data = json.loads(default_result.stdout.strip())
        assert default_data["noise_tagged"] == 0

        settings_path = resolve_settings_path(temp_stores.stores_dir)
        assert settings_path is not None
        SettingsStore(settings_path).set("noise_demotion_min_attributed_packs", 2)

        overridden_result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--dry-run",
                "--output-dir",
                str(tmp_path / "review-dry2"),
                "--format",
                "json",
                "--skip-advisories",
                "--skip-learning",
            ],
        )
        assert overridden_result.exit_code == 0, overridden_result.output
        overridden_data = json.loads(overridden_result.stdout.strip())
        assert overridden_data["noise_tagged"] == 1

        # --dry-run touches nothing, override or not.
        untouched = temp_stores.knowledge.document_store.get(doc_id)
        assert untouched is not None
        assert untouched["metadata"]["content_tags"]["signal_quality"] == "standard"


class TestWorkerCurateLoop:
    def test_loop_runs_n_cycles_then_stops(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The factored loop body runs a bounded number of cycles.

        Driven directly (not through CliRunner) with ``max_cycles`` so it
        does not sleep through real intervals or touch process signals.
        """
        _seed_promote_signal(temp_stores)
        out_dir = tmp_path / "review"
        calls: list[int] = []
        flag = worker._ShutdownFlag()

        original = worker.run_curation_cycle

        def _counting_cycle(**kwargs: object) -> worker.CurateCycleResult:
            calls.append(1)
            return original(**kwargs)  # type: ignore[arg-type]

        worker.run_curation_cycle = _counting_cycle  # type: ignore[assignment]
        try:
            worker._run_curate_loop(
                interval=1,
                output_dir=out_dir,
                days=30,
                dry_run=False,
                skip_noise_tags=False,
                skip_advisories=False,
                skip_learning=False,
                no_meta_trace=True,
                output_format="json",
                max_cycles=3,
                shutdown=flag,
            )
        finally:
            worker.run_curation_cycle = original  # type: ignore[assignment]

        assert len(calls) == 3

    def test_registry_warning_logs_once_per_process_not_once_per_cycle(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A config.yaml parse warning fires once per process, not per cycle.

        A plane block that is not a mapping (``knowledge: [graph]``) makes
        ``StoreRegistry.from_config_dir`` log
        ``registry_config_plane_not_mapping`` once per call. Each curate
        cycle used to rebuild a *second* registry (via
        ``trellis_cli.config.get_data_dir``) to resolve its advisory store,
        re-parsing config.yaml and re-logging that warning every cycle. The
        fix resolves ``stores_dir`` off the one cached registry instead, so
        across ``max_cycles=3`` the warning fires exactly once — from
        whichever call first builds the registry, not once per cycle.
        """
        _write_config(tmp_path / "config", "knowledge: [graph]\n")
        _seed_promote_signal(temp_stores)

        monkeypatch.setenv("TRELLIS_LOG_LEVEL", "WARNING")
        configure_stderr_logging()
        clear_cached_logger_proxies()
        try:
            with capture_logs() as cap_logs:
                worker._run_curate_loop(
                    interval=1,
                    output_dir=tmp_path / "review",
                    days=30,
                    dry_run=False,
                    skip_noise_tags=False,
                    skip_advisories=False,
                    skip_learning=False,
                    no_meta_trace=True,
                    output_format="json",
                    max_cycles=3,
                    shutdown=worker._ShutdownFlag(),
                )
        finally:
            monkeypatch.setenv("TRELLIS_LOG_LEVEL", "CRITICAL")
            configure_stderr_logging()
            clear_cached_logger_proxies()

        occurrences = [
            e for e in cap_logs if e.get("event") == "registry_config_plane_not_mapping"
        ]
        assert len(occurrences) == 1, occurrences

    def test_loop_stops_on_shutdown_flag(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """A pre-set shutdown flag short-circuits the loop before any cycle."""
        out_dir = tmp_path / "review"
        flag = worker._ShutdownFlag()
        flag.stop = True

        calls: list[int] = []
        original = worker.run_curation_cycle

        def _counting_cycle(**kwargs: object) -> worker.CurateCycleResult:
            calls.append(1)
            return original(**kwargs)  # type: ignore[arg-type]

        worker.run_curation_cycle = _counting_cycle  # type: ignore[assignment]
        try:
            worker._run_curate_loop(
                interval=1,
                output_dir=out_dir,
                days=30,
                dry_run=False,
                skip_noise_tags=False,
                skip_advisories=False,
                skip_learning=False,
                no_meta_trace=True,
                output_format="json",
                max_cycles=5,
                shutdown=flag,
            )
        finally:
            worker.run_curation_cycle = original  # type: ignore[assignment]

        assert calls == []

    def test_shutdown_flag_request_sets_stop(self) -> None:
        flag = worker._ShutdownFlag()
        assert flag.stop is False
        flag.request(2, None)  # SIGINT
        assert flag.stop is True

    def test_interval_zero_rejected(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        out_dir = tmp_path / "review"
        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(out_dir),
                "--interval",
                "0",
            ],
        )
        assert result.exit_code != 0


# ===========================================================================
# worker enrich — loud failure without LLM (WP3)
# ===========================================================================


class TestWorkerEnrich:
    def test_loud_failure_without_llm_config(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        # No llm: block configured => no client => loud non-zero exit.
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == worker.EXIT_INTERNAL
        assert "LLM" in result.output

    @pytest.mark.parametrize("colour", [False, True], ids=["plain", "colour"])
    def test_the_missing_sdk_hint_keeps_its_extra(
        self,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        colour: bool,
    ) -> None:
        """Rich read ``[llm-openai]`` as a markup tag and deleted it.

        Both install lines lost it: the hint's own, and the one
        ``BackendNotInstalledError`` puts in its message, so neither
        installed the SDK the error is about.
        """
        registry = MagicMock()
        registry.build_llm_client.side_effect = BackendNotInstalledError(
            backend_name="openai", extra="llm-openai"
        )
        monkeypatch.setattr(worker, "_get_registry", lambda: registry)
        if colour:
            force_colour(monkeypatch, worker)

        result = runner.invoke(app, ["worker", "enrich"])

        assert result.exit_code == worker.EXIT_INTERNAL, result.output
        text = assert_coloured(result.stdout) if colour else plain(result.stdout)
        text = " ".join(text.split())
        assert "'uv pip install trellis-ai[llm-openai]'" in text
        assert "Run: pip install 'trellis-ai[llm-openai]'" in text
        assert 'pip install -e ".[llm-openai]"' in text

    @pytest.mark.parametrize("colour", [False, True], ids=["plain", "colour"])
    def test_the_no_client_hint_names_both_extras(
        self,
        temp_stores: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        colour: bool,
    ) -> None:
        """Rich read both extras as markup tags, leaving ``extra ( / ).``.

        The hint names the config.yaml the CLI reads, not ``~/.trellis``: a
        ``[dev]`` in its dir name is deleted the same way unless escaped, and
        ``COLUMNS`` keeps the tmp path on one line.
        """
        config_dir = tmp_path / "cfg[dev]"
        monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(config_dir))
        monkeypatch.setenv("COLUMNS", "500")
        registry = MagicMock()
        registry.build_llm_client.return_value = None
        monkeypatch.setattr(worker, "_get_registry", lambda: registry)
        if colour:
            force_colour(monkeypatch, worker)

        result = runner.invoke(app, ["worker", "enrich"])

        assert result.exit_code == worker.EXIT_INTERNAL, result.output
        text = assert_coloured(result.stdout) if colour else plain(result.stdout)
        text = " ".join(text.split())
        assert "the matching extra ([llm-openai] / [llm-anthropic])." in text
        assert f"Add an 'llm:' block to {config_dir / 'config.yaml'} (provider," in text
        assert "~/.trellis" not in text

    @pytest.mark.parametrize("colour", [False, True], ids=["plain", "colour"])
    def test_the_help_names_both_extras(
        self, monkeypatch: pytest.MonkeyPatch, colour: bool
    ) -> None:
        """Typer renders this docstring as Rich markup, which deleted both extras.

        ``--help`` showed an empty pair of double backticks where each one
        belonged. Typer's help console colours from the ``FORCE_COLOR`` that
        ``force_colour`` sets.
        """
        if colour:
            force_colour(monkeypatch, worker)

        result = runner.invoke(app, ["worker", "enrich", "--help"])

        assert result.exit_code == 0, result.output
        text = assert_coloured(result.stdout) if colour else plain(result.stdout)
        text = " ".join(text.split())
        assert "the matching ``[llm-openai]`` / ``[llm-anthropic]`` extra." in text

    def test_dry_run_selects_without_llm_call(
        self, tmp_path: Path, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        # Seed an unenriched document (no content_tags).
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-untagged", "some content", {"title": "Untagged"})
        # Seed a document already through the enrichment path — must be
        # excluded. Note the shape: `classified_mode` is a real ContentTags
        # field, unlike the `tag_confidence` / `tags` keys this test used to
        # seed, which ContentTags forbids and nothing ever wrote.
        doc_store.put(
            "doc-tagged",
            "other content",
            {"content_tags": {"classified_mode": "enrichment"}},
        )

        # Inject a stub LLM so the client check passes; dry-run won't call it.
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("{}"),
        )
        result = runner.invoke(
            app, ["worker", "enrich", "--dry-run", "--format", "json"]
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["dry_run"] is True
        assert "doc-untagged" in data["doc_ids"]
        assert "doc-tagged" not in data["doc_ids"]

    def test_missing_model_identity_emits_failure_not_judged(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-model-less", "classify me", {"title": "Unknown judge"})

        class ModelLessLLM:
            async def generate(self, **kwargs: object) -> LLMResponse:
                return LLMResponse(
                    content=json.dumps(
                        {
                            "tags": ["test"],
                            "class": "notes",
                            "summary": "Summary.",
                            "importance": 0.4,
                            "class_confidence": 0.8,
                        }
                    ),
                    model=None,
                )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: ModelLessLLM(),
        )

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["failed"] == 1
        assert (
            temp_stores.operational.event_log.get_events(
                event_type=EventType.MEMORY_OP_JUDGED
            )
            == []
        )
        failures = temp_stores.operational.event_log.get_events(
            event_type=EventType.EXTRACTION_FAILED
        )
        assert len(failures) == 1
        assert failures[0].payload["failure_kind"] == "model_identity_missing"

    def test_only_successful_candidate_emits_judged_event(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-ok", "classify this", {"title": "Good"})
        doc_store.put("doc-fail", "fail this", {"title": "Bad"})

        class SelectiveLLM:
            async def generate(self, **kwargs: Any) -> LLMResponse:
                messages = kwargs["messages"]
                prompt = messages[1].content
                if "fail this" in prompt:
                    message = "judge unavailable"
                    raise RuntimeError(message)
                return LLMResponse(
                    content=json.dumps(
                        {
                            "tags": ["architecture"],
                            "class": "architecture",
                            "summary": "Summary.",
                            "importance": 0.7,
                            "class_confidence": 0.91,
                        }
                    ),
                    model="test-model-v1",
                )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: SelectiveLLM(),
        )

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED
        )
        assert len(events) == 1
        assert events[0].entity_id == "doc-ok"
        assert events[0].payload["decision"] == "architecture"
        assert events[0].payload["confidence"] == pytest.approx(0.91)
        assert events[0].payload["model_id"] == "test-model-v1"

    def test_selection_predicate_uses_classified_mode(
        self, temp_stores: StoreRegistry
    ) -> None:
        """Candidacy is "has not been enriched", a fact the path records.

        It used to be "``tag_confidence`` below a threshold", which could
        never skip anything: that key is not part of ``ContentTags`` and is
        never written, so the read returned ``None`` for every document.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put(
            "doc-ingested",
            "c",
            {"content_tags": {"classified_mode": "ingestion"}},
        )
        doc_store.put(
            "doc-enriched",
            "c",
            {"content_tags": {"classified_mode": "enrichment"}},
        )

        ids = {
            c["doc_id"]
            for c in worker._select_enrichment_candidates(doc_store, limit=50)
        }
        assert "doc-ingested" in ids
        assert "doc-enriched" not in ids

    def test_reenrich_takes_already_enriched_documents(
        self, temp_stores: StoreRegistry
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put(
            "doc-enriched",
            "c",
            {"content_tags": {"classified_mode": "enrichment"}},
        )
        ids = {
            c["doc_id"]
            for c in worker._select_enrichment_candidates(
                doc_store, limit=50, reenrich=True
            )
        }
        assert "doc-enriched" in ids

    def test_enrich_writes_tags_back(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        canned = json.dumps(
            {
                "tags": ["alpha", "beta"],
                "class": "reference",
                "summary": "A summary.",
                "importance": 0.6,
                "tag_confidence": 0.9,
                "class_confidence": 0.9,
            }
        )
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(canned),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 1
        doc = doc_store.get("doc-x")
        metadata = doc["metadata"]
        tags = metadata["content_tags"]

        # The written shape must be a real ContentTags — it previously carried
        # `tags` / `auto_class` / `auto_importance` / `tag_confidence`, none of
        # which the schema permits, so every reader discarded it.
        from trellis.schemas.classification import ContentTags

        ContentTags.model_validate(tags)
        assert tags["custom"]["llm_tags"] == ["alpha", "beta"]
        assert tags["classified_mode"] == "enrichment"
        assert "classified_at" in tags

        # Flat keys go where their readers actually look.
        assert metadata["auto_importance"] == pytest.approx(0.6)
        assert metadata["document_form"] == "reference"

        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED
        )
        assert len(events) == 1
        assert events[0].source == "worker:enrich"
        assert events[0].entity_id == "doc-x"
        assert events[0].payload["op_type"] == "classification"
        assert events[0].payload["decision"] == "reference"
        assert events[0].payload["confidence"] == pytest.approx(0.9)
        assert events[0].payload["model_id"] == "test-model"
        assert events[0].payload["input_digest"]["source_refs"] == ["doc-x"]

    def test_enrich_mirrors_tags_onto_the_vector_row(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """#338 on a second path, found while fixing #381.

        ``worker enrich`` is a *post-embed* writer: it selects documents
        that are already stored and already embedded, then rewrites exactly
        the two keys ``MIRRORED_METADATA_KEYS`` covers. Writing them to the
        document store alone leaves ``SemanticSearch`` scoring the document
        on its pre-enrichment ``auto_importance`` and serving its
        pre-enrichment ``content_tags``, because the vector row's metadata
        is a snapshot frozen at embed time.

        Asserted on the row, not on a call argument — the whole defect
        class is a parameter nobody passed while every document-store
        assertion still passed.
        """
        doc_store = temp_stores.knowledge.document_store
        vector_store = temp_stores.knowledge.vector_store
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        # The pre-enrichment snapshot the semantic axis would keep serving.
        vector_store.upsert(
            "doc-x",
            [0.4, 0.5, 0.6],
            {
                "doc_id": "doc-x",
                "content": "enrich me",
                "content_tags": {"classified_mode": "ingestion"},
                "auto_importance": 0.1,
            },
        )
        canned = json.dumps(
            {
                "tags": ["alpha", "beta"],
                "class": "reference",
                "summary": "A summary.",
                "importance": 0.6,
                "tag_confidence": 0.9,
                "class_confidence": 0.9,
            }
        )
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(canned),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output

        doc = doc_store.get("doc-x")
        row = vector_store.get("doc-x")
        assert row is not None
        assert row["metadata"]["auto_importance"] == pytest.approx(0.6)
        assert row["metadata"]["content_tags"]["classified_mode"] == "enrichment"
        # Same predicate the writer enforces, so the test cannot drift from
        # the invariant it is pinning.
        assert not vector_metadata_diverges(doc["metadata"], row["metadata"])
        # Metadata-only: the embedding rode through, nothing re-embedded,
        # and the row's own excerpt was not clobbered by the document bag.
        assert [round(v, 3) for v in row["vector"]] == [0.4, 0.5, 0.6]
        assert row["metadata"]["content"] == "enrich me"

    def test_enrich_without_a_vector_store_still_writes_the_document(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """A deployment with no vector store must still enrich.

        The mirror is fail-soft by design: the document store is the
        authority and has already been written by the time the sync runs.
        Refusing the enrichment to report a mirror failure would lose the
        tag, which is strictly worse than the divergence.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        monkeypatch.setattr(worker, "resolve_vector_store", lambda _registry: None)
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(
                json.dumps({"tags": ["a"], "importance": 0.6})
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        assert doc_store.get("doc-x")["metadata"]["auto_importance"] == pytest.approx(
            0.6
        )

    def test_a_failed_item_logs_its_failure_kind(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """``failure_kind`` is a plain string, so the log carries it as one.

        Reading ``.value`` off it (an enum idiom) always produced ``None``.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        doc_store.put("doc-y", "fail the call", {"title": "Y"})
        calls: list[tuple[str, str, dict[str, Any]]] = []

        class _Recorder:
            def __getattr__(self, level: str):
                def record(event: str, **kwargs: Any) -> None:
                    calls.append((level, event, kwargs))

                return record

        class _SplitLLM:
            """An unparseable reply for doc-x, a transport error for doc-y."""

            async def generate(
                self, *, messages: list[Message], **_kwargs: Any
            ) -> LLMResponse:
                if any("fail the call" in m.content for m in messages):
                    msg = "transport down"
                    raise RuntimeError(msg)
                return LLMResponse(content="I cannot classify this.", model="stub")

        monkeypatch.setattr(worker, "logger", _Recorder())
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _SplitLLM(),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        failed = [
            kw for level, event, kw in calls if event == "worker_enrich.item_failed"
        ]
        # Two kinds, so a constant slug cannot satisfy it.
        assert sorted((kw["doc_id"], kw["failure_kind"]) for kw in failed) == [
            ("doc-x", "parse_error"),
            ("doc-y", "model_error"),
        ]

    def test_a_nan_importance_writes_no_importance(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """``NaN`` decodes, and is truthy, so it used to reach the row unstamped.

        The serve-time reader raises on an unstamped ``auto_importance``, so on
        SQLite that one row dropped the keyword axis from every pack it met.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(
                '{"tags": ["alpha"], "importance": NaN}'
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        metadata = doc_store.get("doc-x")["metadata"]
        assert metadata["content_tags"]["custom"]["llm_tags"] == ["alpha"]
        assert "auto_importance" not in metadata
        assert metadata["content_tags"].get("importance_scored_at") is None


# ===========================================================================
# worker mine-precedents (WP3)
# ===========================================================================


def _make_failure_trace(domain: str = "mining") -> Trace:
    return Trace(
        source=TraceSource.AGENT,
        intent="do something risky",
        outcome=Outcome(status=OutcomeStatus.FAILURE, summary="it broke"),
        context=TraceContext(domain=domain),
    )


class TestWorkerMinePrecedents:
    def test_loud_failure_without_llm(self, temp_stores: StoreRegistry) -> None:
        result = runner.invoke(app, ["worker", "mine-precedents", "--format", "json"])
        assert result.exit_code == worker.EXIT_INTERNAL
        assert "LLM" in result.output

    def test_dry_run_counts_failure_traces(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        trace_store = temp_stores.operational.trace_store
        for _ in range(3):
            trace_store.append(_make_failure_trace())
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("[]"),
        )
        result = runner.invoke(
            app,
            ["worker", "mine-precedents", "--dry-run", "--format", "json"],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["dry_run"] is True
        assert data["failure_traces_in_scope"] == 3
        assert data["would_mine"] is True

    def test_generates_candidates(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        trace_store = temp_stores.operational.trace_store
        for _ in range(3):
            trace_store.append(_make_failure_trace())
        canned = json.dumps(
            [
                {
                    "title": "Failure pattern",
                    "description": "Common breakage",
                    "pattern": "p",
                    "confidence": 0.8,
                }
            ]
        )
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(canned),
        )
        result = runner.invoke(app, ["worker", "mine-precedents", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["candidate_count"] == 1
        assert data["candidates"][0]["title"] == "Failure pattern"


# ===========================================================================
# admin reconcile-feedback (WP4)
# ===========================================================================


class TestAdminReconcileFeedback:
    def _write_feedback_log(self, temp_stores: StoreRegistry) -> Path:
        from trellis.feedback.recording import record_feedback

        data_dir = Path(temp_stores.stores_dir).parent
        record_feedback(
            _make_feedback(outcome="success", items=["a"]),
            log_dir=data_dir,
        )
        record_feedback(
            _make_feedback(outcome="failure", items=["b"]),
            log_dir=data_dir,
        )
        return data_dir

    def test_reconcile_emits_counts(self, temp_stores: StoreRegistry) -> None:
        data_dir = self._write_feedback_log(temp_stores)
        result = runner.invoke(
            app,
            [
                "admin",
                "reconcile-feedback",
                "--log-dir",
                str(data_dir),
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["status"] == "ok"
        assert data["scanned"] == 2
        assert data["emitted"] == 2
        assert data["failed"] == 0
        assert data["already_present"] == 0

    def test_reconcile_idempotent(self, temp_stores: StoreRegistry) -> None:
        data_dir = self._write_feedback_log(temp_stores)
        first = runner.invoke(
            app,
            [
                "admin",
                "reconcile-feedback",
                "--log-dir",
                str(data_dir),
                "--format",
                "json",
            ],
        )
        assert first.exit_code == 0, first.output
        second = runner.invoke(
            app,
            [
                "admin",
                "reconcile-feedback",
                "--log-dir",
                str(data_dir),
                "--format",
                "json",
            ],
        )
        assert second.exit_code == 0, second.output
        data = json.loads(second.stdout.strip())
        assert data["already_present"] == 2
        assert data["emitted"] == 0

    def test_reconcile_dry_run_emits_nothing(self, temp_stores: StoreRegistry) -> None:
        data_dir = self._write_feedback_log(temp_stores)
        result = runner.invoke(
            app,
            [
                "admin",
                "reconcile-feedback",
                "--log-dir",
                str(data_dir),
                "--dry-run",
                "--format",
                "json",
            ],
        )
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["dry_run"] is True
        assert data["would_emit"] == 2
        # Nothing was actually emitted.
        fb = temp_stores.operational.event_log.get_events(
            event_type=EventType.FEEDBACK_RECORDED, limit=10
        )
        assert len(fb) == 0


# ===========================================================================
# worker capture-sessions — the CLI front door for the session-capture sweep
# ===========================================================================


class TestWorkerCaptureSessions:
    """The sweep itself is covered in tests/unit/workers/session_capture/;
    these pin the CLI contract — same code path, loud on a missing judge."""

    def _report(self, **overrides: object) -> CaptureReport:
        report = CaptureReport(transcripts_root="transcripts-root")
        for key, value in overrides.items():
            setattr(report, key, value)
        return report

    def test_delegates_to_run_sweep_with_the_cli_registry(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        spy = MagicMock(return_value=self._report(sessions_seen=4))
        monkeypatch.setattr(capture_sweep, "run_sweep", spy)

        result = runner.invoke(
            worker_app, ["capture-sessions", "--dry-run", "--format", "json"]
        )

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["status"] == "ok"
        assert payload["sessions_seen"] == 4
        assert payload["sessions_judge_unavailable"] == 0
        kwargs = spy.call_args[1]
        assert kwargs["dry_run"] is True
        assert kwargs["registry"] is not None

    def test_missing_judge_exits_nonzero(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                side_effect=capture_sweep.CaptureJudgeUnavailableError(
                    "no distillation judge is configured."
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 1
        assert "no distillation judge is configured" in result.output

    def test_missing_judge_reports_json_under_format_json(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The failure path most likely to be piped into jq must stay parseable."""
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                side_effect=capture_sweep.CaptureJudgeUnavailableError(
                    "no distillation judge is configured."
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[-1])
        assert payload["status"] == "error"
        assert "no distillation judge is configured" in payload["message"]

    def test_unjudged_sessions_exit_nonzero_with_a_count(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_CAPTURE_STRICT", raising=False)
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                return_value=self._report(
                    sessions_seen=2,
                    warnings=[{"kind": "distill_unavailable", "session_id": "a"}],
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[0])
        assert payload["sessions_judge_unavailable"] == 1
        # Not "ok": the command itself treats this run as failed.
        assert payload["status"] == "partial"

    def test_strict_opt_out_keeps_the_count_but_exits_zero(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRELLIS_CAPTURE_STRICT", "0")
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                return_value=self._report(
                    sessions_seen=2,
                    warnings=[{"kind": "distill_unavailable", "session_id": "a"}],
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[0])
        assert payload["status"] == "partial"
        assert payload["sessions_judge_unavailable"] == 1

    def test_a_stored_strict_opt_out_keeps_the_count_but_exits_zero(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Re-gate #867 M16: ``trellis worker capture-sessions`` (the CLI
        front door, distinct from the standalone ``trellis-session-capture``
        console script that S1 fixed separately in ``__main__.py``) must
        thread a *stored* ``capture_strict`` override through too, not
        just the env var the test above covers.
        """
        monkeypatch.delenv("TRELLIS_CAPTURE_STRICT", raising=False)
        settings_path = resolve_settings_path(temp_stores.stores_dir)
        assert settings_path is not None
        SettingsStore(settings_path).set("capture_strict", False)
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                return_value=self._report(
                    sessions_seen=2,
                    warnings=[{"kind": "distill_unavailable", "session_id": "a"}],
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[0])
        assert payload["status"] == "partial"
        assert payload["sessions_judge_unavailable"] == 1

    def test_text_output_renders_the_report(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(return_value=self._report(sessions_seen=1, memories_written=1)),
        )

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "worker capture-sessions" in rendered
        assert "memories written: 1" in rendered

    def test_unapplied_supersessions_are_surfaced_not_just_counted(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A counter nobody prints is half a fix (#407).

        The reconcile tally rides ``reconcile_enabled``, since a deployment
        with the flag off has nothing to say; the failure line does not, since
        a non-zero count is a defect the operator has to see either way.
        """
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                return_value=self._report(
                    reconcile_enabled=True,
                    candidates_reconciled_supersede=3,
                    supersessions_failed=1,
                )
            ),
        )

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 0, result.output
        rendered = plain(result.output)
        assert "3 supersede" in rendered
        assert "1 supersession(s) could not be applied" in rendered

    def test_refused_supersessions_are_reported_apart_from_failures(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A refusal is an ordinary outcome (#1411): its own line, not the red one.

        Rendered in colour, because ``plain`` output would pass a red refused
        line too. The failed line is rendered beside it as the control: it
        proves the run can see red at all.
        """
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(
                return_value=self._report(
                    reconcile_enabled=True,
                    candidates_reconciled_supersede=4,
                    supersessions_failed=1,
                    supersessions_refused=2,
                )
            ),
        )
        as_json = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])
        force_colour(monkeypatch, worker)

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 0, result.output
        assert_coloured(result.output)
        lines = result.output.splitlines()
        (refused,) = [ln for ln in lines if "supersession(s) refused" in plain(ln)]
        (failed,) = [ln for ln in lines if "could not be applied" in plain(ln)]
        red = re.compile(r"\x1b\[(?:[0-9;]*;)?(?:31|91)(?:;[0-9;]*)?m")
        assert red.search(failed), failed
        assert not red.search(refused), refused
        assert "2 supersession(s) refused" in plain(refused)
        assert as_json.exit_code == 0, as_json.output
        payload = json.loads(as_json.stdout.strip().splitlines()[0])
        assert payload["supersessions_refused"] == 2
        assert payload["supersessions_failed"] == 1

    def test_reconcile_tally_is_hidden_when_the_flag_is_off(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(return_value=self._report(sessions_seen=1)),
        )

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 0, result.output
        assert "supersede" not in plain(result.output)

    def test_errored_sessions_are_rendered_in_text(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A session that raised mid-sweep is a defect, so it prints in red.

        Strict mode is off here so the render is pinned apart from the exit.
        """
        monkeypatch.setenv("TRELLIS_CAPTURE_STRICT", "0")
        spy = MagicMock(return_value=self._report(sessions_seen=5, sessions_errored=2))
        monkeypatch.setattr(capture_sweep, "run_sweep", spy)

        result = runner.invoke(worker_app, ["capture-sessions"])

        assert result.exit_code == 0, result.output
        assert "2 session(s) raised mid-sweep" in plain(result.output)

        spy.return_value = self._report(sessions_seen=5)
        clean = runner.invoke(worker_app, ["capture-sessions"])

        assert clean.exit_code == 0, clean.output
        assert "raised mid-sweep" not in plain(clean.output)

    def test_errored_sessions_fail_a_strict_run(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_CAPTURE_STRICT", raising=False)
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(return_value=self._report(sessions_seen=3, sessions_errored=2)),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 1
        payload = json.loads(result.stdout.strip().splitlines()[0])
        assert payload["sessions_errored"] == 2
        assert payload["sessions_judge_unavailable"] == 0
        assert payload["status"] == "partial"

    def test_errored_sessions_under_the_opt_out_exit_zero_and_stay_partial(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRELLIS_CAPTURE_STRICT", "0")
        monkeypatch.setattr(
            capture_sweep,
            "run_sweep",
            MagicMock(return_value=self._report(sessions_seen=3, sessions_errored=1)),
        )

        result = runner.invoke(worker_app, ["capture-sessions", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip().splitlines()[0])
        assert payload["sessions_errored"] == 1
        assert payload["status"] == "partial"


class TestEnrichSparesPromotedPrecedents:
    """``worker enrich`` leaves a promoted precedent's document row alone (#957).

    The row's ``document_form`` and ``decision`` tag are what the promote handler
    wrote; an enrichment pass would overwrite the first with the model's guess and
    merge LLM facets into the second. The noise pass, retention and classify
    refresh already skip the row, keyed on the id namespace.

    Defective subject: drop the ``is_promoted_precedent_document`` skip in
    ``_select_enrichment_candidates`` and the row is a candidate, is sent to the
    model, and comes back rewritten.
    """

    PRECEDENT_ID = "precedent://learning/quokka"

    def _seed(self, doc_store: Any) -> dict[str, Any]:
        from trellis.learning.scoring import (
            precedent_document_content,
            precedent_document_metadata,
        )

        properties = {"name": "Quokka pooling", "description": "Reuse pooled widgets."}
        doc_store.put(
            self.PRECEDENT_ID,
            precedent_document_content(properties["name"], properties["description"]),
            precedent_document_metadata(properties),
        )
        doc_store.put("doc-ordinary", "an ordinary note", {"title": "Ordinary"})
        row = doc_store.get(self.PRECEDENT_ID)
        assert row is not None
        return row

    def test_the_row_is_not_a_candidate_even_with_reenrich(
        self, temp_stores: StoreRegistry
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._seed(doc_store)

        for reenrich in (False, True):
            ids = {
                c["doc_id"]
                for c in worker._select_enrichment_candidates(
                    doc_store, limit=50, reenrich=reenrich
                )
            }
            assert "doc-ordinary" in ids
            assert self.PRECEDENT_ID not in ids

    def test_a_run_never_calls_the_model_on_it_or_rewrites_it(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        before = self._seed(doc_store)
        prompts: list[str] = []

        class RecordingLLM:
            async def generate(self, **kwargs: Any) -> LLMResponse:
                prompts.append(kwargs["messages"][1].content)
                return LLMResponse(
                    content=json.dumps(
                        {
                            "tags": ["alpha"],
                            "class": "reference",
                            "summary": "Summary.",
                            "importance": 0.6,
                            "class_confidence": 0.9,
                        }
                    ),
                    model="test-model",
                )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: RecordingLLM(),
        )

        result = runner.invoke(
            app, ["worker", "enrich", "--reenrich", "--format", "json"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        assert len(prompts) == 1
        assert "Quokka" not in prompts[0]
        assert doc_store.get(self.PRECEDENT_ID) == before
        assert before["metadata"]["document_form"] == "precedent"
        ordinary = doc_store.get("doc-ordinary")
        assert ordinary is not None
        assert ordinary["metadata"]["document_form"] == "reference"


def _redact_row(doc_store: Any, doc_id: str) -> dict[str, Any]:
    """Leave the blank archived row a redaction leaves; return it as stored."""
    from trellis.core.document_write import put_document
    from trellis.schemas.classification import LIFECYCLE_KEY

    put_document(
        doc_store,
        None,
        doc_id,
        "",
        {LIFECYCLE_KEY: {"state": "archived", "deprecation_reason": "redacted"}},
        preserve_updated_at=False,
    )
    row = doc_store.get(doc_id)
    assert row is not None
    return row


class _CountingLLM(_StubLLM):
    """A stub model that records every prompt it is sent."""

    def __init__(self, content: str) -> None:
        super().__init__(content)
        self.prompts: list[str] = []

    async def generate(self, **kwargs: Any) -> LLMResponse:
        self.prompts.append(kwargs["messages"][1].content)
        return await super().generate(**kwargs)


class TestEnrichSkipsRedactionTombstones:
    """A redaction tombstone is not a candidate, so a pass never spends on it.

    A tombstone is blank and carries no ``content_tags``, so the "missing or
    empty tags" arm of the selection predicate matches it on every pass. The
    pass used to write tags onto it, which hid that; the tags are now dropped
    (a row redacted mid-batch is counted as ``skipped_redacted``), so without a
    skip in ``_select_enrichment_candidates`` every pass would re-select every
    tombstone, send each to the model, and, newest first, let it take the
    ``--limit`` seat of a document that can be enriched.

    Defective subject: drop the ``is_redaction_tombstone`` skip and the first
    two tests fail.
    """

    _CANNED = json.dumps(
        {
            "tags": ["alpha"],
            "class": "reference",
            "summary": "A summary.",
            "importance": 0.6,
            "tag_confidence": 0.9,
            "class_confidence": 0.9,
        }
    )

    def test_a_tombstone_is_never_a_candidate(self, temp_stores: StoreRegistry) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-ordinary", "an ordinary note", {"title": "Ordinary"})
        doc_store.put("doc-gone", "text that will be redacted", {"title": "Gone"})
        _redact_row(doc_store, "doc-gone")

        for reenrich in (False, True):
            ids = {
                c["doc_id"]
                for c in worker._select_enrichment_candidates(
                    doc_store, limit=50, reenrich=reenrich
                )
            }
            assert ids == {"doc-ordinary"}

    def test_a_pass_sends_no_tombstone_to_the_model_on_any_pass(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-ordinary", "an ordinary note", {"title": "Ordinary"})
        doc_store.put("doc-gone", "text that will be redacted", {"title": "Gone"})
        tombstone = _redact_row(doc_store, "doc-gone")
        llm = _CountingLLM(self._CANNED)
        monkeypatch.setattr(
            worker, "_require_llm_client_or_exit", lambda _consumer, *, command: llm
        )

        first = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert first.exit_code == 0, first.output
        data = json.loads(first.stdout.strip())
        assert data["enriched"] == 1
        assert data["skipped_redacted"] == 0
        assert len(llm.prompts) == 1

        # The ordinary document is now enriched and the tombstone is skipped,
        # so a second pass has nothing to send: it must not cost a call per
        # tombstone, which is what re-selecting them would do every night.
        second = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert second.exit_code == 0, second.output
        assert len(llm.prompts) == 1
        assert doc_store.get("doc-gone") == tombstone

    def test_a_newer_tombstone_does_not_take_the_limit_seat(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """Newest first: with ``--limit 1`` the tombstone would be the one picked."""
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("a-older", "an ordinary note", {"title": "Older"})
        # ``doc_id`` breaks a ``created_at`` tie newest-first, so ``z-`` sorts
        # ahead of ``a-`` however close together the two puts land.
        doc_store.put("z-newer", "text that will be redacted", {"title": "Newer"})
        _redact_row(doc_store, "z-newer")
        llm = _CountingLLM(self._CANNED)
        monkeypatch.setattr(
            worker, "_require_llm_client_or_exit", lambda _consumer, *, command: llm
        )

        result = runner.invoke(
            app, ["worker", "enrich", "--limit", "1", "--format", "json"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        assert len(llm.prompts) == 1
        older = doc_store.get("a-older")
        assert older is not None
        assert older["metadata"]["content_tags"]["classified_mode"] == "enrichment"


class TestEnrichScansPastTheNewestWindow:
    """``worker enrich`` pages past its first window until ``--limit`` are found.

    The selector used to read one page of the newest ``max(limit * 5, limit)``
    rows and filter it, so once that window held only enriched rows, precedent
    rows and tombstones it selected nothing however many older documents were
    never enriched. It now pages newest-first until ``--limit`` candidates are
    found, the store ends, or ``scan_cap`` rows have been read.

    Defective subjects, each named by the test that fails: read one page only
    (the older-rows tests); leave ``offset`` at 0 (the older-rows and offset
    tests); drop the row cap from the loop (the cap test); report ``capped``
    even when the store ended (the store-ends test); keep reading after
    ``limit`` is met (the stops-early test); drop the ``seen`` check (the
    no-duplicates test).
    """

    _CANNED = json.dumps(
        {
            "tags": ["alpha"],
            "class": "reference",
            "summary": "A summary.",
            "importance": 0.6,
            "tag_confidence": 0.9,
            "class_confidence": 0.9,
        }
    )

    @pytest.fixture(autouse=True)
    def _small_pages(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """A few dozen rows span several pages instead of fitting in one."""
        monkeypatch.setattr(worker, "_ENRICH_SCAN_PAGE_FLOOR", 4)

    @pytest.fixture
    def clock(self, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
        return fake_document_clock(monkeypatch)

    @staticmethod
    def _put(
        doc_store: Any,
        clock: dict[str, Any],
        doc_id: str,
        *,
        enriched: bool = False,
    ) -> None:
        """Insert one row stamped a second after the previous one."""
        from datetime import timedelta

        clock["now"] += timedelta(seconds=1)
        metadata: dict[str, Any] = {"title": doc_id}
        if enriched:
            metadata["content_tags"] = {"classified_mode": "enrichment"}
        doc_store.put(doc_id, f"note {doc_id}", metadata)

    @staticmethod
    def _spy(
        monkeypatch: pytest.MonkeyPatch,
        doc_store: Any,
        *,
        after_first_call: Any = None,
    ) -> list[dict[str, Any]]:
        """Record every ``list_documents`` call's keywords; return the record."""
        calls: list[dict[str, Any]] = []
        real = doc_store.list_documents

        def spy(**kwargs: Any) -> list[dict[str, Any]]:
            calls.append(kwargs)
            rows = real(**kwargs)
            if after_first_call is not None and len(calls) == 1:
                after_first_call()
            return rows

        monkeypatch.setattr(doc_store, "list_documents", spy)
        return calls

    def _older_rows_behind_enriched(
        self, doc_store: Any, clock: dict[str, Any]
    ) -> None:
        for i in range(3):
            self._put(doc_store, clock, f"old-{i}")
        for i in range(25):
            self._put(doc_store, clock, f"new-{i:02d}", enriched=True)

    def test_older_unenriched_rows_behind_the_window_are_selected(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._older_rows_behind_enriched(doc_store, clock)

        selection = worker._scan_enrichment_candidates(doc_store, limit=2)

        assert [c["doc_id"] for c in selection.candidates] == ["old-2", "old-1"]
        # Past the old window of ``limit * 5`` rows, in whole pages.
        assert selection.scanned > 2 * 5
        assert selection.scanned == 28
        assert selection.capped is False

    def test_the_older_rows_are_reached_through_the_enrich_command(
        self, temp_stores: StoreRegistry, clock: dict[str, Any], monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._older_rows_behind_enriched(doc_store, clock)
        llm = _CountingLLM(self._CANNED)
        monkeypatch.setattr(
            worker, "_require_llm_client_or_exit", lambda _consumer, *, command: llm
        )

        result = runner.invoke(
            app, ["worker", "enrich", "--limit", "2", "--format", "json"]
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["selected"] == 2
        assert data["enriched"] == 2
        assert len(llm.prompts) == 2
        for doc_id in ("old-2", "old-1"):
            row = doc_store.get(doc_id)
            assert row is not None
            assert row["metadata"]["content_tags"]["classified_mode"] == "enrichment"
        untouched = doc_store.get("old-0")
        assert untouched is not None
        assert "content_tags" not in untouched["metadata"]

    def test_a_window_of_enriched_tombstone_and_precedent_rows_does_not_hide_them(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        for i in range(3):
            self._put(doc_store, clock, f"old-{i}")
        skipped: set[str] = set()
        for i in range(24):
            kind = i % 3
            if kind == 0:
                doc_id = f"new-{i:02d}"
                self._put(doc_store, clock, doc_id, enriched=True)
            elif kind == 1:
                doc_id = f"gone-{i:02d}"
                self._put(doc_store, clock, doc_id)
                _redact_row(doc_store, doc_id)
                skipped.add(doc_id)
            else:
                doc_id = f"precedent://learning/p{i:02d}"
                self._put(doc_store, clock, doc_id)
                skipped.add(doc_id)

        selection = worker._scan_enrichment_candidates(doc_store, limit=3)

        ids = [c["doc_id"] for c in selection.candidates]
        assert ids == ["old-2", "old-1", "old-0"]
        assert not skipped & set(ids)
        assert selection.scanned > 3 * 5

    def test_the_row_cap_binds(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._older_rows_behind_enriched(doc_store, clock)

        selection = worker._scan_enrichment_candidates(doc_store, limit=1, scan_cap=10)

        assert selection.candidates == []
        assert selection.scanned == 10
        assert selection.capped is True

    def test_a_store_of_exactly_the_cap_reads_as_capped(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        """A full last page cannot tell "ended here" from "more behind it"."""
        doc_store = temp_stores.knowledge.document_store
        for i in range(10):
            self._put(doc_store, clock, f"new-{i:02d}", enriched=True)

        selection = worker._scan_enrichment_candidates(doc_store, limit=1, scan_cap=10)

        assert (selection.scanned, selection.capped) == (10, True)

    def test_a_limit_met_on_the_last_row_the_cap_allows_is_not_capped(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        """Capped means candidates were left unfound, not that the cap was reached."""
        doc_store = temp_stores.knowledge.document_store
        self._put(doc_store, clock, "oldest")
        for i in range(9):
            self._put(doc_store, clock, f"new-{i}", enriched=True)

        selection = worker._scan_enrichment_candidates(doc_store, limit=1, scan_cap=10)

        assert [c["doc_id"] for c in selection.candidates] == ["oldest"]
        assert (selection.scanned, selection.capped) == (10, False)

    def test_a_store_that_ends_is_not_capped(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        for i in range(7):
            self._put(doc_store, clock, f"new-{i}", enriched=True)

        selection = worker._scan_enrichment_candidates(
            doc_store, limit=1, scan_cap=1000
        )

        assert selection.candidates == []
        assert selection.scanned == 7
        assert selection.capped is False

    def test_the_scan_stops_once_limit_is_met(
        self,
        temp_stores: StoreRegistry,
        clock: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        for i in range(30):
            self._put(doc_store, clock, f"doc-{i:02d}")
        calls = self._spy(monkeypatch, doc_store)

        selection = worker._scan_enrichment_candidates(doc_store, limit=2)

        assert len(calls) == 1
        assert len(selection.candidates) == 2
        assert selection.capped is False

    def test_each_page_starts_where_the_last_ended_and_never_passes_the_cap(
        self,
        temp_stores: StoreRegistry,
        clock: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        for i in range(25):
            self._put(doc_store, clock, f"new-{i:02d}", enriched=True)
        calls = self._spy(monkeypatch, doc_store)

        selection = worker._scan_enrichment_candidates(doc_store, limit=1, scan_cap=12)

        # ``limit * 5`` is 5, above the patched floor of 4; the last page is
        # cut to what the cap leaves.
        assert [(c["offset"], c["limit"]) for c in calls] == [(0, 5), (5, 5), (10, 2)]
        assert all(c["include_chunks"] is True for c in calls)
        assert (selection.scanned, selection.capped) == (12, True)

    def test_a_row_written_between_pages_is_not_selected_twice(
        self,
        temp_stores: StoreRegistry,
        clock: dict[str, Any],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A new newest row shifts the rest down, so the page edge repeats."""
        doc_store = temp_stores.knowledge.document_store
        for i in range(3):
            self._put(doc_store, clock, f"old-{i}")
        self._put(doc_store, clock, "edge")
        for i in range(19):
            self._put(doc_store, clock, f"new-{i:02d}", enriched=True)
        # ``limit=4`` makes a page 20 rows, so ``edge`` is the last row of the
        # first page and, once a row is written, the first of the second.
        self._spy(
            monkeypatch,
            doc_store,
            after_first_call=lambda: self._put(doc_store, clock, "late", enriched=True),
        )

        selection = worker._scan_enrichment_candidates(doc_store, limit=4)

        ids = [c["doc_id"] for c in selection.candidates]
        assert len(ids) == len(set(ids))
        assert set(ids) == {"edge", "old-2", "old-1", "old-0"}

    def test_the_selector_still_returns_a_list(
        self, temp_stores: StoreRegistry, clock: dict[str, Any]
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._older_rows_behind_enriched(doc_store, clock)

        selected = worker._select_enrichment_candidates(doc_store, limit=2)

        assert isinstance(selected, list)
        assert [c["doc_id"] for c in selected] == ["old-2", "old-1"]

    def test_a_capped_dry_run_reports_it_in_json_and_exits_zero(
        self, temp_stores: StoreRegistry, clock: dict[str, Any], monkeypatch
    ) -> None:
        self._older_rows_behind_enriched(temp_stores.knowledge.document_store, clock)
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("{}"),
        )

        result = runner.invoke(
            app,
            [
                "worker",
                "enrich",
                "--dry-run",
                "--limit",
                "1",
                "--scan-cap",
                "10",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["selected"] == 0
        assert data["scanned"] == 10
        assert data["scan_capped"] is True

    @pytest.mark.parametrize("dry_run", [True, False], ids=["dry-run", "real-run"])
    def test_a_capped_scan_prints_one_line_in_text_mode_and_exits_zero(
        self,
        temp_stores: StoreRegistry,
        clock: dict[str, Any],
        monkeypatch,
        dry_run: bool,
    ) -> None:
        self._older_rows_behind_enriched(temp_stores.knowledge.document_store, clock)
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("{}"),
        )
        args = ["worker", "enrich", "--limit", "1", "--scan-cap", "10"]

        result = runner.invoke(app, [*args, "--dry-run"] if dry_run else args)

        assert result.exit_code == 0, result.output
        text = " ".join(plain(result.stdout).split())
        line = (
            "scan stopped at the 10-row cap with 0 of 1 candidate(s) found; "
            "older documents were not examined (raise --scan-cap)"
        )
        assert text.count(line) == 1
        assert text.index(line) < text.index("worker enrich")

    def test_an_uncapped_scan_prints_no_cap_line(
        self, temp_stores: StoreRegistry, clock: dict[str, Any], monkeypatch
    ) -> None:
        self._put(temp_stores.knowledge.document_store, clock, "doc-a")
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("{}"),
        )

        result = runner.invoke(app, ["worker", "enrich", "--dry-run"])

        assert result.exit_code == 0, result.output
        assert "scan stopped" not in plain(result.stdout)

    def test_the_real_run_payload_carries_the_scan_keys(
        self, temp_stores: StoreRegistry, clock: dict[str, Any], monkeypatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._put(doc_store, clock, "doc-a")
        self._put(doc_store, clock, "doc-b", enriched=True)
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _CountingLLM(self._CANNED),
        )

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["selected"] == 1
        assert data["scanned"] == 2
        assert data["scan_capped"] is False

    def test_a_capped_real_run_payload_says_so(
        self, temp_stores: StoreRegistry, clock: dict[str, Any], monkeypatch
    ) -> None:
        self._older_rows_behind_enriched(temp_stores.knowledge.document_store, clock)
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM("{}"),
        )

        result = runner.invoke(
            app,
            [
                "worker",
                "enrich",
                "--limit",
                "1",
                "--scan-cap",
                "10",
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert (data["selected"], data["scanned"], data["scan_capped"]) == (0, 10, True)

    def test_a_zero_scan_cap_is_rejected_by_the_parser(
        self, temp_stores: StoreRegistry
    ) -> None:
        result = runner.invoke(app, ["worker", "enrich", "--scan-cap", "0"])

        assert result.exit_code == 2, result.output


class TestEnrichedContentTags:
    """``worker enrich``'s write-back must produce a parseable ``ContentTags``.

    It used to write four keys the schema forbids — ``tags``, ``auto_class``,
    ``auto_importance``, ``tag_confidence`` — so every enrichment run produced
    a ``content_tags`` the refresh path logged as ``existing_tags_malformed``
    and re-classified from scratch. The subsystem's whole output was discarded
    in silence.
    """

    @staticmethod
    def _result(**overrides):
        from trellis_workers.enrichment.service import EnrichmentResult

        base = {
            "auto_tags": ["todoist", "productivity"],
            "auto_class": "reference",
            "auto_importance": 0.8,
            "tag_confidence": 0.9,
            "success": True,
        }
        base.update(overrides)
        return EnrichmentResult(**base)

    def test_output_validates_as_content_tags(self) -> None:
        from datetime import UTC, datetime

        from trellis.schemas.classification import ContentTags
        from trellis_cli.worker import _enriched_content_tags

        out = _enriched_content_tags(None, self._result(), stamp=datetime.now(UTC))
        tags = ContentTags.model_validate(out)
        assert tags.classified_mode == "enrichment"
        assert "llm_facet" in tags.classified_by

    def test_llm_topic_guesses_do_not_land_in_the_domain_facet(self) -> None:
        """``domain`` hard-excludes; an unreviewed LLM guess cannot go there."""
        from datetime import UTC, datetime

        from trellis_cli.worker import _enriched_content_tags

        out = _enriched_content_tags(None, self._result(), stamp=datetime.now(UTC))
        assert out["domain"] == []
        assert out["custom"]["llm_tags"] == ["todoist", "productivity"]

    def test_preserves_prior_tags(self) -> None:
        from datetime import UTC, datetime

        from trellis.schemas.classification import ContentTags
        from trellis_cli.worker import _enriched_content_tags

        prior = ContentTags(
            content_type="procedure",
            domain=["ops"],
            classified_by=["structural"],
        ).model_dump(mode="json")
        out = _enriched_content_tags(prior, self._result(), stamp=datetime.now(UTC))
        assert out["content_type"] == "procedure"
        assert out["domain"] == ["ops"]
        assert out["classified_by"] == ["structural", "llm_facet"]

    def test_classified_at_is_a_real_datetime(self) -> None:
        """``model_copy`` does not coerce — a string stamp would survive as one."""
        from datetime import UTC, datetime

        from trellis.schemas.classification import ContentTags
        from trellis_cli.worker import _enriched_content_tags

        out = _enriched_content_tags(None, self._result(), stamp=datetime.now(UTC))
        assert ContentTags.model_validate(out).classified_at is not None


class TestEnrichPreservesRecency:
    """A whole-corpus tagging pass must not re-date the corpus (#406).

    Why the write is metadata-only, and why the enrichment pass is the widest
    exposure of the five, are argued once at the call site in
    ``_run_batch_enrichment`` — not restated here.

    Two tests rather than one because ``_select_enrichment_candidates``
    filters on nothing but ``content_tags``: a ``superseded`` row is an
    ordinary candidate, and ``superseded`` is the one lifecycle state that
    reaches ``mutate.retention._classify_document``'s age gate. The stamp
    assertion alone would not catch a regression that only that gate sees.
    """

    _CANNED = json.dumps(
        {
            "tags": ["alpha"],
            "class": "reference",
            "summary": "A summary.",
            "importance": 0.6,
            "tag_confidence": 0.9,
            "class_confidence": 0.9,
        }
    )

    def test_enrich_keeps_the_prior_updated_at(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """Fails against the un-fixed call site, which re-stamps every row."""
        from datetime import timedelta

        doc_store = temp_stores.knowledge.document_store
        clock = fake_document_clock(monkeypatch)
        now = clock["now"]

        clock["now"] = now - timedelta(days=365)
        doc_store.put("doc-x", "enrich me", {"title": "X"})
        before = doc_store.get("doc-x")["updated_at"]

        clock["now"] = now
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1
        doc = doc_store.get("doc-x")
        # The enrichment landed...
        assert doc["metadata"]["content_tags"]["classified_mode"] == "enrichment"
        # ...and the row does not claim to have been modified by it.
        assert doc["updated_at"] == before

    def test_an_enriched_superseded_row_still_ages_out_of_retention(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The retention age gate, which nothing masks.

        ``retention.prune`` with ``lifecycle_states=["superseded"]`` means
        "archive superseded rows older than N days", and
        ``_classify_document`` implements *older* as
        ``updated_at or created_at``. Un-fixed, enriching a year-old
        superseded note reset its age to zero and shielded it from the prune
        for a further 30 days — the criterion measuring time since the
        enrichment run rather than the age it claims to.

        The ``enriched == 1`` assertion is load-bearing beyond a smoke check:
        it is what pins "``_select_enrichment_candidates`` applies no
        lifecycle filter", the premise the whole paragraph above rests on. Add
        such a filter and this line fails rather than the argument silently
        becoming false.
        """
        from datetime import timedelta

        from trellis.mutate.retention import RetentionCriteria, resolve_candidates
        from trellis.schemas.classification import LIFECYCLE_KEY

        doc_store = temp_stores.knowledge.document_store
        clock = fake_document_clock(monkeypatch)
        now = clock["now"]

        clock["now"] = now - timedelta(days=365)
        doc_store.put(
            "doc-stale",
            "a year-old note that has since been replaced",
            {"title": "Stale", LIFECYCLE_KEY: {"state": "superseded"}},
        )

        clock["now"] = now
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["enriched"] == 1

        report = resolve_candidates(
            RetentionCriteria(lifecycle_states=["superseded"], older_than_days=30),
            temp_stores,
        )
        assert [(c.item_id, c.reason_code) for c in report.candidates] == [
            ("doc-stale", "lifecycle_stale")
        ]


class TestEnrichSurvivesAConcurrentWrite:
    """#421 — the write-back must not revert a write made inside the LLM window.

    ``_select_enrichment_candidates`` hands back snapshots; ``batch_enrich``
    then runs *all N* model calls to completion before the first write. On a
    corpus-scale batch that window is minutes, and the un-fixed write-back
    landed ``doc["content"]`` and ``doc["metadata"]`` from before it — so a
    concurrent write was reverted with no error and no log line.

    Post-#406/#418 the revert is worse than a lost update: the write correctly
    passes ``preserve_updated_at=True``, so the row keeps the *losing* writer's
    stamp while holding pre-LLM content, and
    ``retrieve.file_context``'s ``newest_item_at`` — the #307 hook's staleness
    gate — reads a timestamp the content does not correspond to.

    The race is simulated where it actually happens: the stub model performs
    the concurrent write from inside ``generate``, so it lands between
    selection and the write-back exactly as a second process would. The writer
    is a *second* store instance on the same file, which is the real
    deployment shape (host CLI + container, one bind-mounted data dir).
    """

    _CANNED = json.dumps(
        {
            "tags": ["alpha"],
            "class": "reference",
            "summary": "A summary.",
            "importance": 0.6,
            "tag_confidence": 0.9,
            "class_confidence": 0.9,
        }
    )

    @staticmethod
    def _llm_that_writes(canned: str, side_effect) -> _StubLLM:
        """A stub model that performs ``side_effect`` on its first call."""

        class _Racing(_StubLLM):
            def __init__(self) -> None:
                super().__init__(canned)
                self._fired = False

            async def generate(self, **kwargs):
                if not self._fired:
                    self._fired = True
                    side_effect()
                return await super().generate(**kwargs)

        return _Racing()

    def test_the_concurrent_content_survives_and_the_tags_still_land(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The core of #421. Fails against the un-fixed write-back.

        Both halves are asserted together on purpose: a fix that protected the
        content by skipping the write would pass the first assertion and lose
        the enrichment, which is the other way this can silently fail.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "the original body", {"title": "X"})

        def concurrent_write() -> None:
            doc_store.put(
                "doc-x",
                "the body a second writer stored mid-batch",
                {"title": "X", "written_by": "the other process"},
            )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, concurrent_write
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 1

        doc = doc_store.get("doc-x")
        assert doc["content"] == "the body a second writer stored mid-batch"
        # The metadata half of the same lost update, which a content-hash
        # check cannot see: the concurrent writer's own key survives too.
        assert doc["metadata"]["written_by"] == "the other process"
        assert doc["metadata"]["content_tags"]["classified_mode"] == "enrichment"
        assert doc["metadata"]["auto_importance"] == pytest.approx(0.6)
        from trellis.core.hashing import content_hash

        (judged,) = temp_stores.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED
        )
        assert judged.payload["input_digest"]["hash"] == content_hash(
            "the original body"
        )

    def test_the_race_is_counted(self, temp_stores: StoreRegistry, monkeypatch) -> None:
        """A silent merge would hide a real signal about deployment concurrency."""
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "the original body", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, lambda: doc_store.put("doc-x", "rewritten", {})
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["stale_snapshot"] == 1

    def test_the_counter_reads_zero_when_nothing_raced(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """Paired with the test above so neither arm can drift to a constant."""
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "the original body", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 1
        assert data["stale_snapshot"] == 0
        assert data["vanished"] == 0

    def test_the_losing_writers_stamp_is_left_alone(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The "row actively lies" half of #421, now honest.

        The concurrent writer stamps T. The enrichment preserves ``updated_at``
        — correctly, #418 — so before this fix the row reported "current as of
        T" while holding the *pre-LLM* content. Now the content at T is the
        content the row holds, so the same preserved stamp is true.

        Asserted against the seeded stamp, not merely against itself: the
        ``fake_document_clock`` caveat is that a stamp comparison passes
        vacuously if the patch missed.
        """
        from datetime import timedelta

        doc_store = temp_stores.knowledge.document_store
        clock = fake_document_clock(monkeypatch)
        now = clock["now"]

        clock["now"] = now - timedelta(days=365)
        doc_store.put("doc-x", "the original body", {"title": "X"})

        concurrent_stamp = now - timedelta(days=1)

        def concurrent_write() -> None:
            clock["now"] = concurrent_stamp
            doc_store.put("doc-x", "the concurrent body", {"title": "X"})
            clock["now"] = now

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, concurrent_write
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output

        doc = doc_store.get("doc-x")
        assert doc["updated_at"] == concurrent_stamp.isoformat()
        assert doc["content"] == "the concurrent body"

    def test_the_enrichment_merges_onto_the_current_tag_bag(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The prior tags come from the re-read, not from the snapshot.

        ``_enriched_content_tags`` derives ``custom`` and ``classified_by``
        from the prior value, so taking that prior from the pre-LLM snapshot
        would revert a concurrent tag write while the content survived — the
        same defect, one key deeper.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "the original body", {"title": "X"})

        def concurrent_tag_write() -> None:
            doc = doc_store.get("doc-x")
            doc_store.put(
                "doc-x",
                doc["content"],
                {**doc["metadata"], "content_tags": {"custom": {"k": ["v"]}}},
            )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, concurrent_tag_write
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output

        custom = doc_store.get("doc-x")["metadata"]["content_tags"]["custom"]
        assert custom["k"] == ["v"]
        assert custom["llm_tags"] == ["alpha"]

    def test_a_document_deleted_mid_batch_is_not_resurrected(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """``put`` on a missing id inserts, which would undo the delete.

        Un-guarded the row comes back carrying pre-LLM content and a fresh
        ``created_at``, with nothing recording that it had been removed.
        """
        doc_store = temp_stores.knowledge.document_store
        doc_store.put("doc-x", "the original body", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, lambda: doc_store.delete("doc-x")
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 0
        assert data["vanished"] == 1
        assert doc_store.get("doc-x") is None

    def _batch_with_a_redaction(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> tuple[Any, list[dict[str, Any]]]:
        """Three candidates, the middle one redacted inside the LLM window.

        Returns the store and the redacted row as it stood the moment the
        redaction landed.
        """
        from trellis.core.document_write import put_document
        from trellis.schemas.classification import LIFECYCLE_KEY

        doc_store = temp_stores.knowledge.document_store
        redacted_row: list[dict[str, Any]] = []
        for doc_id in ("doc-a", "doc-b", "doc-c"):
            doc_store.put(doc_id, f"the body of {doc_id}", {"title": doc_id})

        def redact() -> None:
            put_document(
                doc_store,
                None,
                "doc-b",
                "",
                {
                    LIFECYCLE_KEY: {
                        "state": "archived",
                        "deprecation_reason": "redacted",
                    }
                },
                preserve_updated_at=False,
            )
            redacted_row.append(doc_store.get("doc-b"))

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(self._CANNED, redact),
        )
        return doc_store, redacted_row

    def test_a_document_redacted_mid_batch_is_skipped_and_counted(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The derived tags came from text that is gone, so they are dropped.

        Counted in its own bucket: not ``enriched`` (nothing was written), not
        ``vanished`` (the blank row is still there), and no judged event, which
        would record a classification the store does not hold.
        """
        doc_store, redacted_row = self._batch_with_a_redaction(temp_stores, monkeypatch)

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 2
        assert data["skipped_redacted"] == 1
        assert data["vanished"] == 0
        assert data["failed"] == 0
        # Byte-identical to the row the redaction left: no derived key, and
        # the stamp the pass would have preserved is untouched.
        assert doc_store.get("doc-b") == redacted_row[0]
        assert "content_tags" not in redacted_row[0]["metadata"]
        for doc_id in ("doc-a", "doc-c"):
            tags = doc_store.get(doc_id)["metadata"]["content_tags"]
            assert tags["classified_mode"] == "enrichment"
        judged = temp_stores.operational.event_log.get_events(
            event_type=EventType.MEMORY_OP_JUDGED
        )
        assert sorted(e.payload["subject_ref"]["ref_id"] for e in judged) == [
            "doc-a",
            "doc-c",
        ]

    def test_a_redaction_after_the_reread_does_not_abort_the_batch(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The redaction lands between the helper's re-read and its write.

        ``put_document`` then refuses the unflagged write over the new
        tombstone. That refusal used to escape the helper and abort every row
        after it; it is the same race as the mid-batch case, counted the same.
        """
        from trellis.core import derived_metadata

        doc_store = temp_stores.knowledge.document_store
        for doc_id in ("doc-a", "doc-b", "doc-c"):
            doc_store.put(doc_id, f"the body of {doc_id}", {"title": doc_id})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        real_put = derived_metadata.put_document
        redacted_row: list[dict[str, Any]] = []

        def racing_put(store: Any, vectors: Any, doc_id: str, *args: Any, **kw: Any):
            if doc_id == "doc-b" and not redacted_row:
                redacted_row.append(_redact_row(store, "doc-b"))
            return real_put(store, vectors, doc_id, *args, **kw)

        monkeypatch.setattr(derived_metadata, "put_document", racing_put)

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["enriched"] == 2
        assert data["skipped_redacted"] == 1
        assert data["failed"] == 0
        assert doc_store.get("doc-b") == redacted_row[0]

    def test_the_redacted_count_is_in_the_text_line_only_when_non_zero(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        self._batch_with_a_redaction(temp_stores, monkeypatch)
        redacted = runner.invoke(app, ["worker", "enrich"])
        assert redacted.exit_code == 0, redacted.output
        assert "1 redacted (skipped)" in plain(redacted.stdout)

    def test_a_clean_batch_prints_no_redacted_text(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """Paired with the test above so the line cannot drift to unconditional."""
        temp_stores.knowledge.document_store.put("doc-x", "a body", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        clean = runner.invoke(app, ["worker", "enrich"])
        assert clean.exit_code == 0, clean.output
        assert "redacted" not in plain(clean.stdout)
        assert "concurrent writes" not in plain(clean.stdout)

    def test_a_clean_batch_reports_zero_redacted(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """The key is always present, so a consumer never branches on its absence."""
        temp_stores.knowledge.document_store.put("doc-x", "a body", {"title": "X"})
        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: _StubLLM(self._CANNED),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["skipped_redacted"] == 0

    def test_the_vector_mirror_carries_the_merged_metadata(
        self, temp_stores: StoreRegistry, monkeypatch
    ) -> None:
        """#338's mirror must forward what landed, not the snapshot bag.

        Mirroring ``doc["metadata"]`` would push the pre-LLM ``content_tags``
        onto the vector row — reintroducing on the semantic axis exactly the
        revert the re-read removed from the document store.
        """
        doc_store = temp_stores.knowledge.document_store
        vector_store = temp_stores.knowledge.vector_store
        doc_store.put("doc-x", "the original body", {"title": "X"})
        vector_store.upsert(
            "doc-x",
            [0.4, 0.5, 0.6],
            {"doc_id": "doc-x", "content_tags": {"classified_mode": "ingestion"}},
        )

        def concurrent_tag_write() -> None:
            doc = doc_store.get("doc-x")
            doc_store.put(
                "doc-x",
                doc["content"],
                {**doc["metadata"], "content_tags": {"custom": {"k": ["v"]}}},
            )

        monkeypatch.setattr(
            worker,
            "_require_llm_client_or_exit",
            lambda _consumer, *, command: self._llm_that_writes(
                self._CANNED, concurrent_tag_write
            ),
        )
        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])
        assert result.exit_code == 0, result.output
        assert json.loads(result.stdout.strip())["vector_rows_synced"] == 1

        doc = doc_store.get("doc-x")
        row = vector_store.get("doc-x")
        assert not vector_metadata_diverges(doc["metadata"], row["metadata"])
        assert row["metadata"]["content_tags"]["custom"]["k"] == ["v"]


class TestCurateSurvivesASecondWriter:
    """#438 — the nightly cron is not the advisory file's only writer.

    ``advisories.json`` is written by this cron, by the host ``trellis
    analyze`` advisory commands, and by the containerised ``POST
    /api/v1/advisories/generate``, all against one bind-mounted data dir.
    Before the store's stale guard the cycle silently deleted whatever
    another process had landed; after it, the refusal must not take the
    *learning* stage down instead — that stage neither reads nor writes
    this file, and a traceback here would lose it.
    """

    @staticmethod
    def _seed_scored_advisory(registry: StoreRegistry, path: Path) -> str:
        """Put one advisory in the file and enough graded packs to score it.

        The fitness loop writes ``put`` for every advisory it scores, so
        this is what makes the stage actually reach a write — without it a
        cycle with nothing to say would refuse nothing and the test would
        pass vacuously.
        """
        advisory = Advisory(
            category=AdvisoryCategory.ENTITY,
            confidence=0.7,
            message="seeded advisory",
            evidence=AdvisoryEvidence(
                sample_size=10,
                success_rate_with=0.8,
                success_rate_without=0.4,
                effect_size=0.4,
            ),
            scope="global",
        )
        AdvisoryStore(path).put(advisory)

        event_log = registry.operational.event_log
        for i in range(4):  # > _ADVISORY_MIN_PRESENTATIONS
            pack_id = f"wc-adv-pack-{i}"
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=pack_id,
                entity_type="pack",
                payload={
                    "intent": "advisory probe",
                    "domain": "wc-test",
                    "advisory_ids": [advisory.advisory_id],
                    "injected_items": [],
                    "injected_item_ids": [],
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
                    "followed_advisory_ids": [advisory.advisory_id],
                },
            )
        return advisory.advisory_id

    @staticmethod
    def _second_writer_after_load(
        monkeypatch: pytest.MonkeyPatch, path: Path
    ) -> list[str]:
        """Make another process append a row between this store's load and save.

        Patched at the store *factory*, not at any guard: the cycle gets a
        real ``AdvisoryStore`` that really loaded the file, and the file
        really moves on underneath it. That is the race, reproduced rather
        than simulated.
        """
        landed: list[str] = []
        original = worker._advisory_store_from_data_dir

        def _racing_factory() -> object:
            store = original()
            theirs = Advisory(
                category=AdvisoryCategory.SCOPE,
                confidence=0.6,
                message="written by the other process",
                evidence=AdvisoryEvidence(
                    sample_size=10,
                    success_rate_with=0.8,
                    success_rate_without=0.4,
                    effect_size=0.4,
                ),
                scope="global",
            )
            AdvisoryStore(path).put(theirs)
            landed.append(theirs.advisory_id)
            return store

        monkeypatch.setattr(worker, "_advisory_store_from_data_dir", _racing_factory)
        return landed

    def test_the_cycle_completes_and_the_other_writer_survives(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "data" / "stores" / ADVISORY_FILENAME
        self._seed_scored_advisory(temp_stores, path)
        _seed_promote_signal(temp_stores)
        landed = self._second_writer_after_load(monkeypatch, path)

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
            ],
        )

        assert result.exit_code == EXIT_STORE, result.output
        data = json.loads(result.stdout.strip())
        # The refusal is reported, not swallowed — and not as ``degraded``,
        # because nothing is broken and no operator action is required.
        assert data["status"] == "stale"
        assert data["advisory_store_stale"] is not None
        assert data["advisory_store_stale"]["code"] == "STALE_STORE_WRITE"
        assert data["advisory_store_degraded"] is None
        # NOT reported as a skipped stage: the stage really ran, and the
        # fitness loop writes per advisory, so some adjustments may already
        # have landed. ``status`` and ``advisory_store_stale`` carry it.
        assert "advisories" not in data["skipped_stages"]
        # The rest of the cycle still ran: this is a contained refusal, not
        # a crash that takes the learning stage with it.
        assert data["learning_observations"] >= 3
        # And the other process's advisory is still in the file.
        assert AdvisoryStore(path).get(landed[0]) is not None

    def test_the_text_surface_says_so_too(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A refusal honest only in ``--format json`` is one nobody reads."""
        path = tmp_path / "data" / "stores" / ADVISORY_FILENAME
        self._seed_scored_advisory(temp_stores, path)
        _seed_promote_signal(temp_stores)
        self._second_writer_after_load(monkeypatch, path)

        result = runner.invoke(
            app, ["worker", "curate", "--output-dir", str(tmp_path / "review")]
        )

        assert result.exit_code == EXIT_STORE, result.output
        assert "ADVISORY WRITE REFUSED" in result.output
        # The refusal's own message rides through, so the operator is told
        # what happened rather than only that something did.
        assert "changed after this process read it" in result.output.replace("\n", "")

    def test_a_clean_cycle_carries_no_stale_marker(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The negative control: the field must stay ``None`` on the happy path.

        Without it the cycle could report ``stale`` unconditionally and
        every assertion above would still pass.
        """
        path = tmp_path / "data" / "stores" / ADVISORY_FILENAME
        self._seed_scored_advisory(temp_stores, path)
        _seed_promote_signal(temp_stores)

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["advisory_store_stale"] is None
        assert data["status"] == "ok"
        assert "advisories" not in data["skipped_stages"]
        assert "ADVISORY WRITE REFUSED" not in plain(result.output)


class TestARefusedNightlyWriteEscalates:
    """#448 — the only *unattended* advisory writer was the silent one.

    ``trellis analyze``'s two advisory commands exit non-zero on a refused
    write — ``EXIT_STORE`` since #489, ``2`` before it — and ``POST
    /advisories/generate`` answers 409. This cron emitted JSON
    and returned 0, and emitted no event, so ``trellis analyze health``
    could not see it either — the two paths where a human is already
    watching shouted, and the one that runs at 03:30 unattended did not.

    Verified about the reference deployment rather than assumed: its
    ``curate-nightly.sh`` logs this command's JSON and reads nothing out of
    it, and the one downstream consumer (``roadmap-nightly.sh``) greps that
    log's tail for ``advisories_generated``. Neither reads ``status``, so
    before this the refusal escalated nowhere at all.

    Two halves, and the event is the load-bearing one. A non-zero exit is
    near-invisible under cron; ``WRITE_REJECTED`` is the repo's existing
    channel for a write that died before it became a Command, is already
    read by ``analyze health``, and counts *recurrence* — which is the only
    thing that separates the transient race (self-heals, needs nobody) from
    the standing two-writer conflict (needs a human).
    """

    @staticmethod
    def _rejections(registry: StoreRegistry) -> WriteHealthReport:
        return summarize_write_health(registry.operational.event_log, days=1)

    @staticmethod
    def _run(tmp_path: Path, *extra: str) -> Result:
        return runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                *extra,
            ],
        )

    def test_a_stale_refusal_is_counted_by_analyze_health(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        path = tmp_path / "data" / "stores" / ADVISORY_FILENAME
        TestCurateSurvivesASecondWriter._seed_scored_advisory(temp_stores, path)
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesASecondWriter._second_writer_after_load(monkeypatch, path)

        assert self._run(tmp_path, "--format", "json").exit_code == EXIT_STORE

        report = self._rejections(temp_stores)
        assert report.by_tool[ADVISORY_WRITER_SURFACE].boundary_rejected == 1
        # ``stale_write``, not ``config_unreadable``: the file read fine.
        # The distinction is the operator's response — nothing, versus go
        # look at a broken file — so pooling them would be a wrong signal.
        assert report.boundary_kinds[f"stale_write@{ADVISORY_FILENAME}"] == 1

    def test_a_degraded_store_is_counted_by_analyze_health(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        assert self._run(tmp_path, "--format", "json").exit_code == EXIT_STORE

        report = self._rejections(temp_stores)
        assert report.by_tool[ADVISORY_WRITER_SURFACE].boundary_rejected == 1
        assert report.boundary_kinds[f"config_unreadable@{ADVISORY_FILENAME}"] == 1

    def test_the_refusal_message_rides_the_event(
        self,
        tmp_path: Path,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """The recovery advice reaches an operator reading the event.

        Without it the count says a write was refused and nothing says
        which file or what to type, so the reader has to re-run the job
        that failed to find out.

        The CLI runs from ``tmp_path`` with a *relative* data dir, so the
        path in the message is one chosen here (#634's shape). The message
        is capped at 500 characters, and built from an absolute
        ``tmp_path`` its ``mv`` command carried pytest's basetemp: under a
        long ``--basetemp`` the cap fell inside the path and the ``mv``
        assertion failed.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRELLIS_DATA_DIR", "data")
        _seed_promote_signal(temp_stores)
        path = TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        self._run(tmp_path, "--format", "json")

        events = temp_stores.operational.event_log.get_events(
            event_type=EventType.WRITE_REJECTED, limit=10
        )
        assert len(events) == 1
        assert events[0].source == ADVISORY_WRITER_SURFACE
        msg = events[0].payload["rejections"][0]["msg"]
        assert "malformed_json" in msg
        assert f"mv {path.relative_to(tmp_path)}" in msg

    def test_a_clean_cycle_emits_nothing(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The negative control.

        Emitting unconditionally would pass every assertion above while
        making the count meaningless — and would put a permanent rejection
        on a healthy deployment's write-health report.
        """
        _seed_promote_signal(temp_stores)

        assert self._run(tmp_path, "--format", "json").exit_code == 0

        report = self._rejections(temp_stores)
        assert ADVISORY_WRITER_SURFACE not in report.by_tool
        assert report.boundary_rejected == 0

    def test_recurrence_is_what_reaches_the_operator(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """Three nights of the same refusal is a standing conflict, not a race.

        This is the property the exit code cannot carry — a cron's exit
        code is a fact about one night, and the whole complaint in #448 is
        that "self-heals" and "recurs forever" are indistinguishable from
        outside. ``repeated_collisions`` is where they separate, and it
        only reads correctly because the row carries a named ``kind`` and
        the file as its ``loc`` instead of falling to ``other@``.
        """
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        for _ in range(3):
            self._run(tmp_path, "--format", "json")

        report = self._rejections(temp_stores)
        assert report.repeated_collisions == [
            {
                "kind": "config_unreadable",
                "loc": ADVISORY_FILENAME,
                "tool": "config:advisory_file",
                "count": 3,
                # A file condition has no accepted side to rate against.
                "tool_attempts": None,
                "rate": None,
            }
        ]
        assert report.status == "warn"
        assert any("config_unreadable" in r for r in report.reasons)

    def test_recurrence_does_not_raise_the_capture_banner(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """The same three nights must **not** headline lost experience.

        ``analyze health`` is the right reader for this refusal; the
        capture banner is not. It prepends *"New experience from this
        session is NOT being saved"* to every served pack, and a refused
        advisory write stops no capture path at all — ``save_memory``,
        ``save_experience``, the capture sweep and every ingest path keep
        writing, and the advisory file is a derived artefact the next cycle
        regenerates. Left watched, the exact scenario above pinned a false
        alarm to every retrieval on a healthy deployment, which is #461's
        ``record_feedback`` half (#448).

        Driven through the real command rather than synthetic events: the
        roster guard checks the *label*, and this checks that the label the
        worker actually emits is the one that was classified.
        """
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        for _ in range(3):
            self._run(tmp_path, "--format", "json")

        # The rejections are real and counted — this is not a test of an
        # absent signal.
        assert (
            self._rejections(temp_stores)
            .by_tool[ADVISORY_WRITER_SURFACE]
            .boundary_rejected
            == 3
        )
        assert not is_capture_surface(ADVISORY_WRITER_SURFACE)
        assert (
            check_capture_health(temp_stores.operational.event_log, threshold=3) is None
        )

    def test_both_format_surfaces_exit_the_same_way(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """Executed parity, not the AST scan's structural one.

        ``tests/unit/test_format_exit_parity_rule.py`` proves a non-zero
        exit is *reachable* from both arms; it says nothing about whether
        the same input produces it on both. #437's defect was that a
        machine caller doing the documented thing was strictly worse off
        than one scraping human prose, and that is the claim here.
        """
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        text = self._run(tmp_path)
        json_run = self._run(tmp_path, "--format", "json")

        assert text.exit_code == json_run.exit_code == EXIT_STORE

    def test_the_loop_path_exits_on_its_last_cycle(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """``--interval`` funnels into the same exit rule as the single shot.

        A second surface inside one command is how the first divergence got
        in, so the loop's result is fed to the same helper rather than
        given a rule of its own.
        """
        _seed_promote_signal(temp_stores)
        TestCurateSurvivesADegradedAdvisoryStore._corrupt_advisory_file(tmp_path)

        result = worker._run_curate_loop(
            interval=1,
            output_dir=tmp_path / "review",
            days=30,
            dry_run=False,
            skip_noise_tags=False,
            skip_advisories=False,
            skip_learning=False,
            no_meta_trace=True,
            output_format="json",
            max_cycles=1,
        )

        assert result is not None
        assert result.status == "degraded"
        with pytest.raises(typer.Exit) as exc:
            worker._exit_if_advisory_write_refused(result)
        assert exc.value.exit_code == EXIT_STORE

    def test_a_clean_loop_cycle_does_not_exit(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        """Negative control for the loop rule, and for ``None``.

        ``_exit_if_advisory_write_refused`` raising unconditionally would
        satisfy every assertion above.
        """
        _seed_promote_signal(temp_stores)

        result = worker._run_curate_loop(
            interval=1,
            output_dir=tmp_path / "review",
            days=30,
            dry_run=False,
            skip_noise_tags=False,
            skip_advisories=False,
            skip_learning=False,
            no_meta_trace=True,
            output_format="json",
            max_cycles=1,
        )

        assert result is not None
        worker._exit_if_advisory_write_refused(result)
        worker._exit_if_advisory_write_refused(None)


class TestWorkerLlmRouting:
    """Each LLM-backed worker command builds its client from its own route."""

    @pytest.mark.parametrize(
        ("command", "consumer"),
        [
            ("enrich", LLMConsumer.ENRICHMENT),
            ("mine-precedents", LLMConsumer.PRECEDENT_MINING),
        ],
    )
    def test_the_command_names_its_consumer(
        self,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        command: str,
        consumer: LLMConsumer,
    ) -> None:
        seen: list[tuple[LLMConsumer, str]] = []

        def _record(consumer_arg: LLMConsumer, *, command: str) -> _StubLLM:
            seen.append((consumer_arg, command))
            return _StubLLM("[]")

        monkeypatch.setattr(worker, "_require_llm_client_or_exit", _record)
        result = runner.invoke(
            app, ["worker", command, "--dry-run", "--format", "json"]
        )
        assert result.exit_code == 0, result.output
        assert seen == [(consumer, f"worker {command}")]

    def test_the_consumer_reaches_the_registry(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        registry = MagicMock()
        client = object()
        registry.build_llm_client.return_value = client
        monkeypatch.setattr(worker, "_get_registry", lambda: registry)
        built = worker._require_llm_client_or_exit(
            LLMConsumer.PRECEDENT_MINING, command="worker mine-precedents"
        )
        assert built is client
        registry.build_llm_client.assert_called_once_with(
            consumer=LLMConsumer.PRECEDENT_MINING
        )

    @pytest.mark.parametrize("fmt", ["text", "json"])
    def test_a_malformed_route_exits_store_on_either_format(
        self, temp_stores: StoreRegistry, tmp_path: Path, fmt: str
    ) -> None:
        """Not the "no LLM configured" exit: there is a config line to fix.

        Runs the real chain — config file, registry, route resolution, the
        root CLI boundary — because ``_require_llm_client_or_exit`` passing
        the error through is the whole behaviour under test.
        """
        _write_config(
            tmp_path / "config",
            "llm:\n"
            "  provider: openai\n"
            "  api_key_env: OPENAI_API_KEY\n"
            "  routes:\n"
            "    enrichment: deep\n",
        )
        _reset_registry()
        result = runner.invoke(app, ["worker", "enrich", "--format", fmt])
        assert result.exit_code == EXIT_STORE, result.output
        if fmt == "json":
            payload = json.loads(result.stdout.strip())
            assert payload["status"] == "error"
            assert payload["error_type"] == "LLMRoutingError"
            assert payload["setting"] == "llm.routes.enrichment"
        else:
            assert "(defined: none)" in plain(result.output)


class TestWorkerCurateRetiresQueryRows:
    """#960 — the nightly cycle reports the QUERY rows its filter retired."""

    def test_a_function_word_row_is_suppressed_and_counted(
        self, tmp_path: Path, temp_stores: StoreRegistry
    ) -> None:
        path = Path(temp_stores.stores_dir) / ADVISORY_FILENAME
        row = Advisory(
            advisory_id="adv-query-seeded",
            category=AdvisoryCategory.QUERY,
            confidence=0.6,
            message="seeded",
            evidence=AdvisoryEvidence(
                sample_size=7,
                success_rate_with=0.8,
                success_rate_without=0.2,
                effect_size=0.6,
            ),
            scope="global",
            metadata={"keyword": "for"},
        )
        AdvisoryStore(path).put(row)
        event_log = temp_stores.operational.event_log
        for i in range(2):
            event_log.emit(
                EventType.PACK_ASSEMBLED,
                source="test",
                entity_id=f"q-pack-{i}",
                entity_type="pack",
                payload={
                    "intent": "widget for rollout",
                    "domain": "wc-test",
                    "injected_items": [],
                    "injected_item_ids": [],
                },
            )
            event_log.emit(
                EventType.FEEDBACK_RECORDED,
                source="test",
                entity_id=f"q-pack-{i}",
                entity_type="pack",
                payload={"pack_id": f"q-pack-{i}", "success": True},
            )

        result = runner.invoke(
            app,
            [
                "worker",
                "curate",
                "--output-dir",
                str(tmp_path / "review"),
                "--format",
                "json",
                "--skip-noise-tags",
                "--skip-learning",
            ],
        )

        assert result.exit_code == 0, result.output
        data = json.loads(result.stdout.strip())
        assert data["advisory_query_rows_retired"] == 1
        # Two packs: too few for the off-by-default frequency rule to preview.
        assert data["advisory_query_df_preview"] is None
        after = AdvisoryStore(path).get(row.advisory_id)
        assert after is not None
        assert after.status == AdvisoryStatus.SUPPRESSED
        assert after.retired_by is not None


class TestWorkerEnrichEgress:
    """Labelled documents are not sent to a route that is not declared local."""

    ENRICHMENT = json.dumps(
        {
            "tags": ["alpha"],
            "class": "reference",
            "summary": "Summary.",
            "importance": 0.6,
            "class_confidence": 0.9,
        }
    )

    def _seed(self, doc_store: Any) -> None:
        doc_store.put("doc-plain", "plain body", {"title": "Plain"})
        doc_store.put(
            "doc-secret",
            "secret body",
            {"data_classification": {"sensitivity": "confidential"}},
        )
        doc_store.put(
            "doc-locked",
            "locked body",
            {"data_classification": {"sensitivity": "restricted"}},
        )

    def _stub(self, monkeypatch: pytest.MonkeyPatch) -> _CountingLLM:
        llm = _CountingLLM(self.ENRICHMENT)
        monkeypatch.setattr(
            worker, "_require_llm_client_or_exit", lambda _consumer, *, command: llm
        )
        return llm

    def test_dry_run_reports_the_skip_in_both_formats(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._seed(temp_stores.knowledge.document_store)
        self._stub(monkeypatch)

        as_json = runner.invoke(
            app, ["worker", "enrich", "--dry-run", "--format", "json"]
        )
        assert as_json.exit_code == 0, as_json.output
        payload = json.loads(as_json.stdout.strip())
        assert payload["skipped_egress_withheld"] == 2

        as_text = runner.invoke(app, ["worker", "enrich", "--dry-run"])
        assert as_text.exit_code == 0, as_text.output
        assert f"egress_withheld: {payload['skipped_egress_withheld']} document(s)" in (
            plain(as_text.output)
        )

    def test_a_live_run_sends_only_unlabelled_text_and_reports_the_skip(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_store = temp_stores.knowledge.document_store
        self._seed(doc_store)
        llm = self._stub(monkeypatch)

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip())
        assert payload["enriched"] == 1
        assert payload["skipped_egress_withheld"] == 2
        assert len(llm.prompts) == 1
        assert "plain body" in llm.prompts[0]
        assert "secret" not in llm.prompts[0]
        assert "locked" not in llm.prompts[0]
        for doc_id in ("doc-secret", "doc-locked"):
            assert "content_tags" not in doc_store.get(doc_id)["metadata"]
        # No document text, title or id leaks into the report beyond what it printed.
        assert "doc-secret" not in result.stdout
        assert "secret body" not in result.stdout

        text = runner.invoke(app, ["worker", "enrich", "--reenrich"])
        assert text.exit_code == 0, text.output
        assert "egress_withheld: 2 document(s)" in plain(text.output)

    def test_a_route_declared_local_sends_them_and_reports_zero(
        self,
        temp_stores: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
    ) -> None:
        self._seed(temp_stores.knowledge.document_store)
        llm = self._stub(monkeypatch)
        # A route declared local is the operator's, in the llm: block.
        monkeypatch.setattr(
            worker,
            "_get_registry",
            lambda: _LocalRouteRegistry(temp_stores),
        )

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip())
        assert payload["skipped_egress_withheld"] == 0
        assert payload["enriched"] == 3
        assert len(llm.prompts) == 3

    def test_the_exit_code_does_not_depend_on_the_format(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self._seed(temp_stores.knowledge.document_store)
        self._stub(monkeypatch)
        as_json = runner.invoke(
            app, ["worker", "enrich", "--dry-run", "--format", "json"]
        )
        as_text = runner.invoke(app, ["worker", "enrich", "--dry-run"])
        assert as_json.exit_code == as_text.exit_code == 0

    @pytest.mark.parametrize("local", [False, True])
    def test_the_gate_reads_the_enrichment_route_not_another_consumers(
        self, temp_stores: StoreRegistry, monkeypatch: pytest.MonkeyPatch, local: bool
    ) -> None:
        from tests.llm_routes import TierRoutedRegistry, per_consumer_config
        from trellis.llm.routing import LLMConsumer

        self._seed(temp_stores.knowledge.document_store)
        llm = self._stub(monkeypatch)
        config = per_consumer_config(LLMConsumer.ENRICHMENT, local=local)
        monkeypatch.setattr(
            worker, "_get_registry", lambda: TierRoutedRegistry(temp_stores, config)
        )

        result = runner.invoke(app, ["worker", "enrich", "--format", "json"])

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout.strip())
        assert payload["skipped_egress_withheld"] == (0 if local else 2)
        assert payload["enriched"] == (3 if local else 1)
        assert len(llm.prompts) == payload["enriched"]


class _LocalRouteRegistry:
    """The real registry, with the ``llm:`` route declared local."""

    def __init__(self, inner: StoreRegistry) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def llm_route(self, consumer: Any = None) -> Any:
        from trellis.llm.routing import resolve_llm_route

        return resolve_llm_route({"local": True}, consumer)


class TestCaptureTextEgressLine:
    """The egress line is not tied to the reconcile flag that raises its count."""

    @staticmethod
    def _text(*, reconcile_enabled: bool, withheld: int) -> str:
        from trellis_workers.session_capture.models import CaptureReport

        report = CaptureReport(
            transcripts_root="transcripts",
            dry_run=True,
            reconcile_enabled=reconcile_enabled,
        )
        report.candidates_skipped_egress_withheld = withheld
        with worker.console.capture() as captured:
            worker._render_capture_text(report.to_payload())
        return " ".join(plain(captured.get()).split())

    @pytest.mark.parametrize("reconcile_enabled", [False, True])
    def test_a_nonzero_count_is_printed(self, reconcile_enabled: bool) -> None:
        text = self._text(reconcile_enabled=reconcile_enabled, withheld=2)
        assert "egress_withheld: 2 candidate(s) not judged" in text
        assert (
            "withheld (labelled above internal, label unreadable, or an orphan chunk)"
            in text
        )

    @pytest.mark.parametrize("reconcile_enabled", [False, True])
    def test_a_zero_count_prints_nothing(self, reconcile_enabled: bool) -> None:
        assert "egress_withheld" not in self._text(
            reconcile_enabled=reconcile_enabled, withheld=0
        )
