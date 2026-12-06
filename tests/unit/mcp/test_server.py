"""Tests for MCP macro tool server functions."""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import structlog
from mcp.shared.exceptions import MCPError
from mcp.types import INTERNAL_ERROR, INVALID_PARAMS
from structlog.testing import capture_logs

import trellis.mcp.server as server_mod
import trellis.mcp.tools.context as context_tools_mod
import trellis.mcp.tools.experience_knowledge as experience_tools_mod
import trellis.mcp.wiring as wiring_mod
from tests.duplicate_trace import graph_state, synthetic_trace
from tests.mined_precedents import emit_historical_miner_row, promote_through_executor
from tests.structlog_isolation import clear_cached_logger_proxies
from tests.unit.mcp.conftest import unwrap_tool
from trellis.core import knobs
from trellis.core.hashing import content_hash
from trellis.core.write_config import MINHASH_SEED_MAX_DOCS_ENV
from trellis.errors import ConfigError, StoreError
from trellis.llm.routing import LLMConsumer
from trellis.mcp.server import MUTATION_FAILED, RESOURCE_NOT_FOUND
from trellis.mcp.server import (
    get_context as _get_context,
)
from trellis.mcp.server import (
    get_graph as _get_graph,
)
from trellis.mcp.server import (
    get_lessons as _get_lessons,
)
from trellis.mcp.server import (
    get_objective_context as _get_objective_context,
)
from trellis.mcp.server import (
    get_sectioned_context as _get_sectioned_context,
)
from trellis.mcp.server import (
    get_task_context as _get_task_context,
)
from trellis.mcp.server import (
    record_feedback as _record_feedback,
)
from trellis.mcp.server import (
    save_experience as _save_experience,
)
from trellis.mcp.server import (
    save_knowledge as _save_knowledge,
)
from trellis.mcp.server import (
    save_memory as _save_memory,
)
from trellis.mcp.server import (
    search as _search,
)
from trellis.mutate import MutationExecutor, build_curate_executor
from trellis.mutate.commands import Command, CommandStatus, Operation
from trellis.retrieve.withholding import (
    WithheldGroup,
    WithholdingSummary,
    format_withholding_note,
)
from trellis.schemas.advisory import Advisory, AdvisoryCategory, AdvisoryEvidence
from trellis.schemas.classification import LIFECYCLE_KEY
from trellis.schemas.policy import Policy, PolicyRule, PolicyScope
from trellis.schemas.well_known import APPLIES_TO, CONCEPT, SOFTWARE_APPLICATION
from trellis.stores.advisory_store import AdvisoryStore
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

get_context = unwrap_tool(_get_context)
get_graph = unwrap_tool(_get_graph)
get_lessons = unwrap_tool(_get_lessons)
get_objective_context = unwrap_tool(_get_objective_context)
get_sectioned_context = unwrap_tool(_get_sectioned_context)
get_task_context = unwrap_tool(_get_task_context)
record_feedback = unwrap_tool(_record_feedback)
save_experience = unwrap_tool(_save_experience)
save_knowledge = unwrap_tool(_save_knowledge)
save_memory = unwrap_tool(_save_memory)
search = unwrap_tool(_search)


# ``_suppress_structlog`` and ``temp_registry`` come from conftest.py.


# ---------------------------------------------------------------------------
# get_context
# ---------------------------------------------------------------------------


class TestGetContext:
    def test_empty_intent_raises_invalid_params(self) -> None:
        for arg in ("", "   "):
            with pytest.raises(MCPError) as excinfo:
                get_context(arg)
            assert excinfo.value.error.code == INVALID_PARAMS
            assert "intent must not be empty" in excinfo.value.error.message
            assert excinfo.value.error.data == {"field": "intent"}

    def test_no_results_returns_message(self) -> None:
        result = get_context("something obscure")
        assert "No context found" in result

    def test_returns_matching_documents(self, temp_registry: StoreRegistry) -> None:
        doc_store = temp_registry.knowledge.document_store
        doc_store.put(
            "doc1", "How to deploy the platform safely", metadata={"domain": "platform"}
        )

        result = get_context("deploy platform")
        # Should find the doc via FTS
        assert isinstance(result, str)
        assert len(result) > 0

    def test_returns_matching_graph_nodes(self, temp_registry: StoreRegistry) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="n1",
            node_type="concept",
            properties={"name": "deployment pipeline"},
        )

        result = get_context("deployment")
        assert isinstance(result, str)
        # The node name should appear in the markdown output
        assert "deployment" in result.lower()

    def test_deduplicates_results(self, temp_registry: StoreRegistry) -> None:
        doc_store = temp_registry.knowledge.document_store
        doc_store.put("d1", "duplicate content about testing")
        doc_store.put("d1", "duplicate content about testing")  # same id

        result = get_context("testing")
        assert isinstance(result, str)


class TestGetContextRunId:
    """``run_id`` reaches PACK_ASSEMBLED through the MCP seam.

    The whole payoff of the pack-side attribution depends on an agent
    being able to pass a run id: ``record_feedback`` carries none, so if
    the MCP tool drops the kwarg every MCP-served pack stays in the
    join's ``unknown-run`` bucket with the fields still nominally present.
    """

    @staticmethod
    def _pack_payload(registry: StoreRegistry) -> dict[str, Any]:
        events = registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 1
        return events[0].payload

    def test_run_id_and_derived_intent_family_reach_the_event(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put(
            "doc1", "How to validate the pii convention"
        )

        get_context("validate the pii convention", run_id="run-42")

        payload = self._pack_payload(temp_registry)
        assert payload["run_id"] == "run-42"
        assert payload["intent_family"] == "validation_diagnostics"

    def test_run_id_reaches_the_sectioned_path(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put(
            "doc1", "How to validate the pii convention"
        )

        get_context(
            "validate the pii convention",
            run_id="run-43",
            sections=[{"name": "All"}],
        )

        assert self._pack_payload(temp_registry)["run_id"] == "run-43"

    def test_omitted_run_id_is_none_not_empty_string(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Empty means "no run identity" — the join's ``unknown-run``
        bucket, not a run literally named ``""``."""
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context("deploy platform")

        assert self._pack_payload(temp_registry)["run_id"] is None


class TestGetContextSearchBudgetDefaultsWiring:
    """``get_context_max_tokens``/``get_context_max_items``/``search_max_tokens`` --
    settings-registry knobs for the flat (non-sectioned) path only. The
    ``sections=`` layout keeps resolving its budget from
    ``registry.budget_config`` alone (see
    ``_GET_CONTEXT_SECTIONS_LEGACY_MAX_TOKENS``'s docstring in
    ``mcp/server.py``) -- proven here, not just asserted, by showing that
    a settings override moving the flat path leaves the sectioned path's
    resolved budget unchanged.
    """

    @staticmethod
    def _pack_payload(registry: StoreRegistry) -> dict[str, Any]:
        events = registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 1
        return events[0].payload

    def test_get_context_identity_no_settings_file_keeps_shipped_defaults(
        self, temp_registry: StoreRegistry
    ) -> None:
        """No settings.json at all: the resolved flat budget is exactly
        the pre-this-PR literals (50 items / 2000 tokens) -- zero
        behaviour change.
        """
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")

        get_context("deploy platform")

        payload = self._pack_payload(temp_registry)
        assert payload["budget_max_items"] == 50
        assert payload["budget_max_tokens"] == 2000

    def test_get_context_settings_only_override_changes_the_default_budget(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.settings_store import SettingsStore

        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")
        assert temp_registry.stores_dir is not None
        store = SettingsStore(temp_registry.stores_dir / "settings.json")
        store.set("get_context_max_tokens", 777)
        store.set("get_context_max_items", 3)

        get_context("deploy platform")

        payload = self._pack_payload(temp_registry)
        assert payload["budget_max_items"] == 3
        assert payload["budget_max_tokens"] == 777

    def test_get_context_explicit_max_tokens_still_wins_over_settings(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.settings_store import SettingsStore

        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")
        assert temp_registry.stores_dir is not None
        SettingsStore(temp_registry.stores_dir / "settings.json").set(
            "get_context_max_tokens", 777
        )

        get_context("deploy platform", max_tokens=321)

        assert self._pack_payload(temp_registry)["budget_max_tokens"] == 321

    def test_sections_layout_ignores_the_get_context_max_tokens_override(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.settings_store import SettingsStore

        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")

        get_context("deploy platform", sections=[{"name": "All"}])

        assert temp_registry.stores_dir is not None
        SettingsStore(temp_registry.stores_dir / "settings.json").set(
            "get_context_max_tokens", 99999
        )
        get_context("deploy platform", sections=[{"name": "All"}])

        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 2
        baseline, overridden = events[0].payload, events[1].payload
        assert (
            overridden["token_budget_effective"] == baseline["token_budget_effective"]
        )

    def test_search_identity_no_settings_file_keeps_shipped_default(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")

        search("deploy platform")

        assert self._pack_payload(temp_registry)["budget_max_tokens"] == 2000

    def test_search_settings_only_override_changes_the_default_budget(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.settings_store import SettingsStore

        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")
        assert temp_registry.stores_dir is not None
        SettingsStore(temp_registry.stores_dir / "settings.json").set(
            "search_max_tokens", 555
        )

        search("deploy platform")

        assert self._pack_payload(temp_registry)["budget_max_tokens"] == 555

    def test_search_explicit_max_tokens_still_wins_over_settings(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.settings_store import SettingsStore

        temp_registry.knowledge.document_store.put("doc1", "deploy the platform safely")
        assert temp_registry.stores_dir is not None
        SettingsStore(temp_registry.stores_dir / "settings.json").set(
            "search_max_tokens", 555
        )

        search("deploy platform", max_tokens=111)

        assert self._pack_payload(temp_registry)["budget_max_tokens"] == 111


class TestGetContextRetrievalPhase:
    """``retrieval_phase`` and ``refresh`` reach PACK_ASSEMBLED through the MCP seam.

    ``retrieval_phase`` distinguishes a pre-work pack from a post-hoc one
    retrieved after a stop hook; an unknown value must be refused at the
    MCP boundary, not silently stored, mirroring ``TestGetContextRunId``.
    """

    @staticmethod
    def _pack_payload(registry: StoreRegistry) -> dict[str, Any]:
        events = registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 1
        return events[0].payload

    def test_unknown_value_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_context("deploy platform", retrieval_phase="bogus")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "retrieval_phase" in excinfo.value.error.message
        assert excinfo.value.error.data == {"retrieval_phase": "bogus"}

    def test_unknown_value_raises_invalid_params_on_sectioned_path(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_context(
                "deploy platform",
                retrieval_phase="bogus",
                sections=[{"name": "All"}],
            )
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "retrieval_phase" in excinfo.value.error.message

    def test_unknown_value_is_not_silently_stored(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")
        with pytest.raises(MCPError):
            get_context("deploy platform", retrieval_phase="bogus")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 0

    @pytest.mark.parametrize("phase", ["pre_work", "mid_task", "post_hoc"])
    def test_allowed_value_round_trips_to_the_event(
        self, temp_registry: StoreRegistry, phase: str
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context("deploy platform", retrieval_phase=phase)

        assert self._pack_payload(temp_registry)["retrieval_phase"] == phase

    def test_allowed_value_round_trips_on_the_sectioned_path(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context(
            "deploy platform",
            retrieval_phase="post_hoc",
            sections=[{"name": "All"}],
        )

        assert self._pack_payload(temp_registry)["retrieval_phase"] == "post_hoc"

    def test_omitted_retrieval_phase_is_none(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context("deploy platform")

        assert self._pack_payload(temp_registry)["retrieval_phase"] is None

    def test_refresh_true_is_recorded_true_through_the_mcp_seam(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context("deploy platform", session_id="sess-rp", refresh=True)

        assert self._pack_payload(temp_registry)["refresh"] is True

    def test_omitted_refresh_is_recorded_false_through_the_mcp_seam(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put("doc1", "deploy the platform")

        get_context("deploy platform")

        assert self._pack_payload(temp_registry)["refresh"] is False


class TestGetContextRefresh:
    """``refresh`` bypasses session dedup end-to-end through the MCP tool (#258)."""

    def test_refresh_reserves_previously_served_item(
        self, temp_registry: StoreRegistry
    ) -> None:
        doc_store = temp_registry.knowledge.document_store
        doc_store.put(
            "doc1", "How to deploy the platform safely", metadata={"domain": "platform"}
        )

        first = get_context("deploy platform", session_id="sess-mcp")
        assert "deploy" in first.lower()

        # Same session, unchanged content → the only item is deduped away.
        second = get_context("deploy platform", session_id="sess-mcp")
        assert "No context found" in second

        # refresh=True bypasses session dedup for this call only.
        refreshed = get_context("deploy platform", session_id="sess-mcp", refresh=True)
        assert "deploy" in refreshed.lower()

        # Bypass is scoped to that one call — the next default call dedups.
        after = get_context("deploy platform", session_id="sess-mcp")
        assert "No context found" in after


class TestGetContextDomainFilter:
    """``domain=`` routes onto the ``content_tags`` facet path (#254).

    The old scalar ``metadata.domain`` filter compiled to hard equality
    and hard-excluded every document missing the key — and since almost
    nothing carries a scalar ``domain``, a ``domain=``-scoped call
    returned an empty pack. ``domain`` now routes onto the facet path,
    which default-passes documents lacking the facet while still
    positively matching (and narrowing out) documents that carry it.
    """

    #: Intent whose keywords appear in every fixture doc below, so the
    #: FTS axis matches them all and the domain filter is the only
    #: differentiator.
    _INTENT = "kubernetes deployment rollout strategy"

    def test_facet_domain_doc_is_returned(self, temp_registry: StoreRegistry) -> None:
        doc_store = temp_registry.knowledge.document_store
        doc_store.put(
            "facet-doc",
            "kubernetes deployment rollout notes",
            metadata={"content_tags": {"domain": ["infra"]}},
        )
        result = get_context(self._INTENT, domain="infra")
        assert "facet-doc" in result
        assert "No context found" not in result

    def test_scalar_only_domain_doc_is_returned(
        self, temp_registry: StoreRegistry
    ) -> None:
        # Docs ingested via ``ingest corpus --domain`` carry scalar
        # ``metadata.domain`` but no content_tags facet. Under facet
        # routing they default-pass (included, no positive match) —
        # the accepted migration behaviour per the implementation guide.
        doc_store = temp_registry.knowledge.document_store
        doc_store.put(
            "scalar-doc",
            "kubernetes deployment rollout runbook",
            metadata={"domain": "infra"},
        )
        result = get_context(self._INTENT, domain="infra")
        assert "scalar-doc" in result
        assert "No context found" not in result

    def test_doc_without_any_domain_key_is_returned(
        self, temp_registry: StoreRegistry
    ) -> None:
        # The core #254 regression: a domain-less doc used to be
        # hard-excluded, yielding "No context found" for the exact
        # domain-scoped call the retrieve-before-task skill recommends.
        doc_store = temp_registry.knowledge.document_store
        doc_store.put("no-domain-doc", "kubernetes deployment rollout guide")
        result = get_context(self._INTENT, domain="infra")
        assert "no-domain-doc" in result
        assert "No context found" not in result

    def test_mismatched_facet_domain_doc_is_excluded(
        self, temp_registry: StoreRegistry
    ) -> None:
        # Default-pass is not match-everything: a doc carrying a
        # *different* content_tags.domain is still narrowed out, while an
        # untagged doc passes. Proves the routing preserves positive
        # scoping rather than disabling the filter.
        doc_store = temp_registry.knowledge.document_store
        doc_store.put(
            "other-domain-doc",
            "kubernetes deployment rollout for a separate area",
            metadata={"content_tags": {"domain": ["data"]}},
        )
        doc_store.put("untagged-doc", "kubernetes deployment rollout untagged")
        result = get_context(self._INTENT, domain="infra")
        assert "untagged-doc" in result
        assert "other-domain-doc" not in result


# ---------------------------------------------------------------------------
# save_experience
# ---------------------------------------------------------------------------


class TestSaveExperience:
    def test_documented_minimal_trace_is_valid(self) -> None:
        doc = inspect.getdoc(save_experience)
        assert doc is not None
        marker = "Example valid trace:\n"
        assert marker in doc

        result = save_experience(doc.split(marker, maxsplit=1)[1])

        assert result.startswith("Trace saved:")

    def test_one_unknown_key_rejects_the_whole_trace(self) -> None:
        """The docstring's all-or-nothing claim, pinned.

        The same payload that succeeds above is rejected outright once a
        single unrecognised top-level key is added — not stored-with-the-key
        -dropped. This is the behaviour that makes a stray ``task`` or
        ``artifacts`` key cost a whole trace in production, so the
        description says so and this asserts it stays true.
        """
        doc = inspect.getdoc(save_experience)
        assert doc is not None
        payload = json.loads(doc.split("Example valid trace:\n", maxsplit=1)[1])
        payload["definitely_not_a_trace_field"] = "anything"

        with pytest.raises(MCPError) as excinfo:
            save_experience(json.dumps(payload))

        assert excinfo.value.error.code == INVALID_PARAMS

    def test_empty_trace_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            save_experience("")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "trace_json must not be empty" in excinfo.value.error.message
        assert excinfo.value.error.data == {"field": "trace_json"}

    def test_invalid_json_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            save_experience("not valid json")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "invalid trace JSON" in excinfo.value.error.message
        assert excinfo.value.error.data is not None
        assert excinfo.value.error.data["field"] == "trace_json"
        # ``error_class`` carries the pydantic exception class so the agent
        # can switch on programmatic categories without parsing prose.
        assert "error_class" in excinfo.value.error.data

    def test_invalid_trace_schema_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            save_experience('{"foo": "bar"}')
        assert excinfo.value.error.code == INVALID_PARAMS

    def test_valid_trace_is_stored(self) -> None:
        trace = {
            "source": "agent",
            "intent": "test the deployment",
            "context": {"agent_id": "test-agent"},
            "steps": [
                {
                    "step_type": "action",
                    "name": "deploy",
                    "args": {},
                    "result": {"status": "ok"},
                }
            ],
            "outcome": {"status": "success", "summary": "deployed"},
        }
        result = save_experience(json.dumps(trace))
        assert result.startswith("Trace saved:")

    def _rich_trace(self) -> dict:
        return {
            "source": "agent",
            "intent": "fix the import",
            "context": {"agent_id": "test-agent", "domain": "backend"},
            "steps": [{"step_type": "tool_call", "name": "grep"}],
            "outcome": {"status": "success"},
        }

    def test_extraction_flag_off_leaves_graph_empty(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_ENABLE_TRACE_EXTRACTION", raising=False)
        save_experience(json.dumps(self._rich_trace()))
        assert temp_registry.knowledge.graph_store.count_nodes() == 0

    def test_extraction_flag_on_populates_graph(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRELLIS_ENABLE_TRACE_EXTRACTION", "1")
        result = save_experience(json.dumps(self._rich_trace()))
        trace_id = result.split("Trace saved: ", 1)[1].split(" ")[0]

        graph = temp_registry.knowledge.graph_store
        assert graph.count_nodes() > 0
        assert graph.get_node(f"trace:{trace_id}") is not None
        edges = graph.get_edges(f"trace:{trace_id}", direction="outgoing")
        assert edges
        for edge in edges:
            assert edge.get("properties", {}).get("source_trace_id") == trace_id

    def test_extraction_failure_does_not_fail_save(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRELLIS_ENABLE_TRACE_EXTRACTION", "1")
        import trellis.extract.trace_ingest_hook as hook

        def _boom(*_a: object, **_k: object) -> object:
            msg = "boom"
            raise RuntimeError(msg)

        monkeypatch.setattr(hook, "result_to_batch", _boom)
        # Save must still succeed even though extraction explodes.
        result = save_experience(json.dumps(self._rich_trace()))
        assert result.startswith("Trace saved:")

    def test_duplicate_id_leaves_the_graph_as_it_was(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A second trace under a stored trace_id adds nothing to the graph.

        The handler keeps the stored trace, so the second trace's agent and
        artifact must not reach ``trace:<id>``. The save still returns, and
        says the trace was already ingested.
        """
        monkeypatch.setenv("TRELLIS_ENABLE_TRACE_EXTRACTION", "1")
        graph = temp_registry.knowledge.graph_store

        first = save_experience(json.dumps(synthetic_trace("syn-dup-mcp", "first")))
        after_first = graph_state(graph, "syn-dup-mcp")
        second = save_experience(json.dumps(synthetic_trace("syn-dup-mcp", "second")))

        assert graph.get_node("agent:syn-agent-first") is not None
        assert graph_state(graph, "syn-dup-mcp") == after_first
        assert graph.get_node("agent:syn-agent-second") is None
        assert graph.get_node("artifact:syn-art-second") is None
        assert first == "Trace saved: syn-dup-mcp"
        assert second == (
            "Trace already ingested: syn-dup-mcp; "
            "this submission was not stored or extracted."
        )

    def test_fresh_id_reading_already_ingested_is_extracted(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fresh trace is extracted even when its id says "already ingested".

        The handler's message embeds the caller's trace_id, so a duplicate
        signal read from that message would be steered by the id.
        """
        monkeypatch.setenv("TRELLIS_ENABLE_TRACE_EXTRACTION", "1")
        trace_id = "syn trace already ingested"

        result = save_experience(json.dumps(synthetic_trace(trace_id, "fresh")))

        graph = temp_registry.knowledge.graph_store
        assert result == f"Trace saved: {trace_id}"
        assert graph.get_node(f"trace:{trace_id}") is not None
        assert graph.get_node("agent:syn-agent-fresh") is not None


# ---------------------------------------------------------------------------
# save_knowledge
# ---------------------------------------------------------------------------


class TestSaveKnowledge:
    def test_empty_name_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            save_knowledge("")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "name must not be empty" in excinfo.value.error.message
        assert excinfo.value.error.data == {"field": "name"}

    def test_creates_entity(self) -> None:
        result = save_knowledge("test concept")
        assert "Entity created" in result
        assert "test concept" in result

    def test_creates_entity_with_properties(self) -> None:
        result = save_knowledge("my entity", properties={"color": "blue"})
        assert "Entity created" in result

    def test_creates_edge_when_target_exists(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        target_id = graph.upsert_node(
            node_id=None, node_type="concept", properties={"name": "target"}
        )

        result = save_knowledge("source", relates_to=target_id)
        assert "Entity created" in result
        assert "Edge created" in result

    def test_warns_when_target_missing(self) -> None:
        result = save_knowledge("orphan", relates_to="nonexistent_id")
        assert "Warning" in result
        assert "edge not created" in result

    # -- linking by name and by domain (K1) ---------------------------------

    @staticmethod
    def _out_edges(registry: StoreRegistry, node_id: str) -> list[dict[str, Any]]:
        return registry.knowledge.graph_store.get_edges(node_id, direction="outgoing")

    def test_links_to_a_tool_by_its_name(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.graph_store.upsert_node(
            "tool:mcp-trellis-search",
            SOFTWARE_APPLICATION,
            {"name": "mcp__trellis__search"},
        )

        result = save_knowledge("search gotcha", relates_to="mcp__trellis__search")
        node_id = self._node_id_from_result(result)

        assert (
            "Resolved relates_to 'mcp__trellis__search' -> tool:mcp-trellis-search"
            in result
        )
        assert "Edge created" in result
        edges = self._out_edges(temp_registry, node_id)
        assert [(e["target_id"], e["edge_type"]) for e in edges] == [
            ("tool:mcp-trellis-search", "entity_related_to")
        ]

    def test_an_exact_id_links_without_a_resolution_line(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.graph_store.upsert_node(
            "tool:bash", SOFTWARE_APPLICATION, {"name": "Bash"}
        )
        result = save_knowledge("bash note", relates_to="tool:bash")
        assert "Edge created" in result
        assert "Resolved relates_to" not in result

    def test_an_ambiguous_name_links_nothing_and_lists_candidates(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node("domain:deploy", CONCEPT, {"name": "deploy"})
        graph.upsert_node("tool:deploy", SOFTWARE_APPLICATION, {"name": "deploy"})

        result = save_knowledge("deploy note", relates_to="deploy")
        node_id = self._node_id_from_result(result)

        assert "names 2 nodes" in result
        assert "domain:deploy" in result
        assert "tool:deploy" in result
        assert "edge not created" in result
        assert self._out_edges(temp_registry, node_id) == []

    def test_an_unknown_name_links_nothing(self, temp_registry: StoreRegistry) -> None:
        result = save_knowledge("lonely", relates_to="no such node")
        node_id = self._node_id_from_result(result)
        assert "Warning: target entity not found: no such node" in result
        assert self._out_edges(temp_registry, node_id) == []

    def test_a_note_never_resolves_to_itself(
        self, temp_registry: StoreRegistry
    ) -> None:
        # entity.create binds the note's own name alias before linking runs,
        # so without self-exclusion "docker" would name the note itself. The
        # tool is spelled differently on purpose: an exact-name twin makes
        # the alias contested, and then there is no self-alias to exclude.
        temp_registry.knowledge.graph_store.upsert_node(
            "tool:docker", SOFTWARE_APPLICATION, {"name": "Docker"}
        )

        result = save_knowledge("docker", relates_to="docker")
        node_id = self._node_id_from_result(result)

        bound = temp_registry.knowledge.graph_store.resolve_alias("name", "docker")
        assert bound is not None
        assert bound["entity_id"] == node_id
        assert "names 2 nodes" not in result
        edges = self._out_edges(temp_registry, node_id)
        assert [e["target_id"] for e in edges] == ["tool:docker"]

    def test_self_reference_alone_is_not_found(
        self, temp_registry: StoreRegistry
    ) -> None:
        result = save_knowledge("hermes", relates_to="hermes")
        node_id = self._node_id_from_result(result)
        bound = temp_registry.knowledge.graph_store.resolve_alias("name", "hermes")
        assert bound is not None
        assert bound["entity_id"] == node_id
        assert "target entity not found" in result
        assert self._out_edges(temp_registry, node_id) == []

    def test_domain_property_links_the_existing_domain_node(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.graph_store.upsert_node(
            "domain:trellis-ai", CONCEPT, {"name": "trellis-ai"}
        )

        result = save_knowledge("retrieval gotcha", properties={"domain": "Trellis AI"})
        node_id = self._node_id_from_result(result)

        assert f"--[{APPLIES_TO}]--> domain:trellis-ai" in result
        edges = self._out_edges(temp_registry, node_id)
        assert len(edges) == 1
        assert edges[0]["target_id"] == "domain:trellis-ai"
        assert edges[0]["edge_type"] == APPLIES_TO
        assert edges[0]["properties"]["derived_from"] == "properties.domain"

    def test_a_domain_with_no_node_is_reported_and_never_minted(
        self, temp_registry: StoreRegistry
    ) -> None:
        result = save_knowledge("stray", properties={"domain": "nowhere"})
        node_id = self._node_id_from_result(result)

        assert "Note: domain 'nowhere' has no domain node" in result
        graph = temp_registry.knowledge.graph_store
        assert graph.get_node("domain:nowhere") is None
        assert graph.count_nodes() == 1
        assert self._out_edges(temp_registry, node_id) == []

    def test_a_domain_list_links_each_existing_node(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node("domain:trellis", CONCEPT, {"name": "trellis"})
        graph.upsert_node("domain:infra", CONCEPT, {"name": "infra"})

        result = save_knowledge(
            "cross-cutting", properties={"domain": ["trellis", "infra", "absent"]}
        )
        node_id = self._node_id_from_result(result)

        targets = sorted(
            e["target_id"] for e in self._out_edges(temp_registry, node_id)
        )
        assert targets == ["domain:infra", "domain:trellis"]
        assert "Note: domain 'absent' has no domain node" in result

    def test_relates_to_and_domain_naming_one_link_create_one_edge(
        self, temp_registry: StoreRegistry
    ) -> None:
        # The store absorbs a second LINK_CREATE for the same triple by
        # re-versioning the edge, so an edge count cannot see it. What it
        # would do is relabel the edge the caller asked for as derived from
        # the domain property, and a revert of derived links would then
        # remove it.
        temp_registry.knowledge.graph_store.upsert_node(
            "domain:trellis", CONCEPT, {"name": "trellis"}
        )

        result = save_knowledge(
            "note",
            properties={"domain": "trellis"},
            relates_to="trellis",
            edge_kind=APPLIES_TO,
        )
        node_id = self._node_id_from_result(result)

        edges = self._out_edges(temp_registry, node_id)
        assert [(e["target_id"], e["edge_type"]) for e in edges] == [
            ("domain:trellis", APPLIES_TO)
        ]
        assert "derived_from" not in (edges[0]["properties"] or {})
        assert "Domain link:" not in result
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED
        )
        operations = [e.payload["operation"] for e in events]
        assert operations.count("link.create") == 1

    def test_links_are_governed_and_attributed(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node("domain:trellis", CONCEPT, {"name": "trellis"})
        graph.upsert_node("tool:bash", SOFTWARE_APPLICATION, {"name": "Bash"})

        save_knowledge("note", properties={"domain": "trellis"}, relates_to="Bash")

        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED
        )
        links = [e for e in events if e.payload["operation"] == "link.create"]
        assert len(links) == 2
        assert {e.payload["requested_by"] for e in links} == {"mcp:save_knowledge"}

    def test_a_denied_link_is_reported_and_the_note_kept(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node("domain:trellis", CONCEPT, {"name": "trellis"})
        graph.upsert_node("tool:bash", SOFTWARE_APPLICATION, {"name": "Bash"})
        policy = Policy(
            policy_type="mutation",
            scope=PolicyScope(level="global", value=None),
            rules=[PolicyRule(operation="link.create", action="deny")],
            enforcement="enforce",
        )
        (temp_registry.stores_dir / "policies.json").write_text(
            json.dumps({"policies": [policy.model_dump(mode="json")]}),
            encoding="utf-8",
        )

        result = save_knowledge(
            "note", properties={"domain": "trellis"}, relates_to="Bash"
        )
        node_id = self._node_id_from_result(result)

        assert "Warning: edge not created:" in result
        assert "Warning: domain link to domain:trellis not created:" in result
        assert graph.get_node(node_id) is not None
        assert self._out_edges(temp_registry, node_id) == []

    @staticmethod
    def _node_id_from_result(result: str) -> str:
        # Result shape: "Entity created: <node_id> (<type>: <name>)".
        return result.split("Entity created: ", 1)[1].split(" (", 1)[0]

    def test_content_auto_creates_evidence_doc_and_links(
        self, temp_registry: StoreRegistry
    ) -> None:
        result = save_knowledge("finding", content="the observed prose")
        node_id = self._node_id_from_result(result)

        # The evidence document holds the prose ...
        doc = temp_registry.knowledge.document_store.get_by_hash(
            content_hash("the observed prose")
        )
        assert doc is not None
        doc_id = doc["doc_id"]
        assert doc["content"] == "the observed prose"

        # ... and the graph node carries a pointer to it, never the prose.
        node = temp_registry.knowledge.graph_store.get_node(node_id)
        assert node is not None
        assert node["properties"]["evidence_ref"] == doc_id
        assert node["document_ids"] == [doc_id]
        assert "the observed prose" not in json.dumps(node["properties"])
        assert doc_id in result

    def test_content_retry_is_idempotent_one_doc(
        self, temp_registry: StoreRegistry
    ) -> None:
        save_knowledge("finding-a", content="same evidence body")
        save_knowledge("finding-b", content="same evidence body")
        # Content-hash dedup: the evidence doc is created once, reused on retry.
        assert temp_registry.knowledge.document_store.count() == 1

    def test_nonexistent_evidence_ref_rejected_no_node(
        self, temp_registry: StoreRegistry
    ) -> None:
        # A stale/hallucinated doc id must be rejected BEFORE any mutation —
        # attaching it would create the permanent dangling graph pointer the
        # pointer-not-prose invariant forbids.
        with pytest.raises(MCPError) as excinfo:
            save_knowledge("finding", evidence_ref="doc-hallucinated-42")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "does not reference an existing document" in (
            excinfo.value.error.message
        )
        # No node created, no document created.
        assert temp_registry.knowledge.graph_store.count_nodes() == 0
        assert temp_registry.knowledge.document_store.count() == 0

    def test_existing_evidence_ref_attached_no_new_doc(
        self, temp_registry: StoreRegistry
    ) -> None:
        doc_id = temp_registry.knowledge.document_store.put(
            None, "pre-existing evidence prose"
        )
        result = save_knowledge("finding", evidence_ref=doc_id)
        node_id = self._node_id_from_result(result)
        # The caller-supplied pointer is attached; no new document created.
        assert temp_registry.knowledge.document_store.count() == 1
        node = temp_registry.knowledge.graph_store.get_node(node_id)
        assert node is not None
        assert node["properties"]["evidence_ref"] == doc_id
        assert node["document_ids"] == [doc_id]

    def test_explicit_ref_wins_over_content_with_notice(
        self, temp_registry: StoreRegistry
    ) -> None:
        doc_id = temp_registry.knowledge.document_store.put(None, "the real evidence")
        result = save_knowledge("finding", content="ignored prose", evidence_ref=doc_id)
        node_id = self._node_id_from_result(result)
        # The explicit pointer wins; the prose is NOT stored as a second doc
        # and the result says so explicitly rather than silently dropping it.
        assert temp_registry.knowledge.document_store.count() == 1
        assert "content ignored" in result
        node = temp_registry.knowledge.graph_store.get_node(node_id)
        assert node is not None
        assert node["properties"]["evidence_ref"] == doc_id

    def test_partial_failure_orphan_doc_no_dangling_pointer(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Force the graph write to fail *after* the evidence doc is created.
        # A fresh entity.create writes through create_node_if_absent; patch
        # upsert_node too so a handler that moves back to it still fails here.
        for write in ("create_node_if_absent", "upsert_node"):
            monkeypatch.setattr(
                temp_registry.knowledge.graph_store,
                write,
                MagicMock(side_effect=StoreError("graph down")),
            )

        with pytest.raises(MCPError):
            save_knowledge("doomed", content="evidence that will orphan")

        # Doc-first ordering guarantee: the orphan doc exists (findable,
        # prunable) ...
        assert (
            temp_registry.knowledge.document_store.get_by_hash(
                content_hash("evidence that will orphan")
            )
            is not None
        )
        # ... and no graph node was written, so there is no dangling pointer.
        assert temp_registry.knowledge.graph_store.count_nodes() == 0

    def test_content_path_emits_entity_created(
        self, temp_registry: StoreRegistry
    ) -> None:
        save_knowledge("finding", content="prose body")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.ENTITY_CREATED
        )
        assert len(events) == 1
        # The graph↔document link rides the audit payload.
        assert events[0].payload["document_ids"]

    def test_evidence_deny_blocks_content_and_graph_write(
        self, temp_registry: StoreRegistry
    ) -> None:
        policy = Policy(
            policy_type="mutation",
            scope=PolicyScope(level="global", value=None),
            rules=[PolicyRule(operation="evidence.ingest", action="deny")],
            enforcement="enforce",
        )
        (temp_registry.stores_dir / "policies.json").write_text(
            json.dumps({"policies": [policy.model_dump(mode="json")]}),
            encoding="utf-8",
        )

        with pytest.raises(MCPError) as excinfo:
            save_knowledge("blocked", content="policy-protected evidence")

        assert excinfo.value.error.code == MUTATION_FAILED
        assert temp_registry.knowledge.document_store.count() == 0
        assert temp_registry.knowledge.graph_store.count_nodes() == 0


# ---------------------------------------------------------------------------
# save_memory
# ---------------------------------------------------------------------------


class TestSaveMemory:
    def test_empty_content_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            save_memory("")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "content must not be empty" in excinfo.value.error.message
        assert excinfo.value.error.data == {"field": "content"}

    def test_stores_document(self) -> None:
        result = save_memory("remember this fact")
        assert result.startswith("Memory saved:")

    def test_stores_with_metadata(self) -> None:
        result = save_memory("tagged content", metadata={"domain": "ops"})
        assert result.startswith("Memory saved:")

    def test_stores_with_custom_id(self) -> None:
        result = save_memory("custom id doc", doc_id="my-custom-id")
        assert "my-custom-id" in result

    def test_dedup_returns_existing_id(self, temp_registry: StoreRegistry) -> None:
        first = save_memory("identical content")
        second = save_memory("identical content")
        first_id = first.split(":", 1)[1].strip()
        assert second == f"Memory already exists: {first_id}"

    def test_dedup_does_not_emit_second_event(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.base.event_log import EventType

        save_memory("dedup event test")
        save_memory("dedup event test")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED, limit=100
        )
        assert len(events) == 1

    def test_emits_memory_stored_event(self, temp_registry: StoreRegistry) -> None:
        from trellis.stores.base.event_log import EventType

        result = save_memory("event emission test", metadata={"domain": "ops"})
        doc_id = result.split(":", 1)[1].strip()
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED, limit=100
        )
        assert len(events) == 1
        event = events[0]
        assert event.source == "save_memory"
        assert event.entity_id == doc_id
        assert event.entity_type == "document"
        assert event.payload["doc_id"] == doc_id
        assert event.payload["content_length"] == len("event emission test")
        assert event.payload["metadata"] == {"domain": "ops"}
        assert "content_hash" in event.payload
        governed = temp_registry.operational.event_log.get_events(
            event_type=EventType.MUTATION_EXECUTED,
            limit=100,
        )
        governed = [
            event
            for event in governed
            if event.payload.get("operation") == "evidence.ingest"
        ]
        assert len(governed) == 1
        assert governed[0].entity_id == doc_id
        assert governed[0].payload["requested_by"] == "mcp:save_memory"

    def test_evidence_deny_blocks_memory_write(
        self, temp_registry: StoreRegistry
    ) -> None:
        policy = Policy(
            policy_type="mutation",
            scope=PolicyScope(level="global", value=None),
            rules=[PolicyRule(operation="evidence.ingest", action="deny")],
            enforcement="enforce",
        )
        (temp_registry.stores_dir / "policies.json").write_text(
            json.dumps({"policies": [policy.model_dump(mode="json")]}),
            encoding="utf-8",
        )

        with pytest.raises(MCPError) as excinfo:
            save_memory("policy must stop this memory")

        assert excinfo.value.error.code == MUTATION_FAILED
        assert temp_registry.knowledge.document_store.count() == 0
        assert not temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED,
            limit=100,
        )

    def test_non_finite_metadata_writes_no_document(
        self, temp_registry: StoreRegistry
    ) -> None:
        """A NaN/Infinity metadata value must not leave a durable orphan.

        Before the document store refused non-finite JSON (allow_nan=False
        on the write path), ``save_memory`` committed the document row
        first and only the later ``MEMORY_STORED`` emit failed — an
        unrecoverable write the caller's error made look recoverable.
        Once the document store also refuses, nothing durable lands.
        """
        with pytest.raises(MCPError):
            save_memory(
                "memory content with non-finite metadata",
                metadata={"score": float("nan")},
            )

        assert temp_registry.knowledge.document_store.count() == 0
        assert not temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED,
            limit=100,
        )

    def test_embedding_runs_once_outside_dedup_lock(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        lock_was_available: list[bool] = []

        def observing_embedder(_content: str) -> list[float]:
            acquired = server_mod._save_memory_lock.acquire(blocking=False)
            lock_was_available.append(acquired)
            if acquired:
                server_mod._save_memory_lock.release()
            return [1.0, 0.0, 0.5]

        monkeypatch.setenv("TRELLIS_ENABLE_EMBED_ON_INGEST", "1")
        monkeypatch.setattr(
            type(temp_registry),
            "embedding_fn",
            property(lambda _self: observing_embedder),
        )

        save_memory("embedding must not extend the dedup critical section")

        assert lock_was_available == [True]

    def test_concurrent_identical_saves_persist_once(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The dedup decision must be atomic across concurrent http workers.

        The MinHashIndex lock makes each index call atomic, but the
        decision spans exact-hash check → fuzzy find → put → index add.
        Under the http transport those run in parallel worker threads;
        without ``_save_memory_lock`` two identical saves both miss the
        check-then-act and both persist. Asserting a single MEMORY_STORED
        event is the discriminator — it fails against an unlocked section.
        """
        import sys
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from trellis.stores.base.event_log import EventType

        n_threads = 16
        barrier = threading.Barrier(n_threads)
        original = sys.getswitchinterval()
        sys.setswitchinterval(1e-6)  # widen the check-then-act window

        def save() -> str:
            barrier.wait()
            return save_memory("the same memory saved many times at once")

        try:
            with ThreadPoolExecutor(max_workers=n_threads) as pool:
                results = list(pool.map(lambda _: save(), range(n_threads)))
        finally:
            sys.setswitchinterval(original)

        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.MEMORY_STORED, limit=100
        )
        assert len(events) == 1, f"{len(events)} documents persisted, expected 1"
        assert sum(r.startswith("Memory saved:") for r in results) == 1


# ---------------------------------------------------------------------------
# save_memory — embed-on-ingest (feature-flagged)
# ---------------------------------------------------------------------------

#: Dotted path handed to TRELLIS_EMBEDDING_FN; the registry resolves it
#: lazily, so per-test env vars are picked up on first use.
_EMBED_FN_PATH = "tests.unit.mcp.test_server._fake_embed"


def _fake_embed(text: str) -> list[float]:
    return [1.0, 0.0, 0.5]


class TestSemanticAxis:
    """get_context / search gain a semantic axis when embeddings exist."""

    def _seed_embedded_memory(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        content: str = "the deployment runbook lives in the wiki",
        metadata: dict[str, Any] | None = None,
    ) -> str:
        monkeypatch.setenv("TRELLIS_ENABLE_EMBED_ON_INGEST", "1")
        monkeypatch.setenv("TRELLIS_EMBEDDING_FN", _EMBED_FN_PATH)
        result = save_memory(content, metadata=metadata)
        return result.split(":", 1)[1].strip()

    def test_get_context_returns_semantic_hit(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = self._seed_embedded_memory(monkeypatch)
        # A query with zero FTS keyword overlap — only the vector axis
        # (constant fake embedding -> cosine 1.0) can surface the memory.
        result = get_context("where do I find operational documentation")
        assert doc_id in result
        assert "deployment runbook" in result

    def test_search_returns_semantic_hit(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = self._seed_embedded_memory(monkeypatch)
        result = search("where do I find operational documentation")
        assert doc_id in result

    def test_domain_does_not_hard_exclude_semantic_axis(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#254 Gotcha 1: the semantic axis must not hard-exclude on domain.

        A store-side scalar ``{"domain": ...}`` filter would hard-exclude
        the (domain-less) embedded memory — moving the #254 bug onto the
        semantic axis. The Python-side default-pass post-filter keeps it:
        a domain-scoped call whose intent has zero FTS overlap (so only
        the vector axis can surface the memory) must still return it.
        """
        doc_id = self._seed_embedded_memory(monkeypatch)
        result = get_context(
            "where do I find operational documentation", domain="infra"
        )
        assert doc_id in result
        assert "deployment runbook" in result

    def test_domain_mismatch_excluded_on_semantic_axis(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Reviewer repro: domain scoping must still work on the semantic axis.

        Vector rows carry full document metadata (``build_vector_row``
        copies it), so a memory saved with scalar ``domain="data"``
        carries that domain on its vector row. A ``domain="infra"``
        call with zero FTS overlap must NOT surface it — default-pass
        is not filter-disabled: explicit mismatch excludes.
        """
        doc_id = self._seed_embedded_memory(monkeypatch, metadata={"domain": "data"})
        result = get_context(
            "where do I find operational documentation", domain="infra"
        )
        assert doc_id not in result

    def test_domain_match_included_on_semantic_axis(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = self._seed_embedded_memory(monkeypatch, metadata={"domain": "infra"})
        result = get_context(
            "where do I find operational documentation", domain="infra"
        )
        assert doc_id in result

    def test_facet_domain_honored_on_semantic_axis(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The ``content_tags.domain`` facet location is honored too.

        Vector-row metadata can carry domain in the facet location
        (a list). Matching facet passes; mismatched facet is excluded.
        Contents are deliberately dissimilar so MinHash fuzzy dedup
        doesn't collapse the two memories.
        """
        matching_id = self._seed_embedded_memory(
            monkeypatch,
            content="the postmortem archive sits behind the vpn",
            metadata={"content_tags": {"domain": ["infra"]}},
        )
        mismatched_id = self._seed_embedded_memory(
            monkeypatch,
            content="quarterly revenue figures are tracked in the ledger",
            metadata={"content_tags": {"domain": ["data"]}},
        )
        result = get_context(
            "where do I find operational documentation", domain="infra"
        )
        assert matching_id in result
        assert mismatched_id not in result

    def test_get_context_broken_embedder_degrades_gracefully(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A down embedder must not fail the tool — keyword axis still serves."""
        monkeypatch.delenv("TRELLIS_ENABLE_EMBED_ON_INGEST", raising=False)
        save_memory("keyword findable content")
        monkeypatch.setenv(
            "TRELLIS_EMBEDDING_FN", "tests.unit.mcp.test_server._broken_embed"
        )
        result = get_context("keyword findable content")
        assert "keyword findable" in result


def _broken_embed(text: str) -> list[float]:
    msg = "embedder down"
    raise RuntimeError(msg)


class TestSaveMemoryEmbedOnIngest:
    def test_flag_off_leaves_vector_store_untouched(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_ENABLE_EMBED_ON_INGEST", raising=False)
        save_memory("no embedding expected")
        assert temp_registry.knowledge.vector_store.count() == 0

    def test_flag_on_embeds_memory(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("TRELLIS_ENABLE_EMBED_ON_INGEST", "1")
        monkeypatch.setenv("TRELLIS_EMBEDDING_FN", _EMBED_FN_PATH)
        result = save_memory("embedded memory content", metadata={"domain": "ops"})
        doc_id = result.split(":", 1)[1].strip()
        row = temp_registry.knowledge.vector_store.get(doc_id)
        assert row is not None
        assert row["metadata"]["doc_id"] == doc_id
        assert row["metadata"]["content"] == "embedded memory content"
        assert row["metadata"]["domain"] == "ops"

    def test_flag_on_broken_vector_store_still_succeeds(
        self, temp_registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """#830 follow-up 3: a ``vector_store`` that raises at resolve
        time must not fail ``save_memory`` for a memory that was already
        durably stored. Before the fix, ``run_embed_on_ingest``
        let that ``ConfigError`` propagate straight out of the hook, past
        the "fail-soft" comment at its own call site, into an MCPError for
        a write that had already landed — inviting a client retry of an
        already-stored memory."""
        from unittest.mock import PropertyMock

        from trellis.stores.registry import _KnowledgePlane

        monkeypatch.setenv("TRELLIS_ENABLE_EMBED_ON_INGEST", "1")
        monkeypatch.setenv("TRELLIS_EMBEDDING_FN", _EMBED_FN_PATH)
        monkeypatch.setattr(
            _KnowledgePlane,
            "vector_store",
            PropertyMock(side_effect=ConfigError("down", setting="vector.backend")),
        )

        result = save_memory("stored despite a broken vector store")

        assert result.startswith("Memory saved:")
        doc_id = result.split(":", 1)[1].strip()
        assert temp_registry.knowledge.document_store.get(doc_id) is not None


# ---------------------------------------------------------------------------
# save_memory — tiered extraction (feature-flagged)
# ---------------------------------------------------------------------------


def _reset_memory_extractor_state() -> None:
    wiring_mod._memory_extractor = None
    wiring_mod._memory_extractor_attempted = False
    wiring_mod._memory_extractor_retry_at = None
    wiring_mod._memory_extractor_reported = None
    wiring_mod._memory_extractor_reported_at = 0.0


@pytest.fixture
def _reset_memory_extractor_cache():
    """Reset the module-level memory-extractor cache between tests."""
    _reset_memory_extractor_state()
    yield
    _reset_memory_extractor_state()


@pytest.mark.usefixtures("_reset_memory_extractor_cache")
class TestSaveMemoryExtractionFeatureFlag:
    def test_flag_off_by_default_no_extractor_built(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Default behavior: env var unset → extractor is None, nothing runs."""
        monkeypatch.delenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", raising=False)
        result = save_memory("hello world")
        assert result.startswith("Memory saved:")
        assert wiring_mod._memory_extractor is None

    def test_flag_on_without_llm_client_skips_extractor(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Flag on but no API key → extractor None, save_memory still succeeds."""
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", lambda: None)
        result = save_memory("hello again")
        assert result.startswith("Memory saved:")
        assert wiring_mod._memory_extractor is None

    def test_flag_on_with_llm_client_runs_extraction(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Flag on + fake LLM client → extractor built and invoked.

        LLM returns empty JSON so the extractor finds no drafts — this
        isolates "did extraction run?" from "do drafts write through
        MutationExecutor?" (which is covered by result_to_batch tests).
        """
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")

        call_count = {"n": 0}

        class _FakeLLM:
            async def generate(self, **kwargs):
                from trellis.llm.types import LLMResponse, TokenUsage

                call_count["n"] += 1
                return LLMResponse(
                    content='{"entities": [], "edges": []}',
                    model="fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                )

        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _FakeLLM)
        result = save_memory("observation about @system")
        assert result.startswith("Memory saved:")
        assert wiring_mod._memory_extractor is not None
        # LLM stage fires exactly once — no "@system" in the graph, so
        # AliasMatch finds no match, residue flows to LLM.
        assert call_count["n"] == 1

    def test_extraction_prompt_carries_skip_discipline(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """#311: the system prompt this path sends carries the skip rules.

        Pins the wire, not the constant. save_memory reaches
        ``MEMORY_EXTRACTION_V1`` only via ``build_save_memory_extractor``,
        so an MCP-local prompt added later would leave the prompt-text
        tests green while the discipline silently stopped applying here.
        """
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
        captured: list[Any] = []

        class _CapturingLLM:
            async def generate(self, **kwargs):
                from trellis.llm.types import LLMResponse, TokenUsage

                captured.extend(kwargs["messages"])
                return LLMResponse(
                    content='{"entities": [], "edges": []}',
                    model="fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                )

        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _CapturingLLM)
        save_memory("observation about @system")

        assert captured[0].role == "system"
        # Normalize wrapping — the clauses matter, not the reflow.
        system = " ".join(captured[0].content.split())
        assert "Skip discipline" in system
        assert "never explain the skip in prose" in system
        assert "NEVER what you or the recording process are doing" in system

    def test_draft_policy_applies_on_mcp_path(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """#299/#300: the MCP path filters participants and stamps mints.

        The fake LLM returns exactly the defective trial shape — speaker
        Persons beside a legitimately mentioned Device. Only the Device
        may reach the graph, and it must carry the unconfirmed/mentioned
        claim floor plus a link back to the memory document.
        """
        import json as _json

        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")

        payload = {
            "entities": [
                {"entity_id": None, "entity_type": "Person", "name": "You"},
                {"entity_id": None, "entity_type": "Person", "name": "Claude"},
                {
                    "entity_id": None,
                    "entity_type": "Device",
                    "name": "Oura ring",
                    "confidence": 0.8,
                },
            ],
            "edges": [],
        }

        class _FakeLLM:
            async def generate(self, **kwargs):
                from trellis.llm.types import LLMResponse, TokenUsage

                return LLMResponse(
                    content=_json.dumps(payload),
                    model="fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                )

        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _FakeLLM)
        result = save_memory("Comparing the Oura ring against alternatives.")
        assert result.startswith("Memory saved:")
        doc_id = result.split("Memory saved:")[1].strip()

        nodes = temp_registry.knowledge.graph_store.query(limit=50)
        names = {n["properties"].get("name") for n in nodes}
        assert "You" not in names
        assert "Claude" not in names
        (device,) = [n for n in nodes if n["properties"].get("name") == "Oura ring"]
        assert device["properties"]["extraction_status"] == "unconfirmed"
        assert device["properties"]["epistemic_status"] == "mentioned"
        assert device.get("document_ids") == [doc_id]

    def test_extraction_failure_non_fatal(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If the extractor blows up, save_memory still returns success."""
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")

        class _BrokenLLM:
            async def generate(self, **kwargs):
                msg = "llm down"
                raise RuntimeError(msg)

        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _BrokenLLM)
        result = save_memory("should still save")
        assert result.startswith("Memory saved:")

    def test_registry_llm_client_preempts_env_path(
        self,
        monkeypatch: pytest.MonkeyPatch,
        temp_registry: StoreRegistry,
    ) -> None:
        """Registry-sourced LLM wins over env vars.

        When ``registry.build_llm_client()`` returns a configured client,
        the env-var construction path must NOT be consulted — even if
        ``OPENAI_API_KEY`` is present.
        """
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
        # Env var is set — the old code path would have used it.
        monkeypatch.setenv("OPENAI_API_KEY", "sk-fake-env-key-should-be-ignored")

        call_count = {"registry_llm": 0}

        class _RegistryLLM:
            async def generate(self, **kwargs):
                from trellis.llm.types import LLMResponse, TokenUsage

                call_count["registry_llm"] += 1
                return LLMResponse(
                    content='{"entities": [], "edges": []}',
                    model="registry-fake",
                    usage=TokenUsage(
                        prompt_tokens=1, completion_tokens=1, total_tokens=2
                    ),
                )

        registry_llm_instance = _RegistryLLM()
        monkeypatch.setattr(
            temp_registry,
            "build_llm_client",
            lambda *, consumer: registry_llm_instance,
        )

        # Sentinel: if env path is consulted, this blows up loudly.
        def _env_path_must_not_run() -> None:
            msg = "env-var LLM path should not run when registry provides a client"
            raise AssertionError(msg)

        monkeypatch.setattr(
            wiring_mod,
            "_build_llm_client_from_env",
            _env_path_must_not_run,
        )

        result = save_memory("registry preempts env observation about @system")
        assert result.startswith("Memory saved:")
        assert wiring_mod._memory_extractor is not None
        # The registry-sourced client handled the extraction call.
        assert call_count["registry_llm"] == 1

    def test_the_extractor_client_is_built_for_memory_extraction(
        self,
        monkeypatch: pytest.MonkeyPatch,
        temp_registry: StoreRegistry,
    ) -> None:
        monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
        seen: list[LLMConsumer] = []

        def _record(_registry: Any, consumer: LLMConsumer) -> None:
            seen.append(consumer)

        monkeypatch.setattr(wiring_mod, "_build_llm_client", _record)
        assert server_mod._get_memory_extractor(temp_registry) is None
        assert seen == [LLMConsumer.MEMORY_EXTRACTION]


# ---------------------------------------------------------------------------
# _build_llm_client — per-consumer routing (llm.tiers / llm.routes)
# ---------------------------------------------------------------------------

_PARENT_KEY_ENV = "TRELLIS_TEST_PARENT_KEY"
_TIER_KEY_ENV = "TRELLIS_TEST_TIER_KEY"

_ROUTED_LLM = {
    "provider": "openai",
    "base_url": "http://localhost:11434/v1",
    "api_key_env": _PARENT_KEY_ENV,
    "model": "hermes3:8b",
    "tiers": {
        "deep": {
            "base_url": "http://localhost:4000/v1",
            "api_key_env": _TIER_KEY_ENV,
            "model": "deep",
        }
    },
    "routes": {"reconcile": "deep"},
}


class TestBuildLlmClientRouting:
    """The env-var fallback is for consumers nobody routed, and only for them.

    ``OPENAI_API_KEY`` answering for a consumer the operator pinned to a tier
    would run it on a model nobody chose, so a routed consumer that cannot be
    built — and every consumer under a malformed routing block — gets None.
    """

    @pytest.fixture(autouse=True)
    def _keys(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(_PARENT_KEY_ENV, "sk-parent-0001")
        monkeypatch.setenv(_TIER_KEY_ENV, "sk-tier-0002")

    @pytest.fixture
    def logs(self) -> Iterator[list[dict[str, Any]]]:
        """Capture every level, so an asserted ``log_level`` can fail.

        ``capture_logs`` replaces processors and leaves ``wrapper_class``
        alone, and the package's autouse ``_suppress_structlog`` filters below
        CRITICAL — so without lifting it nothing is captured at all, and with
        it lifted a demotion to ``debug`` would still be captured (#395).

        Reconfiguring is **not sufficient on its own**, and the difference is
        invisible in an isolated run: ``server.py``'s module-level logger is a
        lazy proxy that memoises its bind on first use, so once any earlier
        test in the session has logged through it, neither ``configure`` nor
        ``capture_logs`` reaches it and this fixture captures nothing. Evicting
        the proxy caches — :func:`clear_cached_logger_proxies`, the repo's one
        copy of that rationale — is what makes the capture order-independent.
        Teardown evicts again so the next test does not inherit a bind
        memoised against ``capture_logs``'s processors.
        """
        prior = structlog.get_config()
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(logging.NOTSET)
        )
        try:
            with capture_logs() as captured:
                clear_cached_logger_proxies()
                yield captured
        finally:
            structlog.configure(**prior)
            clear_cached_logger_proxies()

    @pytest.fixture
    def built(self, monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
        """Record every provider client the registry constructs."""
        calls: list[dict[str, Any]] = []

        class _Recorder:
            def __init__(self, **kwargs: Any) -> None:
                calls.append(kwargs)

        monkeypatch.setattr("trellis.llm.providers.openai.OpenAIClient", _Recorder)
        return calls

    @pytest.fixture
    def env_clients(self, monkeypatch: pytest.MonkeyPatch) -> list[object]:
        """Replace the env-var path; each call appends the client it returns."""
        clients: list[object] = []

        def _from_env() -> object:
            clients.append(object())
            return clients[-1]

        monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _from_env)
        return clients

    @staticmethod
    def _registry(tmp_path: Path, llm: dict[str, Any]) -> StoreRegistry:
        return StoreRegistry(stores_dir=tmp_path / "routing", llm_config=llm)

    @pytest.mark.parametrize(
        ("consumer", "expected"),
        [
            (
                LLMConsumer.RECONCILE,
                {
                    "api_key": "sk-tier-0002",
                    "base_url": "http://localhost:4000/v1",
                    "default_model": "deep",
                },
            ),
            (
                LLMConsumer.MEMORY_EXTRACTION,
                {
                    "api_key": "sk-parent-0001",
                    "base_url": "http://localhost:11434/v1",
                    "default_model": "hermes3:8b",
                },
            ),
        ],
    )
    def test_each_consumer_builds_from_its_own_block(
        self,
        tmp_path: Path,
        built: list[dict[str, Any]],
        env_clients: list[object],
        consumer: LLMConsumer,
        expected: dict[str, Any],
    ) -> None:
        client = wiring_mod._build_llm_client(
            self._registry(tmp_path, _ROUTED_LLM), consumer
        )
        assert client is not None
        assert built == [expected]
        assert env_clients == []

    def test_an_unbuildable_routed_consumer_never_reaches_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        built: list[dict[str, Any]],
        env_clients: list[object],
        logs: list[dict[str, Any]],
    ) -> None:
        monkeypatch.delenv(_TIER_KEY_ENV)
        registry = self._registry(tmp_path, _ROUTED_LLM)
        client = wiring_mod._build_llm_client(registry, LLMConsumer.RECONCILE)
        assert client is None
        assert built == []
        assert env_clients == []
        (warning,) = [
            e for e in logs if e["event"] == "llm_client_routed_tier_unbuildable"
        ]
        assert warning["log_level"] == "warning"
        assert (warning["consumer"], warning["tier"]) == ("reconcile", "deep")

    def test_an_unbuildable_unrouted_consumer_still_falls_back_to_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        built: list[dict[str, Any]],
        env_clients: list[object],
    ) -> None:
        """The documented fallback survives for a consumer nobody routed."""
        monkeypatch.delenv(_PARENT_KEY_ENV)
        registry = self._registry(tmp_path, _ROUTED_LLM)
        client = wiring_mod._build_llm_client(registry, LLMConsumer.MEMORY_EXTRACTION)
        assert built == []
        assert env_clients == [client]

    @pytest.mark.parametrize(
        "consumer", [LLMConsumer.MEMORY_EXTRACTION, LLMConsumer.RECONCILE]
    )
    def test_a_malformed_routing_block_never_reaches_env(
        self,
        tmp_path: Path,
        built: list[dict[str, Any]],
        env_clients: list[object],
        logs: list[dict[str, Any]],
        consumer: LLMConsumer,
    ) -> None:
        """One bad route disables every consumer, routed or not, loudly."""
        malformed = {
            "provider": "openai",
            "api_key_env": _PARENT_KEY_ENV,
            "routes": {"reconcile": "deep"},
        }
        registry = self._registry(tmp_path, malformed)
        client = wiring_mod._build_llm_client(registry, consumer)
        assert client is None
        assert built == []
        assert env_clients == []
        (error,) = [e for e in logs if e["event"] == "llm_routing_invalid"]
        assert error["log_level"] == "error"
        assert error["consumer"] == consumer.value
        assert error["setting"] == "llm.routes.reconcile"
        assert "exc_info" not in error

    @pytest.mark.parametrize(
        ("consumer", "reaches_env"),
        [(LLMConsumer.RECONCILE, False), (LLMConsumer.MEMORY_EXTRACTION, True)],
    )
    def test_a_registry_build_failure_reaches_env_only_when_unrouted(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        env_clients: list[object],
        consumer: LLMConsumer,
        reaches_env: bool,
    ) -> None:
        registry = self._registry(tmp_path, _ROUTED_LLM)

        def _boom(*, consumer: LLMConsumer) -> None:
            msg = "provider SDK exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(registry, "build_llm_client", _boom)
        client = wiring_mod._build_llm_client(registry, consumer)
        assert env_clients == ([client] if reaches_env else [])
        assert (client is None) is not reaches_env

    _WORKSPACE_ENV = "TRELLIS_TEST_WORKSPACE_ID"
    _WORKSPACE_LLM: ClassVar[dict[str, Any]] = {
        "provider": "anthropic",
        "api_key_env": _PARENT_KEY_ENV,
        "workspace_id_env": _WORKSPACE_ENV,
        "model": "fake-model",
    }

    def test_an_unset_workspace_env_never_reaches_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        env_clients: list[object],
    ) -> None:
        """The registry raises ConfigError; the env client has no workspace header."""
        monkeypatch.delenv(self._WORKSPACE_ENV, raising=False)
        registry = self._registry(tmp_path, self._WORKSPACE_LLM)
        with pytest.raises(ConfigError):
            registry.build_llm_client(consumer=LLMConsumer.MEMORY_EXTRACTION)
        client = wiring_mod._build_llm_client(registry, LLMConsumer.MEMORY_EXTRACTION)
        assert client is None
        assert env_clients == []

    def test_an_unresolved_key_on_a_workspace_route_never_reaches_env(
        self,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        env_clients: list[object],
    ) -> None:
        """``api_key_env`` unset: the registry returns None, the env path is skipped."""
        monkeypatch.setenv(self._WORKSPACE_ENV, "wrkspc_fake_0001")
        monkeypatch.delenv(_PARENT_KEY_ENV)
        registry = self._registry(tmp_path, self._WORKSPACE_LLM)
        assert registry.build_llm_client(consumer=LLMConsumer.MEMORY_EXTRACTION) is None
        client = wiring_mod._build_llm_client(registry, LLMConsumer.MEMORY_EXTRACTION)
        assert client is None
        assert env_clients == []


# ---------------------------------------------------------------------------
# get_graph
# ---------------------------------------------------------------------------


class TestGetGraph:
    def test_empty_entity_id_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_graph("")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "entity_id must not be empty" in excinfo.value.error.message
        assert excinfo.value.error.data == {"field": "entity_id"}

    def test_not_found_raises_resource_not_found(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_graph("nonexistent")
        assert excinfo.value.error.code == RESOURCE_NOT_FOUND
        assert "entity not found" in excinfo.value.error.message.lower()
        assert excinfo.value.error.data == {"entity_id": "nonexistent"}

    def test_returns_entity_neighborhood(self, temp_registry: StoreRegistry) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="e1", node_type="system", properties={"name": "API Server"}
        )
        graph.upsert_node(
            node_id="e2", node_type="system", properties={"name": "Database"}
        )
        graph.upsert_edge("e1", "e2", "depends_on")

        result = get_graph("e1")
        assert isinstance(result, str)
        assert len(result) > 0


# ---------------------------------------------------------------------------
# record_feedback
# ---------------------------------------------------------------------------


class TestRecordFeedback:
    def test_missing_ids_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            record_feedback(success=True)
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "one of trace_id or pack_id" in excinfo.value.error.message
        assert excinfo.value.error.data == {"fields": ["trace_id", "pack_id"]}
        with pytest.raises(MCPError):
            record_feedback("", "", success=True)

    def test_positive_feedback(self) -> None:
        result = record_feedback("trace_abc", success=True)
        assert "positive" in result
        assert "trace_abc" in result

    def test_negative_feedback(self) -> None:
        result = record_feedback("trace_xyz", success=False, notes="didn't work")
        assert "negative" in result

    def test_feedback_event_is_logged(self, temp_registry: StoreRegistry) -> None:
        record_feedback("trace_42", success=True, notes="great")
        events = temp_registry.operational.event_log.get_events(entity_id="trace_42")
        assert len(events) >= 1
        assert any(e.payload.get("success") is True for e in events)

    def test_pack_feedback_emits_pack_entity(
        self, temp_registry: StoreRegistry
    ) -> None:
        result = record_feedback(pack_id="pack_99", success=True)
        assert "pack_99" in result
        events = temp_registry.operational.event_log.get_events(entity_id="pack_99")
        assert len(events) >= 1
        event = events[0]
        assert event.entity_type == "pack"
        assert event.payload.get("pack_id") == "pack_99"

    def test_pack_feedback_stores_element_refs(
        self, temp_registry: StoreRegistry
    ) -> None:
        record_feedback(
            pack_id="pack_7",
            success=True,
            helpful_item_ids=["doc_a", "entity_b"],
            unhelpful_item_ids=["doc_noise"],
            followed_advisory_ids=["adv_1"],
        )
        events = temp_registry.operational.event_log.get_events(entity_id="pack_7")
        assert len(events) >= 1
        payload = events[0].payload
        assert payload["helpful_item_ids"] == ["doc_a", "entity_b"]
        assert payload["unhelpful_item_ids"] == ["doc_noise"]
        assert payload["followed_advisory_ids"] == ["adv_1"]

    def test_pack_id_preferred_when_both_provided(
        self, temp_registry: StoreRegistry
    ) -> None:
        result = record_feedback(trace_id="trace_x", pack_id="pack_y", success=True)
        # Pack feedback takes precedence
        assert "pack: pack_y" in result
        pack_events = temp_registry.operational.event_log.get_events(entity_id="pack_y")
        assert len(pack_events) == 1
        trace_events = temp_registry.operational.event_log.get_events(
            entity_id="trace_x"
        )
        assert len(trace_events) == 0


# ---------------------------------------------------------------------------
# search
# ---------------------------------------------------------------------------


class TestSearch:
    def test_empty_query_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            search("")
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "query must not be empty" in excinfo.value.error.message
        assert excinfo.value.error.data == {"field": "query"}

    def test_no_results_returns_message(self) -> None:
        result = search("absolutely nothing here")
        assert "No results" in result

    def test_finds_documents(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.document_store.put("d1", "kubernetes deployment guide")
        result = search("kubernetes")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_finds_graph_nodes(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.graph_store.upsert_node(
            node_id="n1", node_type="concept", properties={"name": "kubernetes"}
        )
        result = search("kubernetes")
        assert "kubernetes" in result.lower()


def _seed_advisories(registry: StoreRegistry) -> AdvisoryStore:
    """Two advisories with different categories, confidences, evidence and
    directions of effect — never a population-of-one uniform fixture."""
    store = AdvisoryStore(registry.stores_dir / "advisories.json")
    store.put(
        Advisory(
            advisory_id="adv-flat-entity",
            category=AdvisoryCategory.ENTITY,
            confidence=0.88,
            message="Packs citing the deploy runbook succeeded 75% vs 20% without.",
            evidence=AdvisoryEvidence(
                sample_size=12,
                success_rate_with=0.75,
                success_rate_without=0.2,
                effect_size=0.55,
                evidence_confidence=1.0,
            ),
            scope="global",
        )
    )
    store.put(
        Advisory(
            advisory_id="adv-flat-anti-pattern",
            category=AdvisoryCategory.ANTI_PATTERN,
            confidence=0.64,
            message="Skipping the smoke test before promote correlated with rollback.",
            evidence=AdvisoryEvidence(
                sample_size=7,
                success_rate_with=0.3,
                success_rate_without=0.86,
                effect_size=-0.56,
                evidence_confidence=0.9,
            ),
            scope="global",
        )
    )
    return store


class TestFlatContextRendersAdvisories:
    """``_flat_context`` renders ``pack.advisories`` the way ``_sectioned_context``
    always has (#392, decision-ledger D-4).

    Before this fix, ``PackBuilder`` attached advisories to every flat pack
    (``get_context`` / ``search``) exactly as it does to sectioned ones, but
    only ``_sectioned_context`` called ``format_advisories_as_markdown`` on
    them — so the nightly advisory-fitness loop, which reads
    ``PACK_ASSEMBLED.advisory_ids`` as "presented", scored exposures on the
    path agents actually call that no agent ever saw rendered.
    """

    def test_renders_advisories_alongside_items(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put(
            "doc1", "How to deploy the platform safely", metadata={"domain": "platform"}
        )
        _seed_advisories(temp_registry)

        result = get_context("deploy platform")

        assert "## Advisories" in result
        assert "`adv-flat-entity`" in result
        assert "`adv-flat-anti-pattern`" in result
        assert "**[entity]**" in result
        assert "**[anti_pattern]**" in result
        # After the items and *before* the cite footer, so the footer is the
        # last thing read and the only grading hint is never above an
        # advisory it should have been able to name.
        assert result.index("## Advisories") > result.index("`doc1`")
        assert result.index("## Advisories") < result.index("*Cite feedback")
        assert result.splitlines()[-1].startswith("*Cite feedback")
        assert "followed_advisory_ids=[...]" in result.splitlines()[-1]
        advisory_lines = [
            line for line in result.splitlines() if line.startswith(("1. ", "2. "))
        ]
        assert len(advisory_lines) == 2
        assert all("`followed_advisory_ids`" in line for line in advisory_lines)

    def test_omits_the_section_when_there_are_no_advisories(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Output is unchanged from before this fix when the pack has no
        advisories: nothing at all is appended after the cite footer."""
        temp_registry.knowledge.document_store.put(
            "doc1", "How to deploy the platform safely"
        )

        result = get_context("deploy platform")

        assert "## Advisories" not in result
        assert result.splitlines()[-1].startswith("*Cite feedback")

    def test_empty_item_pack_still_renders_advisories(
        self, temp_registry: StoreRegistry
    ) -> None:
        """An empty-*item* pack is not an empty *pack*: advisory selection
        (``PackBuilder._select_advisories``) does not depend on whether any
        item was selected, so the "No context found" line and the advisory
        section are both true at once — matching how ``_sectioned_context``
        never special-cases empty sections before appending advisories."""
        _seed_advisories(temp_registry)

        result = get_context("something nothing in the corpus matches")

        assert "No context found" in result
        assert "## Advisories" in result
        assert "`adv-flat-entity`" in result
        # At the default holdout rate the empty pack still names itself, so
        # the advisories under it can be cited, and the footer closes it.
        assert "**pack_id:**" in result
        assert result.index("## Advisories") < result.index("*Cite feedback")
        assert result.splitlines()[-1].startswith("*Cite feedback")

    def test_index_mode_also_renders_advisories(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put(
            "doc1", "How to deploy the platform safely", metadata={"domain": "platform"}
        )
        _seed_advisories(temp_registry)

        result = get_context("deploy platform", index=True)

        assert "## Advisories" in result
        assert "`adv-flat-entity`" in result
        assert result.index("## Advisories") < result.index("*Fetch bodies via")
        assert result.splitlines()[-1].startswith("*Fetch bodies via")

    def test_search_tool_shares_the_fix(self, temp_registry: StoreRegistry) -> None:
        """``search`` renders through the same ``_flat_context`` helper as
        ``get_context``, so the fix does not need a second call site."""
        temp_registry.knowledge.document_store.put(
            "doc1", "kubernetes deployment guide"
        )
        _seed_advisories(temp_registry)

        result = search("kubernetes")

        assert "## Advisories" in result


# ---------------------------------------------------------------------------
# get_sectioned_context
# ---------------------------------------------------------------------------


class TestGetSectionedContext:
    def test_empty_intent_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_sectioned_context("", sections=[{"name": "S1"}])
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "intent must not be empty" in excinfo.value.error.message

    def test_empty_sections_raises_invalid_params(self) -> None:
        with pytest.raises(MCPError) as excinfo:
            get_sectioned_context("intent", sections=[])
        assert excinfo.value.error.code == INVALID_PARAMS
        assert "sections must not be empty" in excinfo.value.error.message

    def test_returns_markdown_with_sections(self) -> None:
        sections = [
            {
                "name": "Background",
                "retrieval_affinities": ["domain_knowledge"],
                "max_tokens": 500,
            },
            {
                "name": "Patterns",
                "retrieval_affinities": ["technical_pattern"],
                "max_tokens": 500,
            },
        ]
        result = get_sectioned_context("test intent", sections=sections)
        assert isinstance(result, str)


# ---------------------------------------------------------------------------
# get_lessons
# ---------------------------------------------------------------------------


class TestGetLessons:
    def test_returns_string(self) -> None:
        result = get_lessons()
        assert isinstance(result, str)

    def test_with_domain_filter(self) -> None:
        result = get_lessons(domain="platform")
        assert isinstance(result, str)

    def test_a_demoted_precedent_is_not_served(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The promote event is immutable, so ``get_lessons`` has to read
        the node's current lifecycle to withhold a demoted precedent.
        """
        graph = temp_registry.knowledge.graph_store
        event_log = temp_registry.operational.event_log
        for node_id, name, state in (
            ("prec-live", "Live lesson", "current"),
            ("prec-gone", "Demoted lesson", "demoted"),
        ):
            graph.upsert_node(
                node_id=node_id,
                node_type="precedent",
                properties={"name": name, LIFECYCLE_KEY: {"state": state}},
            )
            event_log.emit(
                EventType.PRECEDENT_PROMOTED,
                source="test",
                entity_id=node_id,
                payload={"title": name, "description": f"{name} body"},
            )

        result = get_lessons()

        assert "Live lesson" in result
        assert "Demoted lesson" not in result

    def test_a_mined_candidate_is_not_served_as_a_lesson(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The miner once emitted its candidates as ``PRECEDENT_PROMOTED``;
        those immutable rows must not reach ``get_lessons``, while a governed
        promotion still does.
        """
        event_log = temp_registry.operational.event_log
        emit_historical_miner_row(event_log, entity_id="mined-1", title="Mined guess")
        promote_through_executor(
            temp_registry, trace_id="trace-1", title="Approved lesson"
        )

        result = get_lessons()

        assert "Approved lesson" in result
        assert "Mined guess" not in result

    def test_a_reinstated_precedent_is_served_again(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Reader-completeness, the property PR #872 established for
        demotion, carried to its reversal: once ``precedent.reinstate``
        stamps the node back to ``"current"``, ``get_lessons`` must serve
        it again -- it reads the node's live lifecycle, not a value
        cached from an earlier call.
        """
        graph = temp_registry.knowledge.graph_store
        event_log = temp_registry.operational.event_log
        node_id = graph.upsert_node(
            node_id=None,
            node_type="precedent",
            properties={"name": "Pooling pattern"},
        )
        event_log.emit(
            EventType.PRECEDENT_PROMOTED,
            source="test",
            entity_id=node_id,
            payload={"title": "Pooling pattern", "description": "Pooling pattern body"},
        )
        executor = build_curate_executor(temp_registry, clearance="restricted")
        demote_result = executor.execute(
            Command(
                operation=Operation.PRECEDENT_DEMOTE,
                args={"target_id": node_id, "reason": "superseded"},
                target_id=node_id,
                target_type="precedent",
                requested_by="cli:demote-precedent",
            )
        )
        assert demote_result.status == CommandStatus.SUCCESS
        assert "Pooling pattern" not in get_lessons()

        reinstate_result = executor.execute(
            Command(
                operation=Operation.PRECEDENT_REINSTATE,
                args={"target_id": node_id, "reason": "demotion was a mistake"},
                target_id=node_id,
                target_type="precedent",
                requested_by="cli:reinstate-precedent",
            )
        )
        assert reinstate_result.status == CommandStatus.SUCCESS

        assert "Pooling pattern" in get_lessons()

    def test_invalid_limit_type_raises(self) -> None:
        # ``limit`` is typed ``int`` and is forwarded down to the SQL layer.
        # Passing a non-int surfaces a useful, non-generic error from the
        # store backend (TypeError or sqlite3 error) rather than being
        # silently coerced. We catch the union so the assertion stays
        # meaningful across SQLite versions / store backends.
        import sqlite3

        with pytest.raises((TypeError, sqlite3.IntegrityError, sqlite3.DataError)):
            get_lessons(limit="ten")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# get_objective_context
# ---------------------------------------------------------------------------


class TestGetObjectiveContext:
    def test_empty_intent_raises_invalid_params(self) -> None:
        for arg in ("", "   "):
            with pytest.raises(MCPError) as excinfo:
                get_objective_context(arg)
            assert excinfo.value.error.code == INVALID_PARAMS
            assert "intent must not be empty" in excinfo.value.error.message

    def test_returns_markdown_string(self) -> None:
        result = get_objective_context("ship the deploy checklist")
        assert isinstance(result, str)
        # Either the formatter rendered something, or the assembly failed
        # gracefully — both produce a string, not an exception.
        assert len(result) > 0

    def test_with_domain_filter(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.document_store.put(
            "doc-obj-domain", "platform deploy guide", metadata={"domain": "platform"}
        )
        result = get_objective_context(
            "release plan", domain="platform", max_tokens=1500
        )
        assert isinstance(result, str)

    def test_session_dedup_across_calls(self, temp_registry: StoreRegistry) -> None:
        # Just exercise the session_id path; semantic dedup is covered by
        # PackBuilder unit tests. Here we only assert the call shape works.
        first = get_objective_context("objective dedup probe", session_id="sess-obj-1")
        second = get_objective_context("objective dedup probe", session_id="sess-obj-1")
        assert isinstance(first, str)
        assert isinstance(second, str)

    def test_assembly_failure_raises_internal_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A pack-builder failure surfaces as ``MCPError(INTERNAL_ERROR)``
        with the original ``RuntimeError`` chained via ``__cause__``."""

        def _boom(_registry: object) -> None:
            msg = "fake builder failure"
            raise RuntimeError(msg)

        monkeypatch.setattr(context_tools_mod, "_build_pack_builder", _boom)
        with pytest.raises(MCPError) as excinfo:
            get_objective_context("anything")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "objective context" in err.error.message
        assert err.error.data is not None
        assert err.error.data["tool"] == "get_objective_context"
        # ``from exc`` preserves the original cause for operator debugging.
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert str(excinfo.value.__cause__) == "fake builder failure"


# ---------------------------------------------------------------------------
# get_task_context
# ---------------------------------------------------------------------------


class TestGetTaskContext:
    def test_empty_intent_raises_invalid_params(self) -> None:
        for arg in ("", "   "):
            with pytest.raises(MCPError) as excinfo:
                get_task_context(arg)
            assert excinfo.value.error.code == INVALID_PARAMS
            assert "intent must not be empty" in excinfo.value.error.message

    def test_returns_markdown_string(self) -> None:
        result = get_task_context("write SQL for sessions table")
        assert isinstance(result, str)
        assert len(result) > 0

    def test_with_entity_ids(self, temp_registry: StoreRegistry) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="uc://cat.sch.tbl",
            node_type="table",
            properties={"name": "sessions"},
        )
        result = get_task_context(
            "summarize sessions",
            entity_ids=["uc://cat.sch.tbl"],
            max_tokens=1500,
        )
        assert isinstance(result, str)

    def test_invalid_entity_ids_type_raises_internal_error(self) -> None:
        # ``entity_ids`` is typed ``list[str] | None``; passing a non-list
        # like an int triggers a TypeError/ValidationError that the outer
        # try/except wraps as ``MCPError(INTERNAL_ERROR)``.
        with pytest.raises(MCPError) as excinfo:
            get_task_context("intent", entity_ids=42)  # type: ignore[arg-type]
        assert excinfo.value.error.code == INTERNAL_ERROR

    def test_assembly_failure_raises_internal_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(_registry: object) -> None:
            msg = "fake builder failure"
            raise RuntimeError(msg)

        monkeypatch.setattr(context_tools_mod, "_build_pack_builder", _boom)
        with pytest.raises(MCPError) as excinfo:
            get_task_context("anything")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "task context" in err.error.message
        assert isinstance(excinfo.value.__cause__, RuntimeError)
        assert err.error.data is not None
        assert err.error.data["tool"] == "get_task_context"


# ---------------------------------------------------------------------------
# get_sectioned_context — error-path coverage beyond the happy path above
# ---------------------------------------------------------------------------


class TestGetSectionedContextErrors:
    def test_invalid_section_schema_raises_internal_error(self) -> None:
        """A section dict missing the required ``name`` key fails Pydantic
        validation; the outer wrapper surfaces this as INTERNAL_ERROR."""
        with pytest.raises(MCPError) as excinfo:
            get_sectioned_context(
                "intent",
                sections=[{"retrieval_affinities": ["domain_knowledge"]}],
            )
        assert excinfo.value.error.code == INTERNAL_ERROR

    def test_assembly_failure_raises_internal_error(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def _boom(_registry: object) -> None:
            msg = "fake builder failure"
            raise RuntimeError(msg)

        monkeypatch.setattr(context_tools_mod, "_build_pack_builder", _boom)
        with pytest.raises(MCPError) as excinfo:
            get_sectioned_context(
                "intent",
                sections=[
                    {
                        "name": "Background",
                        "retrieval_affinities": ["domain_knowledge"],
                        "max_tokens": 500,
                    }
                ],
            )
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "sectioned context" in err.error.message
        assert isinstance(excinfo.value.__cause__, RuntimeError)


# ---------------------------------------------------------------------------
# Session-aware dedup across MCP tools
# ---------------------------------------------------------------------------


class TestSessionAwareGetContext:
    def test_session_id_emits_pack_assembled_event(
        self, temp_registry: StoreRegistry
    ) -> None:
        from trellis.stores.base.event_log import EventType

        temp_registry.knowledge.document_store.put(
            "doc-session-1", "kubernetes deployment tips"
        )
        get_context("kubernetes", session_id="sess-1")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        matching = [e for e in events if e.payload.get("session_id") == "sess-1"]
        assert len(matching) == 1
        assert "doc-session-1" in matching[0].payload.get("injected_item_ids", [])

    def test_repeat_call_same_session_excludes_served_items(
        self, temp_registry: StoreRegistry
    ) -> None:
        temp_registry.knowledge.document_store.put(
            "doc-repeat", "kubernetes deployment tips"
        )
        first = get_context("kubernetes", session_id="sess-repeat")
        assert "doc-repeat" in first or len(first) > 0
        second = get_context("kubernetes", session_id="sess-repeat")
        # doc-repeat was served in first call; second call should report none
        assert "No context found" in second

    def test_different_session_not_deduped(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.document_store.put(
            "doc-isolated", "kubernetes deployment tips"
        )
        get_context("kubernetes", session_id="sess-A")
        other = get_context("kubernetes", session_id="sess-B")
        assert "No context found" not in other

    def test_no_session_id_no_dedup(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.document_store.put(
            "doc-nosess", "kubernetes deployment tips"
        )
        first = get_context("kubernetes")
        second = get_context("kubernetes")
        # Without session_id, both calls return content
        assert "No context found" not in first
        assert "No context found" not in second


# ---------------------------------------------------------------------------
# One retrieval path (#262): PackBuilder routing, aliases, rich telemetry
# ---------------------------------------------------------------------------


class TestOneRetrievalPath:
    """get_context / search / the sectioned aliases all route through
    PackBuilder — pack_id in output, rich PACK_ASSEMBLED, no fixed 0.5/0.3
    heuristic scores, aliases delegating to the shared path (#262)."""

    @pytest.fixture(autouse=True)
    def _graph_recency_fallback_opted_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """These tests rely on the unseeded recency window, opt-in since #961."""
        monkeypatch.setenv("TRELLIS_GRAPH_RECENCY_FALLBACK", "1")

    def test_hand_rolled_axis_merging_is_gone(self) -> None:
        """The hand-rolled flat-path helpers were deleted, not left dormant.

        ``_passes_domain_scope`` moved to the strategy layer; the flat path
        no longer owns a private domain post-filter. Guards against a future
        edit quietly reviving a second retrieval path in this module (#262).
        """
        assert not hasattr(server_mod, "_passes_domain_scope")

    def test_get_context_emits_pack_id_header_in_flat_mode(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Defect 2: the primary skill-recommended tool now emits the
        ``**pack_id:**`` header so pack-level feedback attribution works."""
        temp_registry.knowledge.document_store.put(
            "doc-pid", "kubernetes deployment rollout guide"
        )
        result = get_context("kubernetes deployment")
        assert "**pack_id:**" in result

    def test_search_emits_pack_id_header(self, temp_registry: StoreRegistry) -> None:
        temp_registry.knowledge.document_store.put("doc-s", "kubernetes guide")
        result = search("kubernetes")
        assert "**pack_id:**" in result

    def test_get_context_emits_rich_pack_assembled(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The flat path now emits PackBuilder's rich payload — ``pack_id``
        (entity_id), ``injected_items`` telemetry, and the RRF reranker
        stamp — replacing the old thin ``source="get_context"`` event."""
        temp_registry.knowledge.document_store.put(
            "doc-rich", "kubernetes deployment rollout"
        )
        get_context("kubernetes deployment")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert len(events) == 1
        ev = events[0]
        # entity_id carries the pack_id; the rich payload carries strategy
        # telemetry the old thin get_context payload lacked.
        assert ev.entity_id
        assert ev.payload.get("reranker") == "rrf"
        assert "injected_items" in ev.payload
        assert "doc-rich" in ev.payload.get("injected_item_ids", [])
        # The old flat path stamped source="get_context"; the routed path
        # stamps source="pack_builder".
        assert ev.source == "pack_builder"

    def test_no_fixed_heuristic_scores_in_flat_pack(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The deleted hand-rolled path assigned graph hits a fixed 0.5 and
        traces 0.3. Routed through RRF, per-item scores are fused
        reciprocal ranks — never the old constants."""
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="n-score",
            node_type="concept",
            properties={"name": "deployment pipeline detail"},
        )
        temp_registry.knowledge.document_store.put(
            "doc-score", "deployment pipeline detail runbook"
        )
        get_context("deployment pipeline detail")
        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        scores = [
            item.get("score_breakdown", {}).get("rrf_total")
            for ev in events
            for item in ev.payload.get("injected_items", [])
        ]
        assert scores, "expected rrf-scored items in the pack telemetry"
        assert all(s is not None for s in scores)
        # RRF total for a single-list hit is 1/(k+rank) — never 0.5 or 0.3.
        assert all(s not in (0.5, 0.3) for s in scores)

    def test_get_sectioned_context_alias_matches_canonical(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The ``get_sectioned_context`` alias returns the same shape as the
        canonical ``get_context(sections=...)`` for a fixed fixture."""
        temp_registry.knowledge.document_store.put(
            "doc-alias", "kubernetes deployment rollout notes"
        )
        sections = [
            {
                "name": "Background",
                "retrieval_affinities": ["domain_knowledge"],
                "max_tokens": 500,
            }
        ]
        via_alias = get_sectioned_context("kubernetes", sections=sections)
        via_canonical = get_context("kubernetes", sections=sections)

        def _strip_pack_id(text: str) -> str:
            return "\n".join(
                line for line in text.splitlines() if "pack_id" not in line
            )

        # pack_id differs per call; everything else (section headings, item
        # blocks) must be identical.
        assert _strip_pack_id(via_alias) == _strip_pack_id(via_canonical)

    def test_objective_and_task_aliases_delegate(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The fixed-layout aliases still assemble their named sections
        through the shared path and carry a pack_id."""
        obj = get_objective_context("release plan", max_tokens=1500)
        task = get_task_context("write SQL", max_tokens=1500)
        assert "Context for: release plan" in obj
        assert "**pack_id:**" in obj
        assert "Context for: write SQL" in task
        assert "**pack_id:**" in task

    def test_graph_axis_domain_mismatch_excluded(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The graph axis honors the #254 default-pass contract like the
        keyword and semantic axes: a node carrying an explicitly mismatched
        domain is excluded; a domain-less node still surfaces."""
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="n-graph-mismatch",
            node_type="concept",
            properties={"name": "deployment notes", "domain": "data"},
        )
        graph.upsert_node(
            node_id="n-graph-plain",
            node_type="concept",
            properties={"name": "deployment guide"},
        )
        result = get_context("deployment", domain="infra")
        assert "n-graph-plain" in result
        assert "n-graph-mismatch" not in result

    def test_graph_axis_domain_match_included(
        self, temp_registry: StoreRegistry
    ) -> None:
        graph = temp_registry.knowledge.graph_store
        graph.upsert_node(
            node_id="n-graph-match",
            node_type="concept",
            properties={"name": "deployment runbook", "domain": "infra"},
        )
        result = get_context("deployment", domain="infra")
        assert "n-graph-match" in result

    def test_search_large_limit_keeps_recall(
        self, temp_registry: StoreRegistry
    ) -> None:
        """``search(limit>20)`` fetches at least ``limit`` candidates per
        axis — the per-strategy default of 20 must not silently cap a
        large-limit caller's recall.

        The 30 docs carry *genuinely distinct* topics: with near-duplicate
        suppression now wired at assembly (#259), templated content that
        differs only by an index digit would (correctly) collapse into a
        handful of survivors and mask what this test measures — candidate
        fetch depth, not dedup.
        """
        doc_store = temp_registry.knowledge.document_store
        # 30 distinct kubernetes topics — all match the "kubernetes" query but
        # are mutually dissimilar, so MinHash keeps every one.
        topics = [
            "ingress routing",
            "pod autoscaling",
            "secret rotation",
            "node draining",
            "rolling upgrade",
            "canary release",
            "service mesh",
            "config maps",
            "persistent volumes",
            "network policy",
            "cluster autoscaler",
            "helm charts",
            "operator pattern",
            "sidecar injection",
            "resource quotas",
            "pod affinity",
            "taints tolerations",
            "readiness probes",
            "liveness checks",
            "batch jobs",
            "vertical scaling",
            "namespace isolation",
            "rbac policies",
            "admission control",
            "custom resources",
            "gpu scheduling",
            "cron workloads",
            "stateful sets",
            "daemon sets",
            "init containers",
        ]
        for i, topic in enumerate(topics):
            doc_store.put(f"doc-recall-{i:02d}", f"kubernetes {topic} deployment guide")
        result = search("kubernetes", limit=50, max_tokens=8000)
        served = sum(1 for i in range(len(topics)) if f"doc-recall-{i:02d}" in result)
        assert served > 20

    def test_session_dedup_tolerates_historical_thin_pack_assembled(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Backward-compat: PackBuilder's session-dedup (the consumer this
        change relies on) must tolerate the *old* thin get_context event
        shape (source='get_context', injected_item_ids only, no pack_id /
        injected_items). A historical thin event still dedups the item."""
        temp_registry.knowledge.document_store.put(
            "doc-thin", "kubernetes deployment tips"
        )
        # Simulate a pre-#262 thin PACK_ASSEMBLED event for this session.
        temp_registry.operational.event_log.emit(
            EventType.PACK_ASSEMBLED,
            source="get_context",
            entity_type="pack",
            payload={
                "intent": "kubernetes",
                "session_id": "sess-thin",
                "items_count": 1,
                "injected_item_ids": ["doc-thin"],
            },
        )
        # A fresh routed call in the same session must exclude the served item.
        result = get_context("kubernetes", session_id="sess-thin")
        assert "No context found" in result


# ---------------------------------------------------------------------------
# Near-duplicate suppression at pack assembly (#259 / F14)
# ---------------------------------------------------------------------------


class TestNearDuplicateSuppression:
    """``_build_pack_builder`` now passes a semantic-dedup config, so every
    routed retrieval tool (#262) collapses cross-source near-duplicates —
    the F14 finding: the same fact stored via ``save_memory`` and via corpus
    ingestion surfaced both copies in one pack.
    """

    #: A synthetic fact modelling the F14 pilot pair, one paragraph. Content
    #: is invented and carries no real infrastructure detail.
    _FACT = (
        "The staging deployment pipeline runs the full migration suite before "
        "promoting a build, then validates the schema against a read replica "
        "and posts a summary to the release channel. Rollbacks trigger "
        "automatically when the post-deploy smoke tests fail. The pipeline "
        "config is reviewed by two engineers before any change merges."
    )
    #: Same fact wrapped in YAML frontmatter + heading (the corpus copy).
    _CORPUS_COPY = (
        "---\n"
        "source: notes-import\n"
        "tags: [deploy, pipeline]\n"
        "---\n"
        "# Note: staging deployment pipeline\n\n" + _FACT
    )

    def test_build_pack_builder_wires_semantic_dedup(
        self, temp_registry: StoreRegistry
    ) -> None:
        """The construction site passes a working config (default 0.85)."""
        from trellis.retrieve.pack_builder import SemanticDedupConfig

        builder = server_mod._build_pack_builder(temp_registry)
        config = builder._semantic_dedup
        assert isinstance(config, SemanticDedupConfig)
        assert config.threshold == 0.85

    def test_f14_cross_source_pair_collapses_end_to_end(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Two near-duplicate docs (raw save_memory copy + frontmatter-wrapped
        corpus copy) reach the pack via the real retrieval path; exactly one
        survives and the suppression is visible in telemetry."""
        doc_store = temp_registry.knowledge.document_store
        doc_store.put("sm-pipeline", self._FACT)
        doc_store.put("corpus-pipeline", self._CORPUS_COPY)

        result = get_context(
            "staging deployment pipeline migration rollback", max_tokens=4000
        )

        survivors = [
            doc_id for doc_id in ("sm-pipeline", "corpus-pipeline") if doc_id in result
        ]
        assert len(survivors) == 1, f"expected one survivor, got {survivors}"

        events = temp_registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=10
        )
        assert events
        payload = events[-1].payload
        assert payload["semantic_dedup_enabled"] is True
        assert payload["semantic_dedup_rejected"] >= 1

    def test_distinct_docs_are_not_over_suppressed_end_to_end(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Two genuinely different facts both survive — no over-suppression."""
        doc_store = temp_registry.knowledge.document_store
        doc_store.put("d-pipeline", self._FACT)
        doc_store.put(
            "d-backups",
            "Nightly database backups are written to object storage at 02:00 "
            "and retained for thirty days. Restores are rehearsed quarterly "
            "against a throwaway environment and alert if a run is skipped.",
        )
        result = get_context("deployment and backup operations notes", max_tokens=4000)
        assert "d-pipeline" in result
        assert "d-backups" in result


# ---------------------------------------------------------------------------
# Prewarm (http transport only)
# ---------------------------------------------------------------------------


class TestPrewarmRegistry:
    """``_prewarm_registry``'s per-component degradation warning.

    #830 gate verdict mutant M2 dropped ``error_type`` from the warning
    and survived tests/unit/mcp plus the hook's own tests (676 passed) —
    nothing asserted the field exists or names the failing component's
    own cause, rather than some other component's.
    """

    def test_embedding_fn_failure_warns_with_its_own_error_type(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``vector_store`` succeeds here (so it logs nothing); only
        ``embedding_fn`` fails, and the warning must name that failure's
        own ``error_type`` — not drop the field, and not some other
        component's."""
        from unittest.mock import PropertyMock

        monkeypatch.setattr(server_mod, "_get_minhash_index", lambda registry: None)
        monkeypatch.setattr(wiring_mod, "_memory_extractor", None)
        monkeypatch.setattr(wiring_mod, "_memory_extractor_attempted", False)
        monkeypatch.delenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", raising=False)

        registry = MagicMock()
        type(registry).embedding_fn = PropertyMock(
            side_effect=ConfigError("no key", setting="embeddings.provider")
        )

        # The package's autouse `_suppress_structlog` filters below
        # CRITICAL at the `wrapper_class` level, which `capture_logs`
        # cannot see past (it only replaces processors) — lift it, and
        # evict the module logger's memoised bind so the lift actually
        # reaches `server_mod.logger` (see TestBuildLlmClientRouting.logs).
        prior = structlog.get_config()
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(logging.NOTSET)
        )
        try:
            with capture_logs() as logs:
                clear_cached_logger_proxies()
                server_mod._prewarm_registry(registry)
        finally:
            structlog.configure(**prior)
            clear_cached_logger_proxies()

        unavailable = [
            (entry["component"], entry["error_type"])
            for entry in logs
            if entry["event"] == "mcp_prewarm_optional_unavailable"
        ]
        assert unavailable == [("embedding_fn", "ConfigError")]


# ---------------------------------------------------------------------------
# Shutdown handling
# ---------------------------------------------------------------------------


class TestMainShutdown:
    """``main()`` must close the cached registry on exit, even if mcp.run raises.

    Regression guard for the Postgres-pool / Neo4j-driver leak that
    used to happen on stdio EOF: the cached :class:`StoreRegistry`
    held connections open until the process was reaped.
    """

    def _drain_registry(self) -> None:
        """Reset module-level state so each test starts clean."""
        if wiring_mod._registry is not None:
            with contextlib.suppress(Exception):
                wiring_mod._registry.close()
        wiring_mod._registry = None

    def test_main_closes_registry_on_clean_exit(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._drain_registry()
        registry = StoreRegistry(stores_dir=tmp_path / "stores2")
        registry.stores_dir.mkdir(parents=True)
        # Touch a store so close() has something to do.
        registry.knowledge.document_store.put("doc1", "shutdown probe")
        wiring_mod._registry = registry
        close_calls: list[int] = []
        original_close = registry.close

        def _tracking_close() -> None:
            close_calls.append(1)
            original_close()

        monkeypatch.setattr(registry, "close", _tracking_close)
        monkeypatch.setattr(server_mod.mcp, "run", lambda: None)
        # configure_stderr_logging mutates global structlog config — keep
        # the conftest CRITICAL filter by stubbing it out here.
        monkeypatch.setattr(server_mod, "configure_stderr_logging", lambda: None)

        server_mod.main()

        assert close_calls == [1]
        assert wiring_mod._registry is None

    def test_main_closes_registry_when_run_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        self._drain_registry()
        registry = StoreRegistry(stores_dir=tmp_path / "stores3")
        registry.stores_dir.mkdir(parents=True)
        wiring_mod._registry = registry
        close_calls: list[int] = []
        original_close = registry.close

        def _tracking_close() -> None:
            close_calls.append(1)
            original_close()

        def _boom() -> None:
            msg = "simulated mcp.run failure"
            raise RuntimeError(msg)

        monkeypatch.setattr(registry, "close", _tracking_close)
        monkeypatch.setattr(server_mod.mcp, "run", _boom)
        monkeypatch.setattr(server_mod, "configure_stderr_logging", lambda: None)

        with pytest.raises(RuntimeError, match="simulated"):
            server_mod.main()

        assert close_calls == [1]
        assert wiring_mod._registry is None

    def test_main_logs_write_provenance_on_the_stdio_path(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """stdio is the default transport and the host integration's path.

        The stamp used to be logged inside ``_prewarm_registry``, which
        only the http branch calls — so an operator grepping a stdio
        session's stderr found nothing and concluded the build was
        unstamped.
        """
        self._drain_registry()
        monkeypatch.setattr(server_mod.mcp, "run", lambda: None)
        monkeypatch.setattr(server_mod, "configure_stderr_logging", lambda: None)
        # The conftest filters structlog below CRITICAL at the bound-logger
        # level, so ``capture_logs`` never sees an info line; record the
        # module logger's calls directly instead.
        recorded: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            server_mod.logger,
            "info",
            lambda event, **kw: recorded.append((event, kw)),
        )

        server_mod.main()

        (fields,) = [kw for event, kw in recorded if event == "mcp_write_provenance"]
        assert fields["version"]
        assert "env_flags" in fields

    def test_main_no_registry_constructed_no_close(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If no tool ever called ``_get_registry()``, finally must no-op."""
        self._drain_registry()
        # No registry constructed; the autouse temp_registry fixture
        # already nulled it out via teardown, but be explicit.
        assert wiring_mod._registry is None
        monkeypatch.setattr(server_mod.mcp, "run", lambda: None)
        monkeypatch.setattr(server_mod, "configure_stderr_logging", lambda: None)

        # Should not raise.
        server_mod.main()
        assert wiring_mod._registry is None


# ---------------------------------------------------------------------------
# C2 Phase 3 — structured-error protocol coverage
# ---------------------------------------------------------------------------
#
# These tests exercise the loud-failure contract from the silent-fallback
# cleanup track: store-layer outages inside a tool handler must surface
# as ``MCPError`` with a meaningful JSON-RPC ``code`` and the original
# exception chained via ``__cause__``. They complement the per-tool
# error-path tests above by force-feeding store failures from outside
# and asserting on the resulting structured error.


def _patch_method_to_raise(
    monkeypatch: pytest.MonkeyPatch,
    target: object,
    method_name: str,
    exc: BaseException,
) -> None:
    """Patch ``target.method_name`` to a callable that raises ``exc``.

    Used to force a specific sub-system failure inside an aggregator-style
    tool (``get_context``, ``search``) without replacing the whole store
    object (which can't be assigned through the ``_KnowledgePlane``
    property without a setter).
    """

    def _boom(*_args: object, **_kwargs: object) -> object:
        raise exc

    monkeypatch.setattr(target, method_name, _boom)


class TestStructuredErrorContract:
    """Each test covers a different ``MCPError`` category. The combined
    set demonstrates the four codes the contract exposes:

    * ``INVALID_PARAMS`` — pre-flight validation.
    * ``RESOURCE_NOT_FOUND`` — handler asked for a missing entity.
    * ``MUTATION_FAILED`` — governed mutation returned non-success.
    * ``INTERNAL_ERROR`` — unexpected sub-system failure with cause chain.
    """

    @pytest.fixture(autouse=True)
    def _graph_recency_fallback_opted_in(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """These tests rely on the unseeded recency window, opt-in since #961."""
        monkeypatch.setenv("TRELLIS_GRAPH_RECENCY_FALLBACK", "1")

    def test_get_context_single_axis_outage_degrades_gracefully(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A single-axis outage (document store) degrades to the surviving
        axes instead of failing the whole call — degraded but *serving*.

        #262 routed ``get_context`` onto the one PackBuilder path and
        deliberately adopted PackBuilder's partial-failure posture: the
        keyword strategy raising is tolerated because sibling strategies
        (graph, semantic) can still assemble a pack. The pre-#262
        loud-raise-on-any-axis behaviour was the accepted-trade-off the
        consolidation removes.
        """
        # Seed the healthy axis: a graph node the surviving strategy serves.
        temp_registry.knowledge.graph_store.upsert_node(
            node_id="n-survivor",
            node_type="concept",
            properties={"name": "deployment pipeline"},
        )
        boom = RuntimeError("fake doc store outage")
        _patch_method_to_raise(
            monkeypatch, temp_registry.knowledge.document_store, "search", boom
        )

        # Keyword axis is down; the graph axis must still serve its item.
        result = get_context("kubernetes")
        assert "n-survivor" in result
        assert "No context found" not in result

    def test_get_context_total_retrieval_outage_surfaces_internal_error(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """When *every* axis fails, PackBuilder raises ``PackAssemblyError``,
        which ``get_context`` surfaces as ``INTERNAL_ERROR`` with the cause
        chained — loud-by-default is preserved for total failure."""
        from trellis.retrieve.pack_builder import PackAssemblyError

        _patch_method_to_raise(
            monkeypatch,
            temp_registry.knowledge.document_store,
            "search",
            RuntimeError("doc store down"),
        )
        _patch_method_to_raise(
            monkeypatch,
            temp_registry.knowledge.graph_store,
            "query",
            RuntimeError("graph store down"),
        )

        with pytest.raises(MCPError) as excinfo:
            get_context("anything")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert err.error.data is not None
        assert err.error.data["tool"] == "get_context"
        # ``raise … from exc`` preserves the cause chain so operators see
        # the underlying PackAssemblyError in server logs.
        assert isinstance(excinfo.value.__cause__, PackAssemblyError)

    def test_save_experience_invalid_trace_data_carries_field(self) -> None:
        """Invalid trace JSON surfaces as INVALID_PARAMS with the
        offending field name in ``data`` so a programmatic agent can
        switch on the field without parsing the prose message."""
        with pytest.raises(MCPError) as excinfo:
            save_experience("not-json")
        err = excinfo.value
        assert err.error.code == INVALID_PARAMS
        assert err.error.data is not None
        assert err.error.data["field"] == "trace_json"
        assert "error_class" in err.error.data

    def test_save_experience_mutation_failure_surfaces_mutation_failed(
        self,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If the executor returns a non-success ``CommandResult``, the
        tool raises ``MCPError(MUTATION_FAILED, …)`` rather than the old
        ``"Error: Failed to store trace — ..."`` string."""
        from trellis.mutate import CommandStatus

        class _FailingExecutor:
            def execute(self, _command: object) -> object:
                class _R:
                    status = CommandStatus.FAILED
                    command_id = "cmd-xyz"
                    message = "synthetic handler error"
                    created_id = None

                return _R()

        monkeypatch.setattr(
            experience_tools_mod,
            "build_curate_executor",
            lambda _registry, **_kwargs: _FailingExecutor(),
        )

        # Build a syntactically valid trace JSON so we reach the executor.
        trace = {
            "source": "agent",
            "intent": "trigger executor failure",
            "context": {"agent_id": "test-agent"},
            "steps": [
                {
                    "step_type": "action",
                    "name": "noop",
                    "args": {},
                    "result": {"status": "ok"},
                }
            ],
            "outcome": {"status": "success", "summary": "synthetic"},
        }
        from trellis.mcp.server import MUTATION_FAILED as _MUTATION_FAILED

        with pytest.raises(MCPError) as excinfo:
            save_experience(json.dumps(trace))
        err = excinfo.value
        assert err.error.code == _MUTATION_FAILED
        assert "failed to store trace" in err.error.message
        assert "synthetic handler error" in err.error.message
        assert err.error.data is not None
        assert err.error.data["status"] == "failed"
        assert err.error.data["command_id"] == "cmd-xyz"

    def test_get_graph_not_found_uses_resource_not_found_code(self) -> None:
        """``get_graph`` for an unknown entity uses the app-layer
        ``RESOURCE_NOT_FOUND`` code, not the catch-all INTERNAL_ERROR.
        Agents differentiate "ask for a different entity" from "retry later"."""
        with pytest.raises(MCPError) as excinfo:
            get_graph("zorblax-not-real")
        err = excinfo.value
        assert err.error.code == RESOURCE_NOT_FOUND
        # Code lives in the documented app-layer JSON-RPC range.
        assert -32099 <= err.error.code <= -32000
        assert err.error.data == {"entity_id": "zorblax-not-real"}

    def test_save_memory_event_emission_failure_chains_cause(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An event-log outage inside ``save_memory`` raises with the
        original exception chained — used to be a silent debug log.

        It surfaces at the ``MEMORY_STORED`` emit, which is this tool's own
        documented acceptance record and a hard requirement. Before #551 it
        surfaced one emit earlier, at the executor's Stage 5 audit event,
        because that was the first ``emit`` a total outage reached and
        nothing guarded it — so this test passed while reading the *audit*
        failure, not the tool's. The guard moved the boundary; it did not
        make the outage quiet.
        """
        boom = RuntimeError("fake event-log outage")

        def _boom(*args: object, **kwargs: object) -> None:
            raise boom

        monkeypatch.setattr(temp_registry.operational.event_log, "emit", _boom)

        with pytest.raises(MCPError) as excinfo:
            save_memory("unique memory content for emission failure test")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "MEMORY_STORED" in err.error.message
        assert err.error.data is not None
        assert err.error.data["stage"] == "memory_stored_emit"
        assert excinfo.value.__cause__ is boom

    def test_save_memory_survives_an_audit_emit_outage_and_says_nothing_false(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """#551 at the surface that motivated it, with only Stage 5 dark.

        The document is committed before Stage 5 runs, so failing the call
        would report a completed write as a failure and leave no audit
        record of either. The write now stands, the tool's own required
        ``MEMORY_STORED`` record is written, and the missing audit event is
        missing *and nothing claims otherwise* — the trade the guard makes,
        pinned here rather than implied.
        """
        event_log = temp_registry.operational.event_log
        real_emit = event_log.emit
        boom = StoreError("audit log is down")

        def _fail_only_the_audit_event(
            event_type: EventType, *args: object, **kwargs: object
        ) -> object:
            if event_type is EventType.MUTATION_EXECUTED:
                raise boom
            return real_emit(event_type, *args, **kwargs)

        monkeypatch.setattr(event_log, "emit", _fail_only_the_audit_event)

        result = save_memory("memory written while the audit log is down")

        assert result.startswith("Memory saved: ")
        stored_id = result.removeprefix("Memory saved: ").strip()
        assert temp_registry.knowledge.document_store.get(stored_id) is not None
        assert [
            event
            for event in event_log.get_events(
                event_type=EventType.MEMORY_STORED, limit=50
            )
            if event.entity_id == stored_id
        ], "the tool's own acceptance record is not what the guard covers"
        assert not [
            event
            for event in event_log.get_events(
                event_type=EventType.MUTATION_EXECUTED, limit=50
            )
            if event.entity_id == stored_id
        ], "the audit event really is absent — that is the degradation"

    def test_save_memory_governed_write_failure_chains_cause(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """Whatever still escapes ``execute`` is reported as itself.

        The arm used to attribute every escape to the Stage 5 emit, which
        was ~true only because the emit was the sole thing that could get
        out. Now that it cannot, an unqualified attribution would be wrong
        every single time, so the message names the write, not a stage it
        cannot have failed at.
        """
        boom = RuntimeError("pipeline blew up before any emit")

        def _boom(*args: object, **kwargs: object) -> None:
            raise boom

        monkeypatch.setattr(MutationExecutor, "execute", _boom)

        with pytest.raises(MCPError) as excinfo:
            save_memory("unique content for a non-emit pipeline failure")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "governed memory write failed" in err.error.message
        assert "MUTATION_EXECUTED" not in err.error.message
        assert err.error.data is not None
        assert err.error.data["stage"] == "evidence_ingest"
        assert err.error.data["error_class"] == "RuntimeError"
        assert excinfo.value.__cause__ is boom

    def test_save_memory_minhash_init_failure_chains_cause(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """If MinHash index init blows up, ``save_memory`` raises rather
        than silently disabling fuzzy dedup."""
        # Reset module-level cache so _get_minhash_index will try to build.
        monkeypatch.setattr(wiring_mod, "_minhash_index", None)
        # Seeding is off by default (#402), so the read the seed makes only
        # happens when an operator has asked for it — enable it, or this
        # test pins error chaining on a code path that never runs.
        monkeypatch.setenv(MINHASH_SEED_MAX_DOCS_ENV, "500")
        boom = RuntimeError("fake minhash init failure")

        def _boom(*args: object, **kwargs: object) -> list[dict[str, object]]:
            raise boom

        # Force the seed-from-docs path to blow up — the constructor
        # itself is happy; the seed loop is where the error appears.
        monkeypatch.setattr(
            temp_registry.knowledge.document_store, "list_documents", _boom
        )

        with pytest.raises(MCPError) as excinfo:
            save_memory("content that triggers minhash seed")
        err = excinfo.value
        assert err.error.code == INTERNAL_ERROR
        assert "MinHash" in err.error.message
        assert err.error.data == {"stage": "minhash_index_init"}
        assert excinfo.value.__cause__ is boom

    def test_minhash_seed_warns_when_seeding_is_disabled_on_a_stocked_store(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """A knowingly-inert safety feature has to say so at WARNING.

        Seeding the fuzzy-dedup index from the store is opt-in and off by
        default (#402), so on a stocked store ``save_memory`` compares only
        against memories written by the same process. That is a deliberate
        posture, not a defect — but an operator who believes fuzzy dedup
        covers their corpus is wrong, and the pre-existing
        ``minhash_index_initialized`` line reports it at DEBUG, which is how
        the broken ``search("")`` seed went unnoticed in the first place.
        """
        monkeypatch.setattr(wiring_mod, "_minhash_index", None)
        temp_registry.knowledge.document_store.put("seeded", "prior memory content")
        recorded: list[tuple[str, dict[str, Any]]] = []
        monkeypatch.setattr(
            wiring_mod.logger,
            "warning",
            lambda event, **kw: recorded.append((event, kw)),
        )

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 0
        (fields,) = [
            kw for event, kw in recorded if event == "minhash_index_seed_disabled"
        ]
        assert fields["issue"] == 402
        assert fields["stored_documents"] == 1
        assert MINHASH_SEED_MAX_DOCS_ENV in fields["reason"]

    def test_minhash_seed_is_silent_on_an_empty_store(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """An empty store legitimately seeds nothing — that is not a defect.

        Without this guard the warning fires on every fresh install and in
        every unit test, which is how a real warning becomes noise nobody
        reads.
        """
        monkeypatch.setattr(wiring_mod, "_minhash_index", None)
        recorded: list[str] = []
        monkeypatch.setattr(
            wiring_mod.logger,
            "warning",
            lambda event, **kw: recorded.append(event),
        )

        server_mod._get_minhash_index(temp_registry)

        assert "minhash_index_seed_empty" not in recorded

    def test_minhash_seed_respects_a_settings_only_override(
        self,
        temp_registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        """``minhash_seed_max_docs`` is read through ``resolve_write_behaviour``
        (see its ``SettingSpec.restart_required`` in
        ``trellis.core.settings_registry``, which still calls it live within
        one process) — proven here with a settings row and no env var at
        all, bounding the seed to exactly the configured count on a store
        that holds more than that.
        """
        from trellis.stores.settings_store import SettingsStore

        monkeypatch.setattr(wiring_mod, "_minhash_index", None)
        monkeypatch.delenv(MINHASH_SEED_MAX_DOCS_ENV, raising=False)
        assert temp_registry.stores_dir is not None
        SettingsStore(temp_registry.stores_dir / "settings.json").set(
            "minhash_seed_max_docs", 2
        )
        document_store = temp_registry.knowledge.document_store
        document_store.put("doc_1", "first prior memory content")
        document_store.put("doc_2", "second prior memory content")
        document_store.put("doc_3", "third prior memory content")

        index = server_mod._get_minhash_index(temp_registry)

        assert index.size == 2

    def test_record_feedback_missing_ids_data_lists_both_fields(self) -> None:
        """The ``data`` payload lists every field involved in the
        validation rule (one-of), not just the singular ``field`` key.
        Agents can render a clearer prompt from this."""
        with pytest.raises(MCPError) as excinfo:
            record_feedback(success=True)
        err = excinfo.value
        assert err.error.code == INVALID_PARAMS
        assert err.error.data == {"fields": ["trace_id", "pack_id"]}

    def test_execute_mutation_non_dict_args_uses_data_type_hint(self) -> None:
        """The ``data['type']`` reflects the offending value's Python type
        so the agent can self-correct (e.g. ``"args must be a dict; got str"``)."""
        from trellis.mcp.server import execute_mutation as _em

        em = unwrap_tool(_em)
        with pytest.raises(MCPError) as excinfo:
            em(operation="link.create", args="not a dict")  # type: ignore[arg-type]
        err = excinfo.value
        assert err.error.code == INVALID_PARAMS
        assert err.error.data is not None
        assert err.error.data["field"] == "args"
        assert err.error.data["type"] == "str"


class TestServerInstructions:
    """The ``instructions`` string is the contract that travels with the server.

    It is returned in the MCP ``initialize`` response, so it is the only
    guidance every client gets without local setup — host-side skills and hooks
    live on one machine and do not follow the connector. These tests pin the
    behaviours it must keep carrying, so it cannot quietly decay back into a
    product description (which is what it was before, and why a live deployment
    ran 6 retrievals across 88 sessions).
    """

    def test_names_the_three_loop_tools(self) -> None:
        text = server_mod.mcp.instructions or ""
        for tool in ("get_context", "save_experience", "record_feedback"):
            assert tool in text, f"instructions must name {tool}"

    def test_demands_item_level_feedback_attribution(self) -> None:
        """Unattributed feedback cannot join the pack, so saying so is the point."""
        text = server_mod.mcp.instructions or ""
        assert "helpful_item_ids" in text
        assert "unhelpful_item_ids" in text

    def test_states_what_domain_scoping_drops(self) -> None:
        """`domain=` passes domain-less memories but drops other domains'.

        The text once called it "safe to pass", which held only for memories
        with no domain; a caller that passed it every time lost every other
        project's items without being told.
        """
        text = server_mod.mcp.instructions or ""
        assert "domain=" in text
        assert "default-pass" in text
        assert "drops other domains'" in text
        assert "omit it to search across projects" in text
        assert "safe to pass" not in text

    def test_orders_retrieval_before_recording(self) -> None:
        """Retrieval is the starved half; it has to come first in the text too."""
        text = server_mod.mcp.instructions or ""
        assert text.index("get_context") < text.index("save_experience")

    def test_leads_with_rating_and_names_the_advisory_field(self) -> None:
        """The pack footer, the docstring and the instructions teach one call."""
        text = server_mod.mcp.instructions or ""
        assert "rating" in text
        assert "followed_advisory_ids" in text

    def test_warns_that_a_steps_result_is_an_object(self) -> None:
        """A client decides whether to call a tool before it reads the
        docstring, so the trap that rejects most writes belongs here too."""
        text = server_mod.mcp.instructions or ""
        assert "`result` is an object" in text

    def test_describes_the_pack_the_way_it_renders(
        self, temp_registry: StoreRegistry
    ) -> None:
        """Every claim about the pack's shape is checked against a rendered one.

        The instructions say the header carries the ``pack_id``, that item ids
        sit in backticks, and that a ``**Withheld:**`` line counts what was
        not served. Render each and look, rather than trusting the prose.
        """
        text = server_mod.mcp.instructions or ""
        temp_registry.knowledge.document_store.put(
            "doc1", "How to deploy the platform safely"
        )

        rendered = get_context("deploy platform")
        header, _, _ = rendered.partition("\n\n")
        assert "`pack_id`" in text
        assert "**pack_id:** `" in header
        assert "## [document] `doc1`" in rendered
        assert "backticks" in text

        withheld = format_withholding_note(
            WithholdingSummary(groups=(WithheldGroup(reason="archived", count=2),))
        )
        assert withheld.startswith("**Withheld:**")
        assert "**Withheld:**" in text

    def test_stays_short_enough_to_inject_every_session(self) -> None:
        """It rides in every session on every client — cap the token cost."""
        text = server_mod.mcp.instructions or ""
        assert 400 < len(text) < 2000, f"instructions are {len(text)} chars"


class TestResolveIntKnobWarningEventNames:
    """Pins the ``mcp_server.bad_env_int`` / ``mcp_server.bad_settings_int``
    warning event names of the MCP pack-size resolvers, which live in
    ``trellis.core.knobs`` and keep the event prefix they had in this module.
    """

    @pytest.fixture
    def logs(self) -> Iterator[list[dict[str, Any]]]:
        """See ``TestBuildLlmClientRouting.logs`` above for why both the
        processor swap and the proxy-cache eviction are required."""
        prior = structlog.get_config()
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(logging.NOTSET)
        )
        try:
            with capture_logs() as captured:
                clear_cached_logger_proxies()
                yield captured
        finally:
            structlog.configure(**prior)
            clear_cached_logger_proxies()

    def test_bad_env_value_logs_mcp_server_bad_env_int(
        self, monkeypatch: pytest.MonkeyPatch, logs: list[dict[str, Any]]
    ) -> None:
        monkeypatch.setenv(knobs.GET_CONTEXT_MAX_TOKENS_ENV, "not-an-int")

        value = knobs.resolve_get_context_max_tokens(None)

        assert value == 2000
        lines = [e for e in logs if e["event"] == "mcp_server.bad_env_int"]
        assert len(lines) == 1
        assert lines[0]["var"] == knobs.GET_CONTEXT_MAX_TOKENS_ENV
        assert "value" not in lines[0]

    def test_bad_settings_value_logs_mcp_server_bad_settings_int(
        self, logs: list[dict[str, Any]]
    ) -> None:
        settings = {knobs.GET_CONTEXT_MAX_TOKENS_SETTING: "not-an-int"}

        value = knobs.resolve_get_context_max_tokens(settings)

        assert value == 2000
        lines = [e for e in logs if e["event"] == "mcp_server.bad_settings_int"]
        assert len(lines) == 1
        assert lines[0]["setting"] == knobs.GET_CONTEXT_MAX_TOKENS_SETTING
        assert "value" not in lines[0]
