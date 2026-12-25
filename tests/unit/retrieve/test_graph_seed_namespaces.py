"""``TRELLIS_GRAPH_SEED_NAMESPACES`` and the per-item seed-path record.

Three properties are pinned here:

* **Unset is today.** With the variable unset (and no settings row) the
  extractor is built exactly as before, probes the same namespaces in the
  same order and serves the same items. The record is additive metadata; it
  does not change which item is served or where.
* **A bad value is loud.** An unknown name or an empty list raises
  ``ConfigError`` from env or settings, and ``validate_value`` refuses it,
  rather than narrowing the roster to something the operator did not write.
* **The record reaches the event.** Each graph item says which seed path
  reached it, under a documented tie-break, and that name survives into the
  ``PACK_ASSEMBLED.injected_items[]`` row ``trellis analyze value`` reads.

Aliases are not a namespace: a restricted list leaves the alias path on.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from structlog.testing import capture_logs

from trellis.core.settings_registry import (
    SETTINGS_REGISTRY,
    parse_member_list,
    validate_value,
)
from trellis.errors import ConfigError
from trellis.extract.entity_resolution import NAME_ALIAS_SOURCE_SYSTEM
from trellis.retrieve.builder_factory import (
    GRAPH_RECENCY_FALLBACK_ENV,
    GRAPH_SEED_NAMESPACES_ENV,
    GRAPH_SEED_NAMESPACES_INVALID,
    GRAPH_SEEDING_ENV,
    _graph_seed_namespaces,
    _resolve_seed_namespaces,
    build_pack_builder,
    describe_axes,
)
from trellis.retrieve.pack_builder import PackBuilder
from trellis.retrieve.strategies import (
    DEFAULT_SEED_NAMESPACES,
    GRAPH_AXIS_UNSEEDED_FALLBACK_OFF,
    GRAPH_CALLER_SEED_IDS_KEY,
    GRAPH_SEED_NAMESPACE_KEY,
    SEED_PATH_ALIAS,
    SEED_PATH_CALLER,
    SEED_PATH_SEED_IDS,
    SEED_PATH_UNATTRIBUTED,
    GraphSearch,
    NamespaceSeedExtractor,
    _seed_path_by_node,
)
from trellis.schemas.pack import SectionRequest
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis.stores.settings_store import SettingsStore

_SETTING = "graph_seed_namespaces"
_NO_TOOL = "domain,team,artifact,agent"


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in (
        GRAPH_SEED_NAMESPACES_ENV,
        GRAPH_SEEDING_ENV,
        GRAPH_RECENCY_FALLBACK_ENV,
    ):
        monkeypatch.delenv(var, raising=False)


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores_dir = tmp_path / "stores"
    stores_dir.mkdir()
    return StoreRegistry(stores_dir=stores_dir)


def _node(registry: StoreRegistry, node_id: str, node_type: str, name: str) -> None:
    registry.knowledge.graph_store.upsert_node(
        node_id, node_type, {"name": name, "description": f"{name} " * 8}
    )


def _seed_graph(registry: StoreRegistry) -> None:
    """A domain node and a tool node an intent can name, each with a neighbour."""
    _node(registry, "domain:ledgerly", "domain", "ledgerly")
    _node(registry, "act:ledger-1", "activity", "reconcile the ledgerly books")
    registry.knowledge.graph_store.upsert_edge(
        "domain:ledgerly", "act:ledger-1", "relates_to"
    )
    _node(registry, "tool:deploy", "tool", "deploy")
    _node(registry, "act:deploy-1", "activity", "roll the widget build out")
    registry.knowledge.graph_store.upsert_edge(
        "tool:deploy", "act:deploy-1", "relates_to"
    )
    for i in range(3):
        _node(registry, f"concept:other-{i}", "concept", f"unrelated thing {i}")


def _extractor(builder: PackBuilder) -> NamespaceSeedExtractor:
    axes = [s for s in builder._strategies if isinstance(s, GraphSearch)]
    assert len(axes) == 1
    extractor = axes[0]._seed_extractor
    assert isinstance(extractor, NamespaceSeedExtractor)
    return extractor


def _assembled(registry: StoreRegistry, pack_id: str) -> dict[str, Any]:
    events = registry.operational.event_log.get_events(
        event_type=EventType.PACK_ASSEMBLED, entity_id=pack_id, limit=10
    )
    assert len(events) == 1
    return dict(events[0].payload)


def _axes(builder: PackBuilder, report: Any) -> dict[str, Any]:
    return dict(
        describe_axes(
            builder,
            report.strategies_used,
            embedder_configured=False,
            graph_axis=report.graph_axis,
        )
    )


def _served(pack: Any) -> list[tuple[Any, ...]]:
    """What a pack serves, minus the record this change adds."""
    return [
        (
            i.item_id,
            i.item_type,
            i.excerpt,
            i.relevance_score,
            {
                k: v
                for k, v in (i.metadata or {}).items()
                if k != GRAPH_SEED_NAMESPACE_KEY
            },
        )
        for i in pack.items
    ]


class TestUnsetIsToday:
    def test_unset_resolves_to_no_override(self) -> None:
        assert _graph_seed_namespaces() is None
        assert _graph_seed_namespaces({}) is None

    def test_a_blank_env_value_is_unset(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "   ")
        assert _graph_seed_namespaces() is None

    def test_unset_builds_the_default_extractor(self, registry: StoreRegistry) -> None:
        extractor = _extractor(build_pack_builder(registry, surface="test"))
        assert extractor.namespaces == DEFAULT_SEED_NAMESPACES
        assert (
            extractor.namespaces
            == NamespaceSeedExtractor(registry.knowledge.graph_store).namespaces
        )

    def test_the_registry_default_is_the_extractor_default(self) -> None:
        spec = SETTINGS_REGISTRY[_SETTING]
        assert spec.default == ",".join(DEFAULT_SEED_NAMESPACES)
        assert spec.list_members == DEFAULT_SEED_NAMESPACES
        assert spec.env_var == GRAPH_SEED_NAMESPACES_ENV

    def test_unset_serves_what_the_pre_change_construction_serves(
        self, registry: StoreRegistry
    ) -> None:
        """The equality test: unset against the extractor built as ``main``
        builds it (``NamespaceSeedExtractor(store)``, no roster argument).

        Same registry, same intent, two builders; the only permitted
        difference is the additive ``graph_seed_namespace`` key. The pack
        event carries no roster stamp and the axes block no roster key.
        """
        _seed_graph(registry)
        intent = "deploy the ledgerly change"
        unset = build_pack_builder(registry, surface="test")
        reference = build_pack_builder(registry, surface="test")
        graph = next(s for s in reference._strategies if isinstance(s, GraphSearch))
        graph._seed_extractor = NamespaceSeedExtractor(registry.knowledge.graph_store)

        a = unset.build(intent, clearance="restricted")
        b = reference.build(intent, clearance="restricted")

        assert _served(a) == _served(b)
        assert any((i.metadata or {}).get(GRAPH_SEED_NAMESPACE_KEY) for i in a.items), (
            "the comparison is vacuous without a seeded graph item"
        )
        assert "graph_seed_namespaces" not in _assembled(registry, a.pack_id)
        assert "graph_seed_namespaces" not in _axes(unset, a.retrieval_report)

    def test_the_full_list_in_any_spelling_equals_unset(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_graph(registry)
        intent = "deploy the ledgerly change"
        a = build_pack_builder(registry, surface="test").build(
            intent, clearance="restricted"
        )
        monkeypatch.setenv(
            GRAPH_SEED_NAMESPACES_ENV, " Tool,agent , ARTIFACT,team,domain,tool"
        )
        builder = build_pack_builder(registry, surface="test")
        assert _extractor(builder).namespaces == DEFAULT_SEED_NAMESPACES
        b = builder.build(intent, clearance="restricted")

        assert [
            (i.item_id, (i.metadata or {}).get(GRAPH_SEED_NAMESPACE_KEY))
            for i in a.items
        ] == [
            (i.item_id, (i.metadata or {}).get(GRAPH_SEED_NAMESPACE_KEY))
            for i in b.items
        ]
        assert "graph_seed_namespaces" not in _assembled(registry, b.pack_id)
        assert builder.graph_seed_namespaces is None


class TestRestrictedRoster:
    def test_without_tool_a_verbs_only_intent_is_unseeded(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_graph(registry)
        intent = "deploy it again"

        default = build_pack_builder(registry, surface="test")
        seeded = default.build(intent, clearance="restricted")
        assert {
            i.metadata[GRAPH_SEED_NAMESPACE_KEY]
            for i in seeded.items
            if GRAPH_SEED_NAMESPACE_KEY in (i.metadata or {})
        } == {"tool"}

        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, _NO_TOOL)
        builder = build_pack_builder(registry, surface="test")
        assert "tool:deploy" not in _extractor(builder).extract(intent)
        pack = builder.build(intent, clearance="restricted")

        assert not [i for i in pack.items if "graph_selection" in (i.metadata or {})]
        axes = _axes(builder, pack.retrieval_report)
        assert axes["graph"] == GRAPH_AXIS_UNSEEDED_FALLBACK_OFF
        expected = ["domain", "team", "artifact", "agent"]
        assert axes["graph_seed_namespaces"] == expected
        assert _assembled(registry, pack.pack_id)["graph_seed_namespaces"] == expected

    def test_a_settings_only_roster_applies(self, registry: StoreRegistry) -> None:
        assert registry.stores_dir is not None
        SettingsStore(registry.stores_dir / "settings.json").set(_SETTING, "domain")
        builder = build_pack_builder(registry, surface="test")
        assert _extractor(builder).namespaces == ("domain",)
        assert builder.graph_seed_namespaces == ["domain"]

    def test_env_beats_settings(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        assert registry.stores_dir is not None
        SettingsStore(registry.stores_dir / "settings.json").set(_SETTING, "domain")
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "tool")
        assert _extractor(build_pack_builder(registry, surface="test")).namespaces == (
            "tool",
        )

    def test_the_seeding_kill_switch_still_wins(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEEDING_ENV, "off")
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain")
        builder = build_pack_builder(registry, surface="test")
        graph = next(s for s in builder._strategies if isinstance(s, GraphSearch))
        assert graph._seed_extractor is None


class _AliasStore:
    """Graph stand-in: one live node, bound by alias to a name."""

    def __init__(self, node_id: str, name: str) -> None:
        self.node = {
            "node_id": node_id,
            "node_type": "concept",
            "properties": {"name": name},
        }
        self.name = name
        self.subgraph_calls: list[list[str]] = []

    def resolve_alias(
        self, source_system: str, raw_id: str, as_of: Any = None
    ) -> dict[str, Any] | None:
        assert source_system == NAME_ALIAS_SOURCE_SYSTEM
        return {"entity_id": self.node["node_id"]} if raw_id == self.name else None

    def get_subgraph(
        self, seed_ids: list[str], depth: int = 2, edge_types: Any = None
    ) -> dict[str, Any]:
        self.subgraph_calls.append(list(seed_ids))
        return {
            "nodes": [self.node] if self.node["node_id"] in seed_ids else [],
            "edges": [],
        }


class TestAliasesAreNotANamespace:
    @pytest.mark.parametrize(
        "roster", [("domain",), ("tool",), DEFAULT_SEED_NAMESPACES]
    )
    def test_alias_seeding_resolves_under_any_roster(
        self, roster: tuple[str, ...]
    ) -> None:
        """A restricted list removes namespace guesses only; the alias probe
        still runs for every key and its binding still seeds."""
        store = _AliasStore("01ZZZZZZZZZZZZZZZZZZZZZZZZ", "ledgerly")
        extractor = NamespaceSeedExtractor(store, namespaces=roster)
        assert extractor.extract_with_paths("ledgerly") == [
            ("01ZZZZZZZZZZZZZZZZZZZZZZZZ", SEED_PATH_ALIAS)
        ]
        # The namespace guesses probed are exactly the roster's.
        assert store.subgraph_calls[-1][1:] == [f"{ns}:ledgerly" for ns in roster]

    def test_an_alias_bound_id_records_alias_even_when_a_namespace_reached_it_first(
        self,
    ) -> None:
        """``ledgerly`` reaches ``domain:ledgerly`` as a namespace guess before
        ``zeta`` reaches it through its alias binding; the binding check is
        what admits it, so the record is ``alias``."""
        store = _AliasStore("domain:ledgerly", "zeta")
        assert NamespaceSeedExtractor(store).extract_with_paths("ledgerly zeta") == [
            ("domain:ledgerly", SEED_PATH_ALIAS)
        ]


class TestAxesAreWithheldFromPublicOnlyCallers:
    def test_neither_key_reaches_a_public_only_caller(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain")
        narrowed = build_pack_builder(registry, surface="test")
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "bogus")
        invalid = build_pack_builder(registry, surface="test")
        for builder, key in (
            (narrowed, "graph_seed_namespaces"),
            (invalid, "graph_seed_namespaces_state"),
        ):
            private = describe_axes(builder, ["graph"], embedder_configured=False)
            public = describe_axes(
                builder, ["graph"], embedder_configured=False, public_only=True
            )
            assert key in private
            assert key not in public


class TestRejection:
    """Loud where the value is written; at pack build, default plus a marker.

    A retrieval-tuning knob must not be able to take retrieval down, and the
    default list is the shipped behaviour, so a pack build falls back to it.
    The fallback is reported on every pack and in one warning per value.
    """

    @pytest.mark.parametrize("value", ["domain,bogus", "tools", ",", " , ,"])
    def test_a_bad_env_value_builds_with_the_default_and_marks_it(
        self,
        registry: StoreRegistry,
        monkeypatch: pytest.MonkeyPatch,
        value: str,
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, value)
        builder = build_pack_builder(registry, surface="test")
        assert _extractor(builder).namespaces == DEFAULT_SEED_NAMESPACES
        assert builder.graph_seed_namespaces is None
        assert builder.graph_seed_namespaces_state == GRAPH_SEED_NAMESPACES_INVALID

    @pytest.mark.parametrize("value", ["bogus", ",", 3, True])
    def test_a_bad_settings_value_builds_with_the_default_and_marks_it(
        self, registry: StoreRegistry, value: Any
    ) -> None:
        assert registry.stores_dir is not None
        SettingsStore(registry.stores_dir / "settings.json").set(_SETTING, value)
        builder = build_pack_builder(registry, surface="test")
        assert _extractor(builder).namespaces == DEFAULT_SEED_NAMESPACES
        assert builder.graph_seed_namespaces_state == GRAPH_SEED_NAMESPACES_INVALID

    def test_the_strict_reader_still_raises_without_echoing_the_value(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,bogus")
        with pytest.raises(ConfigError) as info:
            _graph_seed_namespaces()
        assert "bogus" not in str(info.value)

    def test_a_bad_value_pack_is_seeded_with_the_default_and_carries_the_marker(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The gate's cross-check: the pack builds, seeds through the default
        list (``tool`` included), and says so on the axes and the event."""
        _seed_graph(registry)
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,bogus")
        builder = build_pack_builder(registry, surface="test")
        pack = builder.build("deploy the ledgerly change", clearance="restricted")

        paths = {
            i.metadata[GRAPH_SEED_NAMESPACE_KEY]
            for i in pack.items
            if GRAPH_SEED_NAMESPACE_KEY in (i.metadata or {})
        }
        assert "tool" in paths
        axes = _axes(builder, pack.retrieval_report)
        assert axes["graph_seed_namespaces_state"] == GRAPH_SEED_NAMESPACES_INVALID
        assert "graph_seed_namespaces" not in axes
        row = _assembled(registry, pack.pack_id)
        assert row["graph_seed_namespaces_state"] == GRAPH_SEED_NAMESPACES_INVALID
        assert "graph_seed_namespaces" not in row

    def test_the_sectioned_event_carries_the_marker_too(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_graph(registry)
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, ",")
        pack = build_pack_builder(registry, surface="test").build_sectioned(
            "deploy the ledgerly change",
            sections=[SectionRequest(name="a"), SectionRequest(name="b")],
            clearance="restricted",
        )
        row = _assembled(registry, pack.pack_id)
        assert row["graph_seed_namespaces_state"] == GRAPH_SEED_NAMESPACES_INVALID

    def test_one_warning_per_distinct_value_and_never_the_value(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(
            "trellis.retrieve.builder_factory._WARNED_SEED_NAMESPACE_VALUES", set()
        )
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,firstbadword")
        with capture_logs() as logs:
            build_pack_builder(registry, surface="test")
            build_pack_builder(registry, surface="test")
            monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain,secondbadword")
            build_pack_builder(registry, surface="test")
        warned = [
            e
            for e in logs
            if e["event"] == "graph_seed_namespaces_invalid_fallback_default"
        ]
        assert len(warned) == 2
        assert all(e["log_level"] == "warning" for e in warned)
        assert "badword" not in repr(logs)

    def test_a_good_value_carries_no_marker(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "domain")
        builder = build_pack_builder(registry, surface="test")
        assert builder.graph_seed_namespaces_state is None

    def test_with_seeding_off_the_list_is_not_read(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Decision: seeding off means no extractor, so the list has nothing
        to govern; it is not parsed, cannot warn and cannot mark a pack."""

        def _must_not_run(*_: Any, **__: Any) -> Any:
            msg = "the roster was read with seeding off"
            raise AssertionError(msg)

        monkeypatch.setattr(
            "trellis.retrieve.builder_factory._graph_seed_namespaces", _must_not_run
        )
        monkeypatch.setenv(GRAPH_SEEDING_ENV, "off")
        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "bogus")
        builder = build_pack_builder(registry, surface="test")
        assert builder.graph_seed_namespaces_state is None
        graph = next(s for s in builder._strategies if isinstance(s, GraphSearch))
        assert graph._seed_extractor is None

    @pytest.mark.parametrize("value", ["bogus", "domain,bogus", ",", ""])
    def test_validate_value_refuses_it(self, value: str) -> None:
        with pytest.raises(ValueError, match=_SETTING):
            validate_value(SETTINGS_REGISTRY[_SETTING], value)

    def test_validate_value_normalises_a_good_value(self) -> None:
        assert (
            validate_value(SETTINGS_REGISTRY[_SETTING], "Tool, domain") == "domain,tool"
        )

    def test_parse_member_list_is_canonical_order_and_deduped(self) -> None:
        assert parse_member_list("x", "tool,domain,tool", DEFAULT_SEED_NAMESPACES) == (
            "domain",
            "tool",
        )


def _n(node_id: str) -> dict[str, Any]:
    return {"node_id": node_id}


def _e(source: str, target: str) -> dict[str, Any]:
    return {"source_id": source, "target_id": target}


_PATHS: dict[str, str] = {"A": "domain", "B": "tool"}


class TestTieBreak:
    """The rule ``GRAPH_SEED_NAMESPACE_KEY`` documents, pinned."""

    def test_a_seed_records_its_own_path(self) -> None:
        got = _seed_path_by_node(
            [_n("A"), _n("B")], edges=[], seeds=["A", "B"], seed_paths=_PATHS
        )
        assert got == {"A": "domain", "B": "tool"}

    def test_the_nearest_seed_wins(self) -> None:
        # A - x - y - B: y is one hop from B and two from A.
        nodes = [_n("A"), _n("x"), _n("y"), _n("B")]
        edges = [_e("A", "x"), _e("x", "y"), _e("y", "B")]
        got = _seed_path_by_node(
            nodes, edges=edges, seeds=["A", "B"], seed_paths=_PATHS
        )
        assert got["x"] == "domain"
        assert got["y"] == "tool"

    @pytest.mark.parametrize(
        ("seeds", "expected"), [(["A", "B"], "domain"), (["B", "A"], "tool")]
    )
    def test_a_tie_goes_to_the_earlier_seed(
        self, seeds: list[str], expected: str
    ) -> None:
        nodes = [_n("A"), _n("B"), _n("m")]
        edges = [_e("A", "m"), _e("m", "B")]
        got = _seed_path_by_node(nodes, edges=edges, seeds=seeds, seed_paths=_PATHS)
        assert got["m"] == expected

    def test_edges_are_read_undirected(self) -> None:
        got = _seed_path_by_node(
            [_n("A"), _n("x")],
            edges=[_e("x", "A")],
            seeds=["A"],
            seed_paths=_PATHS,
        )
        assert got["x"] == "domain"

    def test_an_unconnected_node_is_left_out(self) -> None:
        got = _seed_path_by_node(
            [_n("A"), _n("loose")], edges=[], seeds=["A"], seed_paths=_PATHS
        )
        assert "loose" not in got

    def test_a_caller_named_seed_beats_the_same_id_derived(
        self, registry: StoreRegistry
    ) -> None:
        _seed_graph(registry)
        store = registry.knowledge.graph_store
        graph = GraphSearch(store, seed_extractor=NamespaceSeedExtractor(store))
        seeds, caller, paths = graph._resolve_seeds(
            "ledgerly deploy",
            {GRAPH_CALLER_SEED_IDS_KEY: ["domain:ledgerly"]},
        )
        assert seeds[0] == "domain:ledgerly"
        assert caller == ["domain:ledgerly"]
        assert paths == {"domain:ledgerly": SEED_PATH_CALLER, "tool:deploy": "tool"}

    def test_explicit_seed_ids_record_their_own_path(
        self, registry: StoreRegistry
    ) -> None:
        store = registry.knowledge.graph_store
        graph = GraphSearch(store, seed_extractor=NamespaceSeedExtractor(store))
        _, _, paths = graph._resolve_seeds("ledgerly", {"seed_ids": ["x", 3]})
        assert paths == {"x": SEED_PATH_SEED_IDS}

    def test_a_seed_from_a_foreign_extractor_records_unattributed(
        self, registry: StoreRegistry
    ) -> None:
        """An extractor that reports no path cannot have one invented for it."""
        _seed_graph(registry)

        class _Fixed:
            def extract(self, intent: str) -> list[str]:
                return ["domain:ledgerly"]

        items = GraphSearch(
            registry.knowledge.graph_store, seed_extractor=_Fixed()
        ).search("anything")
        recorded = {i.item_id: i.metadata.get(GRAPH_SEED_NAMESPACE_KEY) for i in items}
        assert recorded.get("act:ledger-1") == SEED_PATH_UNATTRIBUTED


class TestTheRecordReachesTheEvent:
    def test_flat_pack_rows_carry_the_path(self, registry: StoreRegistry) -> None:
        _seed_graph(registry)
        pack = build_pack_builder(registry, surface="test").build(
            "deploy the ledgerly change", clearance="restricted"
        )
        items = {
            i.item_id: i.metadata[GRAPH_SEED_NAMESPACE_KEY]
            for i in pack.items
            if GRAPH_SEED_NAMESPACE_KEY in (i.metadata or {})
        }
        assert items.get("act:ledger-1") == "domain"
        assert items.get("act:deploy-1") == "tool"

        rows = {
            r["item_id"]: r.get(GRAPH_SEED_NAMESPACE_KEY)
            for r in _assembled(registry, pack.pack_id)["injected_items"]
        }
        for item_id, path in items.items():
            assert rows[item_id] == path

    def test_sectioned_pack_rows_carry_the_path(self, registry: StoreRegistry) -> None:
        _seed_graph(registry)
        pack = build_pack_builder(registry, surface="test").build_sectioned(
            "deploy the ledgerly change",
            sections=[SectionRequest(name="a"), SectionRequest(name="b")],
            clearance="restricted",
        )
        rows = [
            r
            for r in _assembled(registry, pack.pack_id)["injected_items"]
            if r.get("strategy_source") == "graph"
        ]
        assert rows
        assert {r.get(GRAPH_SEED_NAMESPACE_KEY) for r in rows} <= {"domain", "tool"}
        assert {r.get(GRAPH_SEED_NAMESPACE_KEY) for r in rows} & {"domain", "tool"}

    def test_the_recency_window_records_no_path(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(GRAPH_RECENCY_FALLBACK_ENV, "1")
        _seed_graph(registry)
        pack = build_pack_builder(registry, surface="test").build(
            "zzzz qqqq", clearance="restricted"
        )
        graph = [i for i in pack.items if "graph_selection" in (i.metadata or {})]
        assert graph
        assert all(GRAPH_SEED_NAMESPACE_KEY not in i.metadata for i in graph)

    def test_a_forged_property_on_a_recency_item_reaches_no_record_or_bucket(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis.retrieve.pack_value import (
            GRAPH_SEED_NAMESPACE_UNSEEDED,
            graph_seed_namespace_bucket,
        )

        monkeypatch.setenv(GRAPH_RECENCY_FALLBACK_ENV, "1")
        registry.knowledge.graph_store.upsert_node(
            "act:forged",
            "activity",
            {
                "name": "something",
                "description": "y" * 60,
                GRAPH_SEED_NAMESPACE_KEY: "tool",
            },
        )
        pack = build_pack_builder(registry, surface="test").build(
            "zzzz qqqq", clearance="restricted"
        )
        item = next(i for i in pack.items if i.item_id == "act:forged")
        assert GRAPH_SEED_NAMESPACE_KEY not in item.metadata
        row = next(
            r
            for r in _assembled(registry, pack.pack_id)["injected_items"]
            if r["item_id"] == "act:forged"
        )
        assert GRAPH_SEED_NAMESPACE_KEY not in row
        assert graph_seed_namespace_bucket(row) == GRAPH_SEED_NAMESPACE_UNSEEDED
        # Even a row that somehow carried it buckets by its selection.
        forged = {**row, GRAPH_SEED_NAMESPACE_KEY: "tool"}
        assert graph_seed_namespace_bucket(forged) == GRAPH_SEED_NAMESPACE_UNSEEDED

    def test_a_non_graph_row_ignores_a_recorded_value(self) -> None:
        from trellis.retrieve.pack_value import (
            GRAPH_SELECTION_NOT_GRAPH,
            graph_seed_namespace_bucket,
        )

        row = {
            "item_id": "d",
            "strategy_source": "semantic",
            GRAPH_SEED_NAMESPACE_KEY: "tool",
        }
        assert graph_seed_namespace_bucket(row) == GRAPH_SELECTION_NOT_GRAPH

    def test_a_stored_property_cannot_forge_the_record(
        self, registry: StoreRegistry
    ) -> None:
        _seed_graph(registry)
        registry.knowledge.graph_store.upsert_node(
            "act:ledger-1",
            "activity",
            {
                "name": "reconcile the ledgerly books",
                "description": "x" * 60,
                GRAPH_SEED_NAMESPACE_KEY: "forged",
            },
        )
        pack = build_pack_builder(registry, surface="test").build(
            "ledgerly", clearance="restricted"
        )
        item = next(i for i in pack.items if i.item_id == "act:ledger-1")
        assert item.metadata[GRAPH_SEED_NAMESPACE_KEY] == "domain"


class TestSettingsRouteReportsIt:
    """``GET /settings`` and ``admin settings`` resolve through the real reader."""

    def test_unset_reports_the_default(self) -> None:
        from trellis_api.routes.settings import _effective_values

        effective, errors = _effective_values({})
        assert effective[_SETTING] == ",".join(DEFAULT_SEED_NAMESPACES)
        assert _SETTING not in errors

    def test_env_beats_settings_and_is_normalised(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from trellis_api.routes.settings import _effective_values

        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, "Tool, domain")
        effective, _ = _effective_values({_SETTING: "team"})
        assert effective[_SETTING] == "domain,tool"

    @pytest.mark.parametrize(
        ("env", "stored"), [("domain,bogusword", None), ("", "bogusword"), ("", 7)]
    )
    def test_a_bad_value_reports_the_default_the_packs_actually_use(
        self, monkeypatch: pytest.MonkeyPatch, env: str, stored: Any
    ) -> None:
        """The default *is* effective now: the pack build falls back to it."""
        from trellis_api.routes.settings import _effective_values

        monkeypatch.setenv(GRAPH_SEED_NAMESPACES_ENV, env)
        settings = {} if stored is None else {_SETTING: stored}
        effective, errors = _effective_values(settings)
        assert effective[_SETTING] == ",".join(DEFAULT_SEED_NAMESPACES)
        assert errors[_SETTING] == (
            "unusable value; packs are built with the default roster"
        )
        assert "bogusword" not in errors[_SETTING]
        assert _resolve_seed_namespaces(settings) == (
            None,
            GRAPH_SEED_NAMESPACES_INVALID,
        )
