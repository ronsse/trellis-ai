"""``PACK_ASSEMBLED`` records how the caller's ``domain`` resolves, and only that.

The payload's ``domain`` stays exactly as sent; ``domain_resolution`` rides
beside it on flat and sectioned packs, ``None`` when the request named no
domain or the resolver failed. Nothing the pack serves changes.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

import trellis.ops.domain_resolution as resolution_mod
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
    domain_resolution_record,
)
from trellis.retrieve.builder_factory import build_pack_builder
from trellis.retrieve.excerpts import ContentFloorConfig
from trellis.retrieve.pack_builder import PackBuilder
from trellis.retrieve.strategies import SearchStrategy
from trellis.schemas.pack import PackItem, SectionRequest
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry
from trellis.stores.sqlite.event_log import SQLiteEventLog

_RECORD = {"raw": "Widget_App", "resolved": "widget-app", "how": "normalised"}


def _strategy() -> SearchStrategy:
    strategy = MagicMock(spec=SearchStrategy)
    strategy.name = "keyword"
    strategy.search.return_value = [
        PackItem(item_id="d1", item_type="document", excerpt="a body", metadata={})
    ]
    return strategy


def _builder(event_log: SQLiteEventLog, resolver: Any) -> PackBuilder:
    return PackBuilder(
        strategies=[_strategy()],
        event_log=event_log,
        content_floor=ContentFloorConfig(mode="off"),
        domain_resolver=resolver,
    )


def _payload(event_log: SQLiteEventLog) -> dict[str, Any]:
    [event] = event_log.get_events(event_type=EventType.PACK_ASSEMBLED, limit=5)
    return event.payload


@pytest.fixture
def event_log(tmp_path: Path) -> SQLiteEventLog:
    log = SQLiteEventLog(tmp_path / "events.db")
    yield log
    log.close()


def _sectioned(builder: PackBuilder, domain: str | None) -> Any:
    return builder.build_sectioned(
        "q",
        sections=[SectionRequest(name="all", max_items=5, max_tokens=2000)],
        domain=domain,
        clearance="restricted",
    )


@pytest.mark.parametrize("kind", ["flat", "sectioned"])
class TestPackRecord:
    def _build(self, builder: PackBuilder, kind: str, domain: str | None) -> Any:
        if kind == "flat":
            return builder.build("q", domain=domain, clearance="restricted")
        return _sectioned(builder, domain)

    def test_recorded_beside_the_domain_as_sent(
        self, event_log: SQLiteEventLog, kind: str
    ) -> None:
        self._build(_builder(event_log, lambda _d: dict(_RECORD)), kind, "Widget_App")
        payload = _payload(event_log)
        assert payload["domain"] == "Widget_App"
        assert payload[DOMAIN_RESOLUTION_KEY] == _RECORD

    def test_no_domain_records_none_and_never_calls_the_resolver(
        self, event_log: SQLiteEventLog, kind: str
    ) -> None:
        calls: list[str | None] = []
        self._build(_builder(event_log, calls.append), kind, None)
        payload = _payload(event_log)
        assert payload["domain"] is None
        assert payload[DOMAIN_RESOLUTION_KEY] is None
        assert calls == []

    def test_a_raising_resolver_records_none_and_serves_the_same(
        self, event_log: SQLiteEventLog, tmp_path: Path, kind: str
    ) -> None:
        def boom(_domain: str) -> dict[str, Any]:
            msg = "resolver exploded"
            raise RuntimeError(msg)

        served = self._build(_builder(event_log, boom), kind, "widget-app")
        other_log = SQLiteEventLog(tmp_path / "other.db")
        try:
            baseline = self._build(_builder(other_log, None), kind, "widget-app")
        finally:
            other_log.close()
        assert _payload(event_log)[DOMAIN_RESOLUTION_KEY] is None
        if kind == "flat":
            assert [i.item_id for i in served.items] == [
                i.item_id for i in baseline.items
            ]
        else:
            assert [i.item_id for i in served.sections[0].items] == [
                i.item_id for i in baseline.sections[0].items
            ]

    def test_no_resolver_records_none(
        self, event_log: SQLiteEventLog, kind: str
    ) -> None:
        self._build(_builder(event_log, None), kind, "widget-app")
        assert _payload(event_log)[DOMAIN_RESOLUTION_KEY] is None


class TestRegistryRecord:
    @pytest.fixture
    def registry(self, tmp_path: Path) -> StoreRegistry:
        clear_domain_vocabulary_cache()
        reg = StoreRegistry(
            stores_dir=tmp_path / "stores",
            classify_config={"domain_aliases": {"widgetz": "widget-app"}},
        )
        yield reg
        reg.close()
        clear_domain_vocabulary_cache()

    def test_resolves_through_the_shared_vocabulary(
        self, registry: StoreRegistry
    ) -> None:
        assert domain_resolution_record(registry, "Widgetz") == {
            "raw": "Widgetz",
            "resolved": "widget-app",
            "how": "alias",
        }

    def test_none_for_no_domain(self, registry: StoreRegistry) -> None:
        assert domain_resolution_record(registry, None) is None

    def test_none_when_the_vocabulary_read_raises(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "vocabulary exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(resolution_mod, "read_domain_vocabulary", boom)
        assert domain_resolution_record(registry, "widget-app") is None

    def test_the_factory_wires_it_onto_every_pack(
        self, registry: StoreRegistry
    ) -> None:
        builder = build_pack_builder(registry, surface="test")
        builder.build("anything", domain="widgetz", clearance="restricted")
        [event] = registry.operational.event_log.get_events(
            event_type=EventType.PACK_ASSEMBLED, limit=5
        )
        assert event.payload["domain"] == "widgetz"
        assert event.payload[DOMAIN_RESOLUTION_KEY] == {
            "raw": "widgetz",
            "resolved": "widget-app",
            "how": "alias",
        }
