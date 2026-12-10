"""``correction_refusal(resuming_successor=...)`` excuses exactly one stamp."""

from __future__ import annotations

from pathlib import Path

import pytest

from trellis.feedback.corrections import correction_refusal
from trellis.schemas.classification import LIFECYCLE_KEY, Lifecycle
from trellis.stores.registry import StoreRegistry

TARGET = "doc-target"
T_TEXT = "the settle window on the tank rig is forty milliseconds"
X_TEXT = "the settle window on the replacement rig is twenty-five milliseconds"


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
    stores = tmp_path / "stores"
    stores.mkdir()
    reg = StoreRegistry(stores_dir=stores)
    stamp = Lifecycle(state="superseded", superseded_by="doc-x")
    reg.knowledge.document_store.put(
        TARGET, T_TEXT, {LIFECYCLE_KEY: stamp.model_dump(mode="json")}
    )
    return reg


def _refusal(reg: StoreRegistry, resuming_successor: str | None) -> str | None:
    refusal, _ = correction_refusal(
        reg,
        item_id=TARGET,
        corrected_content=X_TEXT,
        reason="rig replaced",
        clearance="restricted",
        resuming_successor=resuming_successor,
    )
    return None if refusal is None else refusal.reason


def test_another_resuming_successor_is_still_refused(registry: StoreRegistry) -> None:
    assert _refusal(registry, "doc-other") == "target_superseded"


def test_no_resuming_successor_is_refused(registry: StoreRegistry) -> None:
    assert _refusal(registry, None) == "target_superseded"


def test_the_stamping_successor_is_excused(registry: StoreRegistry) -> None:
    assert _refusal(registry, "doc-x") is None
