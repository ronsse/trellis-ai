"""``api_key.update``: set or clear a live key's defaults block, governed.

Runs through :func:`build_api_keys_executor`, the only executor that
registers the API-key handlers, so Stage 2 and the audit event are real.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from trellis.auth import SCOPE_READ, generate_api_key
from trellis.mutate import CommandStatus, build_api_keys_executor
from trellis.mutate.api_key_commands import build_mint_command, build_update_command
from trellis.mutate.commands import Command, Operation
from trellis.mutate.handlers import create_curate_handlers
from trellis.stores.base.api_key import ApiKeyDefaults
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry


@pytest.fixture
def registry(tmp_path: Path):  # type: ignore[no-untyped-def]
    reg = StoreRegistry(stores_dir=tmp_path / "stores")
    yield reg
    reg.close()


def _key(registry: StoreRegistry) -> str:
    _, record = generate_api_key("target", [SCOPE_READ])
    registry.operational.api_key_store.create(record)
    return record.key_id


def _updated_events(registry: StoreRegistry) -> list:
    return registry.operational.event_log.get_events(
        event_type=EventType.API_KEY_UPDATED, limit=10
    )


def test_set_then_clear_emits_one_event_each(registry: StoreRegistry) -> None:
    key_id = _key(registry)
    executor = build_api_keys_executor(registry)
    result = executor.execute(
        build_update_command(
            key_id,
            defaults=ApiKeyDefaults(domain="platform"),
            requested_by="cli:admin",
        )
    )
    assert result.status == CommandStatus.SUCCESS, result.message
    stored = registry.operational.api_key_store.get(key_id)
    assert stored is not None
    assert stored.defaults == ApiKeyDefaults(domain="platform")

    result = executor.execute(
        build_update_command(key_id, defaults=None, requested_by="cli:admin")
    )
    assert result.status == CommandStatus.SUCCESS, result.message
    stored = registry.operational.api_key_store.get(key_id)
    assert stored is not None
    assert stored.defaults is None

    events = sorted(_updated_events(registry), key=lambda e: e.occurred_at)
    assert [e.payload["defaults"] for e in events] == [{"domain": "platform"}, None]
    for event in events:
        assert event.entity_id == key_id
        assert event.payload["changed"] == ["defaults"]
        assert event.payload["updated_by"] == "cli:admin"
        assert "secret_hash" not in event.payload


@pytest.mark.parametrize(
    ("revoke", "says"), [(False, "unknown key id"), (True, "it is revoked")]
)
def test_unknown_or_revoked_key_is_refused(
    registry: StoreRegistry, revoke: bool, says: str
) -> None:
    if revoke:
        key_id = _key(registry)
        registry.operational.api_key_store.revoke(key_id)
    else:
        key_id = "000000000000"
    result = build_api_keys_executor(registry).execute(
        build_update_command(
            key_id, defaults=ApiKeyDefaults(domain="x"), requested_by="cli:admin"
        )
    )
    assert result.status == CommandStatus.REJECTED
    assert says in result.message
    assert _updated_events(registry) == []


def test_a_hand_built_command_cannot_store_a_refused_value(
    registry: StoreRegistry,
) -> None:
    key_id = _key(registry)
    result = build_api_keys_executor(registry).execute(
        build_update_command(
            key_id,
            defaults=ApiKeyDefaults(domain="bad\nvalue"),
            requested_by="cli:admin",
        )
    )
    assert result.status == CommandStatus.REJECTED
    stored = registry.operational.api_key_store.get(key_id)
    assert stored is not None
    assert stored.defaults is None


def test_a_command_without_defaults_is_refused(registry: StoreRegistry) -> None:
    key_id = _key(registry)
    result = build_api_keys_executor(registry).execute(
        Command(
            operation=Operation.API_KEY_UPDATE,
            args={"key_id": key_id},
            target_id=key_id,
            target_type="api_key",
            requested_by="cli:admin",
        )
    )
    assert result.status == CommandStatus.REJECTED


def test_a_mint_with_a_refused_default_stores_nothing(
    registry: StoreRegistry,
) -> None:
    _, record, command = build_mint_command(
        "k",
        "read",
        requested_by="cli:admin",
        defaults=ApiKeyDefaults(domain="bad\x1bvalue"),
    )
    result = build_api_keys_executor(registry).execute(command)
    assert result.status == CommandStatus.REJECTED
    assert registry.operational.api_key_store.get(record.key_id) is None


def test_the_curate_executor_cannot_update_a_key(registry: StoreRegistry) -> None:
    assert Operation.API_KEY_UPDATE not in create_curate_handlers(registry)
