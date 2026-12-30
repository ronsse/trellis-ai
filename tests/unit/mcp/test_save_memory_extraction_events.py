"""#1424: an unparseable extraction reply on ``save_memory`` leaves a record.

Before #1424 the extractor ``build_save_memory_extractor`` built had no event
log, so a reply that failed to parse raised, the hook swallowed it, and the
save reported success with nothing in the graph and nothing in the log. These
tests pin the event on the MCP path, and that writing it can never fail the
save it reports on.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest

import trellis.mcp.wiring as wiring_mod
from tests.unit.mcp.conftest import unwrap_tool
from trellis.extract.telemetry import reset_extraction_failure_state
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.mcp.server import save_memory as _save_memory
from trellis.stores.base.event_log import EventType
from trellis.stores.registry import StoreRegistry

save_memory = unwrap_tool(_save_memory)

#: A reply cut off mid-object, the shape a too-small token cap produces.
_TRUNCATED = '{"entities": [{"entity_id": null, "entity_type": "Device", "na'


class _TruncatingLLM:
    async def generate(self, **kwargs: Any) -> LLMResponse:
        return LLMResponse(
            content=_TRUNCATED,
            model="fake-model",
            usage=TokenUsage(prompt_tokens=1, completion_tokens=1, total_tokens=2),
        )


def _reset() -> None:
    wiring_mod._memory_extractor = None
    wiring_mod._memory_extractor_attempted = False
    wiring_mod._memory_extractor_retry_at = None
    wiring_mod._memory_extractor_reported = None
    wiring_mod._memory_extractor_reported_at = 0.0
    reset_extraction_failure_state()


@pytest.fixture(autouse=True)
def _extraction_on(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    _reset()
    monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
    monkeypatch.setenv("EXTRACTION_FAILURE_NO_SAMPLE", "1")
    monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _TruncatingLLM)
    yield
    _reset()


def _failures(registry: StoreRegistry) -> list[Any]:
    return registry.operational.event_log.get_events(
        event_type=EventType.EXTRACTION_FAILED
    )


def test_unparseable_reply_writes_extraction_failed(
    temp_registry: StoreRegistry,
) -> None:
    result = save_memory("Swapped the battery on the hallway sensor.")

    # Extraction is advisory: the save itself still succeeds.
    assert result.startswith("Memory saved:")
    doc_id = result.split("Memory saved:")[1].strip()
    assert temp_registry.knowledge.document_store.get(doc_id) is not None

    (event,) = _failures(temp_registry)
    payload = event.payload
    assert payload["failure_kind"] == "parse_error"
    assert payload["source_hint"] == "save_memory"
    assert payload["extractor_tier"] == "llm"
    # The document id lets a reader find the memory that lost its entities.
    assert payload["document_id"] == doc_id
    # Ids and digests only: no memory text rides on the event.
    assert "hallway" not in repr(payload)


def test_a_raising_event_log_never_fails_the_save(
    temp_registry: StoreRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The emit is advisory; one escaped exception would fail every save."""
    event_log = temp_registry.operational.event_log
    real_emit = event_log.emit

    def _emit(event_type: Any, *args: Any, **kwargs: Any) -> Any:
        if event_type == EventType.EXTRACTION_FAILED:
            msg = "event log down"
            raise RuntimeError(msg)
        return real_emit(event_type, *args, **kwargs)

    monkeypatch.setattr(event_log, "emit", _emit)

    result = save_memory("Swapped the battery on the porch sensor.")

    assert result.startswith("Memory saved:")
    assert _failures(temp_registry) == []


class _RaisingLLM:
    """A client whose call raises, as a timeout or a 5xx does (#1439)."""

    async def generate(self, **kwargs: Any) -> LLMResponse:
        msg = "upstream said: Zorvath Quellmire"
        raise TimeoutError(msg)


def test_a_raised_call_writes_a_model_error_row(
    temp_registry: StoreRegistry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """#1439: the call raising used to leave no row at all."""
    monkeypatch.setattr(wiring_mod, "_build_llm_client_from_env", _RaisingLLM)

    result = save_memory("Swapped the filter on the cellar pump.")

    assert result.startswith("Memory saved:")
    doc_id = result.split("Memory saved:")[1].strip()
    (event,) = _failures(temp_registry)
    payload = event.payload
    assert payload["failure_kind"] == "model_error"
    assert payload["source_hint"] == "save_memory"
    assert payload["document_id"] == doc_id
    assert payload["error_class"] == "TimeoutError"
    # Neither the memory's text nor the error's message rides on the event.
    assert "cellar" not in repr(payload)
    assert "Zorvath" not in repr(payload)
