"""Factory for the ``save_memory`` extraction pipeline.

Phase 2 Step 6 decision (see TODO.md): the memory path needs no
dedicated ``SaveMemoryExtractor`` class.  Composition of
:class:`AliasMatchExtractor` (deterministic) and :class:`LLMExtractor`
(LLM) inside a :class:`HybridJSONExtractor` covers the requirement:

* AliasMatch resolves explicit ``@mention`` tokens against existing
  entities — the win where most of the useful signal lives.
* The residue (un-matched text, with any unresolved mentions flagged)
  flows to the LLM stage using :data:`MEMORY_EXTRACTION_V1`, which is
  tuned for short natural-language observations and asks for entity
  mentions only (no edges — the hybrid wrapper handles the
  ``mentions`` edge via AliasMatch).

This module exists so callers get one obvious entry point, not so the
behavior diverges from the building blocks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from trellis.core.write_config import DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS
from trellis.extract.alias_match import AliasMatchExtractor, AliasResolver
from trellis.extract.hybrid import HybridJSONExtractor
from trellis.extract.llm import LLMExtractor
from trellis.extract.prompts.extraction import MEMORY_EXTRACTION_V1

if TYPE_CHECKING:
    from trellis.llm.protocol import LLMClient
    from trellis.stores.base.event_log import EventLog

#: Output-token cap for the one LLM call a memory gets, when the operator sets
#: none. 400 truncated a Claude reply on an entity-dense memory (a complete one
#: needed ~420), and a truncated reply writes no entity at all. The cap is a
#: ceiling, not a spend: a short memory's reply stays short. Production callers
#: pass :func:`~trellis.core.write_config.memory_extraction_completion_tokens`,
#: whose default this is.
MEMORY_EXTRACT_MAX_TOKENS = DEFAULT_MEMORY_EXTRACTION_COMPLETION_TOKENS


def build_save_memory_extractor(
    *,
    alias_resolver: AliasResolver,
    llm_client: LLMClient,
    model: str | None = None,
    max_tokens: int = MEMORY_EXTRACT_MAX_TOKENS,
    confidence_threshold: float = 0.7,
    name: str = "save_memory",
    version: str = "0.1.0",
    event_log: EventLog | None = None,
) -> HybridJSONExtractor:
    """Build the default extractor used by the ``save_memory`` MCP path.

    Returns a :class:`HybridJSONExtractor` that wraps:

    * ``AliasMatchExtractor`` as the deterministic stage.
    * ``LLMExtractor`` with :data:`MEMORY_EXTRACTION_V1` as the LLM
      residue stage.

    Both are tagged ``supported_sources=["save_memory"]`` so the
    dispatcher routes to this hybrid when called with
    ``source_hint="save_memory"``.

    Args:
        alias_resolver: Callable mapping mention strings to entity IDs.
            Injected by the MCP wiring layer (Step 7) so ``extract``
            stays decoupled from ``GraphStore``.
        llm_client: Any ``LLMClient`` implementation (e.g.
            :class:`~trellis.llm.providers.openai.OpenAIClient`).
        model: Optional model override for the LLM stage.  Leave
            ``None`` to use the provider's default — for memory
            extraction that's typically a cheaper, lower-latency model.
        max_tokens: Per-call LLM output cap.  Defaults to
            :data:`MEMORY_EXTRACT_MAX_TOKENS`.
        confidence_threshold: Passed through to the hybrid wrapper.
            Defaults to 0.7 — AliasMatch typically returns 1.0 when all
            mentions resolve, so the LLM only fires on partial or empty
            matches.
        name / version: Surfaced on the composite extractor's
            provenance.  The inner extractors carry their own
            names and versions.
        event_log: Where the LLM stage writes ``extraction.failed`` when a
            reply cannot be parsed or validated (#1424). ``None`` writes
            nothing, which leaves such a failure visible only in a log line;
            production call sites pass their registry's event log.
    """
    alias = AliasMatchExtractor(
        alias_resolver=alias_resolver,
        supported_sources=["save_memory"],
    )
    llm = LLMExtractor(
        name="llm_memory",
        llm_client=llm_client,
        prompt=MEMORY_EXTRACTION_V1,
        model=model,
        max_tokens=max_tokens,
        supported_sources=["save_memory"],
        event_log=event_log,
    )
    return HybridJSONExtractor(
        name=name,
        deterministic=alias,
        llm=llm,
        supported_sources=["save_memory"],
        confidence_threshold=confidence_threshold,
        version=version,
    )
