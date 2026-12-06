"""Record how a trace's ``context.domain`` resolves, at the write boundary.

Recording only. :func:`stamp_domain_resolution` adds
``metadata["domain_resolution"] = {"raw", "resolved", "how"}`` to a trace
before it is ingested and changes nothing else: ``context.domain`` is stored
exactly as the caller sent it, and no reader looks at the record. Whether
readers ever switch to ``resolved`` is a later decision.

The vocabulary a domain resolves against is the union of

* approved alias targets (``classify.domain_aliases`` plus the applied
  ``domain_alias`` overlay rows, via
  :meth:`~trellis.stores.registry.StoreRegistry.domain_alias_map`),
* the domain names the keyword classifier owns
  (:meth:`~trellis.stores.registry.StoreRegistry.domain_keyword_map`: built-in
  defaults, ``classify.domain_keywords`` and the overlay), and
* the distinct ``context.domain`` values already stored
  (:meth:`~trellis.stores.base.trace.TraceStore.count_by_domain`, one
  ``GROUP BY`` on an indexed column),

minus the approved alias keys, which are by definition not destinations. It
is cached per registry for :data:`VOCABULARY_TTL_SECONDS`, so a burst of
writes reads the stores once.

Advisory throughout: the whole step is wrapped, registry reads included,
because an escaped exception would fail a write the resolver has no stake
in (the ``resolve_stamp_staleness`` rule in :mod:`trellis.core.version`).
"""

from __future__ import annotations

import threading
import time
import weakref
from dataclasses import dataclass
from typing import TYPE_CHECKING

import structlog

from trellis.classify.domain_resolution import (
    DomainResolution,
    normalise_domain,
    resolve_domain,
)

if TYPE_CHECKING:
    from trellis.schemas.trace import Trace
    from trellis.stores.registry import StoreRegistry

logger = structlog.get_logger(__name__)

#: The trace metadata key the resolution is recorded under.
DOMAIN_RESOLUTION_KEY = "domain_resolution"

#: How long one registry's vocabulary is reused before it is read again.
VOCABULARY_TTL_SECONDS = 60.0


@dataclass(frozen=True)
class DomainVocabulary:
    """What a domain resolves against: approved aliases and known names."""

    aliases: dict[str, str]
    known: frozenset[str]


_cache: weakref.WeakKeyDictionary[StoreRegistry, tuple[float, DomainVocabulary]] = (
    weakref.WeakKeyDictionary()
)
_cache_lock = threading.Lock()


def clear_domain_vocabulary_cache() -> None:
    """Forget every cached vocabulary (test-facing)."""
    with _cache_lock:
        _cache.clear()


def read_domain_vocabulary(registry: StoreRegistry) -> DomainVocabulary:
    """Read the vocabulary from ``registry``'s stores and config, uncached."""
    aliases = registry.domain_alias_map()
    known = (
        set(aliases.values())
        | set(registry.domain_keyword_map())
        | set(registry.operational.trace_store.count_by_domain())
    )
    # A stored spelling of an alias key (``ledger`` for the key ``Ledger``)
    # is the alias, not a destination; left in, its normalised match would
    # shadow the alias. An alias target stays even when it shares a key's
    # form: it is a destination by definition, and dropping it would turn an
    # exact hit on the target into an alias hop (or a hop elsewhere).
    targets = set(aliases.values())
    alias_forms = {normalise_domain(str(key)) for key in aliases}
    known = {
        name
        for name in known
        if name in targets or normalise_domain(name) not in alias_forms
    }
    return DomainVocabulary(aliases=dict(aliases), known=frozenset(known))


def domain_vocabulary(registry: StoreRegistry) -> DomainVocabulary:
    """The vocabulary for ``registry``, read at most once per TTL."""
    now = time.monotonic()
    with _cache_lock:
        cached = _cache.get(registry)
        if cached is not None and cached[0] > now:
            return cached[1]
    vocabulary = read_domain_vocabulary(registry)
    with _cache_lock:
        _cache[registry] = (now + VOCABULARY_TTL_SECONDS, vocabulary)
    return vocabulary


def stamp_domain_resolution(
    registry: StoreRegistry, trace: Trace
) -> tuple[Trace, DomainResolution | None]:
    """Return ``trace`` with its domain resolution recorded in metadata.

    Skipped, returning ``(trace, None)`` unchanged, when ``context.domain``
    is absent, when the caller already supplied
    ``metadata["domain_resolution"]`` (never overwritten), or when anything
    in resolving fails. ``context.domain`` is never touched.
    """
    try:
        domain = trace.context.domain
        if domain is None or DOMAIN_RESOLUTION_KEY in trace.metadata:
            return trace, None
        vocabulary = domain_vocabulary(registry)
        resolution = resolve_domain(
            domain, aliases=vocabulary.aliases, known=vocabulary.known
        )
        metadata = {**trace.metadata, DOMAIN_RESOLUTION_KEY: resolution.to_record()}
        return trace.model_copy(update={"metadata": metadata}), resolution
    except Exception:  # advisory; never fail a write
        logger.warning("domain_resolution.stamp_failed", exc_info=True)
        return trace, None


def describe_new_domain(resolution: DomainResolution | None) -> str | None:
    """One advisory line for a ``new`` domain with suggestions, else ``None``."""
    if resolution is None or resolution.how != "new" or not resolution.suggestions:
        return None
    return (
        f'domain "{resolution.raw}" is new here; existing names close to it: '
        f"{', '.join(resolution.suggestions)}. "
        "If one is the same project, use it next time."
    )
