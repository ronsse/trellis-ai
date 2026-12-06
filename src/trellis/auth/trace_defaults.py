"""Fill a key's default domain into a trace that left ``context.domain`` empty.

Write side only (decision-ledger D-6). A trace written over MCP
(``save_experience``, ``execute_mutation`` ``trace.ingest``) or REST
(``POST /traces``, a ``trace.ingest`` command in ``POST /commands/batch``)
with a key whose ``defaults.domain`` is set, and whose own ``context.domain``
is missing or blank, is stored with the key's domain. A domain the caller sent
always wins. No read surface calls this: a default fed
into a pack would narrow it through the domain scope gate (D-5). A filled trace
is still domain-tagged like any other (its embedded document carries the domain),
so reads scoped to another domain stop returning it.

The fill is recorded in the trace's free-form ``metadata`` as
``domain_source: "api_key_default"``, so an analysis can tell a declared domain
from a filled one. A trace the server does not fill is returned untouched,
whatever its metadata says, so a CLI or auth-off write is byte-for-byte what it
was; ``metadata`` is caller-writable, so ``domain_source`` is a record of the
fill, not proof of one. When the server fills, a caller's own differing
``domain_source`` is kept as ``domain_source_unverified`` (the
``<field>_unverified`` idiom of :mod:`trellis.extract.evidence`). A
``domain_source_unverified`` the caller already sent is left alone, and the
caller's ``domain_source`` then goes to the first free key of
``domain_source_unverified_2``, ``_3``, ..., so nothing the caller sent is lost.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import structlog

if TYPE_CHECKING:
    from trellis.schemas.trace import Trace
    from trellis.stores.base.api_key import ApiKeyDefaults

#: The trace metadata key recording where ``context.domain`` came from.
DOMAIN_SOURCE_KEY = "domain_source"
#: Where a caller's value of :data:`DOMAIN_SOURCE_KEY` goes when the server's
#: own reading takes the key.
DOMAIN_SOURCE_UNVERIFIED_KEY = "domain_source_unverified"
#: :data:`DOMAIN_SOURCE_KEY`'s value on a trace the server filled.
DOMAIN_SOURCE_API_KEY_DEFAULT = "api_key_default"

logger = structlog.get_logger(__name__)


def apply_key_default_domain(trace: Trace, defaults: ApiKeyDefaults | None) -> Trace:
    """``trace`` with the key's default domain filled in, when it applies.

    Returns ``trace`` itself (the same object) when it does not apply: no
    default, or a ``context.domain`` the caller set. A blank
    ``context.domain`` counts as omitted.

    Advisory, so wrapped whole: any failure returns ``trace`` unchanged with a
    warning rather than failing the write.
    """
    try:
        return _fill(trace, defaults)
    except Exception:  # advisory; never fail a write
        logger.warning("key_default_domain_fill_failed", exc_info=True)
        return trace


def _fill(trace: Trace, defaults: ApiKeyDefaults | None) -> Trace:
    default = defaults.domain if defaults is not None else None
    declared = trace.context.domain
    if not default or (declared and declared.strip()):
        return trace
    metadata = dict(trace.metadata)
    supplied = metadata.get(DOMAIN_SOURCE_KEY)
    if supplied is not None and supplied != DOMAIN_SOURCE_API_KEY_DEFAULT:
        metadata[_free_unverified_key(metadata)] = supplied
    metadata[DOMAIN_SOURCE_KEY] = DOMAIN_SOURCE_API_KEY_DEFAULT
    context = trace.context.model_copy(update={"domain": default})
    return trace.model_copy(update={"context": context, "metadata": metadata})


def _free_unverified_key(metadata: dict[str, object]) -> str:
    """The first of ``domain_source_unverified``, ``..._2``, ``..._3``, ... that
    *metadata* does not hold, so a caller's own value is never overwritten."""
    key = DOMAIN_SOURCE_UNVERIFIED_KEY
    n = 1
    while key in metadata:
        n += 1
        key = f"{DOMAIN_SOURCE_UNVERIFIED_KEY}_{n}"
    return key
