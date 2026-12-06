"""Resolve a caller-supplied ``domain`` against the names a deployment knows.

``TraceContext.domain`` is free text, so one project can arrive under several
spellings (``Payments_Service``, ``payments-service``) or under an operator-
approved alias. :func:`resolve_domain` says which known name a raw value
corresponds to, and how it got there, without deciding anything for a reader.

Deterministic and conservative by design:

* It never merges two names on its own judgement. A value resolves only by an
  exact match, by a normalised spelling that is already known, or by an alias
  an operator approved (``classify.domain_aliases`` plus the applied
  ``domain_alias`` overlay rows, merged by
  :func:`trellis.classify.factory.effective_domain_aliases`).
* A string-similarity match, including a prefix or suffix relation such as
  ``ledger`` vs ``ledger-ai``, is only ever a *suggestion* on a name the
  resolver could not place.
* No embeddings, no network, no LLM: :mod:`difflib` and string operations.

Pure: the caller supplies the alias map and the known vocabulary. The write
path that reads them and records the result is
:mod:`trellis.ops.domain_resolution`.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

#: How a raw domain resolved. ``empty``: nothing but whitespace or
#: separators. ``exact``: the raw value is a known name as sent.
#: ``normalised``: its normalised spelling matches a known name. ``alias``:
#: the raw value exactly, or its normalised spelling, is an approved alias
#: key. ``new``: none of those;
#: ``resolved`` is the normalised spelling.
DomainResolutionHow = Literal["empty", "exact", "normalised", "alias", "new"]

#: Most suggestions returned for a ``new`` domain.
MAX_SUGGESTIONS = 3

#: Lowest :class:`difflib.SequenceMatcher` ratio that counts as close.
SUGGESTION_CUTOFF = 0.75

#: Shortest name a prefix/suffix relation may rest on. Below it the relation
#: is noise (``ai`` against ``ledger-ai``), so only the ratio can qualify it.
MIN_AFFIX_LENGTH = 3

_SEPARATOR_RUN = re.compile(r"[\s_\-]+")


def normalise_domain(raw: str) -> str:
    """Strip, casefold, and collapse whitespace/underscore/hyphen runs to ``-``.

    Separators at either end are dropped, so ``"_payments_"`` and
    ``"payments"`` share a form.
    """
    return _SEPARATOR_RUN.sub("-", raw.strip().casefold()).strip("-")


@dataclass(frozen=True)
class DomainResolution:
    """The outcome of :func:`resolve_domain`.

    ``resolved`` is ``None`` only when ``how == "empty"``. ``suggestions``
    holds at most :data:`MAX_SUGGESTIONS` existing names, nearest first, and
    is non-empty only when ``how == "new"``.
    """

    raw: str
    resolved: str | None
    how: DomainResolutionHow
    suggestions: tuple[str, ...] = field(default_factory=tuple)

    def to_record(self) -> dict[str, Any]:
        """The ``metadata["domain_resolution"]`` record: raw, resolved, how."""
        return {"raw": self.raw, "resolved": self.resolved, "how": self.how}


def _index_by_form(names: Iterable[str]) -> dict[str, str]:
    """Map each normalised form to one representative known name.

    When several known names share a form, the one already spelled in that
    form wins; otherwise the lexically smallest, so the choice is stable.
    """
    groups: dict[str, list[str]] = {}
    for name in names:
        form = normalise_domain(name)
        if form:
            groups.setdefault(form, []).append(name)
    return {
        form: form if form in members else min(members)
        for form, members in groups.items()
    }


def _alias_by_form(aliases: Mapping[str, str]) -> dict[str, str]:
    """Approved aliases keyed by normalised alias; ambiguous keys dropped.

    Two alias keys that normalise to one form but point at different
    canonicals would make the lookup a guess, so that form resolves through
    neither (it falls through to ``new``).
    """
    targets: dict[str, set[str]] = {}
    for alias, canonical in aliases.items():
        form = normalise_domain(str(alias))
        if form and canonical:
            targets.setdefault(form, set()).add(canonical)
    return {
        form: next(iter(canon)) for form, canon in targets.items() if len(canon) == 1
    }


def _is_affix(a: str, b: str) -> bool:
    """``a`` and ``b`` differ by one or more whole hyphen-separated parts at an end."""
    if a == b:
        return False
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    if len(short) < MIN_AFFIX_LENGTH:
        return False
    return long_.startswith(f"{short}-") or long_.endswith(f"-{short}")


def _suggest(form: str, by_form: Mapping[str, str]) -> tuple[str, ...]:
    """Up to :data:`MAX_SUGGESTIONS` known names close to ``form``, nearest first."""
    scored: list[tuple[float, str]] = []
    for known_form, name in by_form.items():
        score = difflib.SequenceMatcher(None, form, known_form).ratio()
        # A prefix/suffix relation (``ledger`` vs ``ledger-ai``) qualifies
        # below the cutoff when the shorter name is at least
        # MIN_AFFIX_LENGTH long; it still ranks by ratio.
        if score >= SUGGESTION_CUTOFF or _is_affix(form, known_form):
            scored.append((score, name))
    scored.sort(key=lambda pair: (-pair[0], pair[1]))
    return tuple(name for _, name in scored[:MAX_SUGGESTIONS])


def resolve_domain(
    raw: str | None,
    *,
    aliases: Mapping[str, str],
    known: Iterable[str],
) -> DomainResolution:
    """Resolve ``raw`` against ``known`` names and approved ``aliases``.

    Order: empty, then ``raw`` exactly in ``known``, then ``raw`` exactly an
    approved alias key, then its normalised form matching a known name's
    normalised form, then that normalised form as an approved alias, then
    ``new``. An exact alias hit wins over a normalised match, so an alias an
    operator approved is never shadowed by a stored spelling that differs
    only in case or separators. Suggestions are computed only on ``new``
    and never change ``resolved``.

    Args:
        raw: The caller-supplied domain, as sent.
        aliases: Approved ``alias -> canonical`` map.
        known: The deployment's existing domain names. Alias keys, and names
            sharing an alias key's normalised form, should not be in it: a
            name that is itself an approved alias is not a destination.
            Alias targets are the exception and stay, since a target is a
            destination whatever its spelling.
    """
    text = raw or ""
    form = normalise_domain(text)
    if not form:
        return DomainResolution(raw=text, resolved=None, how="empty")

    known_names = [name for name in known if isinstance(name, str) and name]
    if text in known_names:
        return DomainResolution(raw=text, resolved=text, how="exact")

    exact_alias = aliases.get(text)
    if exact_alias:
        return DomainResolution(raw=text, resolved=exact_alias, how="alias")

    by_form = _index_by_form(known_names)
    match = by_form.get(form)
    if match is not None:
        return DomainResolution(raw=text, resolved=match, how="normalised")

    canonical = _alias_by_form(aliases).get(form)
    if canonical is not None:
        return DomainResolution(raw=text, resolved=canonical, how="alias")

    return DomainResolution(
        raw=text, resolved=form, how="new", suggestions=_suggest(form, by_form)
    )
