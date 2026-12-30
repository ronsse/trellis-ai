"""Agent-facing doc examples give ``domain`` a project or system name (#1344).

The decision ledger defines ``domain`` as the project or system the work
belongs to, never a kind of work, and a read scoped with ``domain=`` drops
items tagged with another domain. An example that writes ``backend`` teaches
agents to tag by kind of work, which then scopes their own reads to nothing
useful. This pins the pages agents are pointed at against the kind-of-work
values they used to carry.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from tests.ast_rules import assert_hand_read_floor

ROOT = Path(__file__).resolve().parents[2]

PAGES = (
    "README.md",
    "docs/agent-guide/trace-format.md",
    "docs/agent-guide/schemas.md",
    "docs/agent-guide/playbooks.md",
    "docs/agent-guide/operations.md",
    "docs/getting-started/integrate-your-agent.md",
    "docs/getting-started/README.md",
    "skills/README.md",
    "docs/design/classification-layer.md",
)

#: Kinds of work, not projects. Extend when a new one turns up.
KIND_OF_WORK = ("backend", "frontend", "platform", "infra", "data-platform", "devops")

#: Every way these pages pass a domain value: JSON, Python keyword, CLI flag,
#: query string, the trace-to-graph ``domain:`` node id, an unquoted YAML
#: ``domain:`` line, and a spaced comparison (``domain = "x"``, as in a
#: Dataview or SQL ``WHERE``).
_VALUE = r"([A-Za-z0-9_-]+)"
_PATTERNS = (
    re.compile(r"[\"']domain[\"']\s*:\s*[\"']" + _VALUE + r"[\"']"),
    re.compile(r"\bdomain=[\"']?" + _VALUE),
    re.compile(r"--(?:default-)?domain\s+" + _VALUE),
    re.compile(r"`domain:" + _VALUE + r"`"),
    re.compile(r"^[ \t-]*domain:[ \t]*" + _VALUE + r"[ \t]*(?:#.*)?$", re.MULTILINE),
    re.compile(r"\bdomain[ \t]+=[ \t]*[\"']" + _VALUE + r"[\"']"),
)

#: Prose that names example values: a line mentioning ``domain`` and then
#: ``e.g.`` followed by backticked values, as in a field-definition row.
_EG = re.compile(
    r"\bdomain\b[^\n]*?\be\.g\.,?[ \t]*((?:`[^`\n]+`[ \t,]*(?:or[ \t]+|and[ \t]+)?)+)"
)
_TICKED = re.compile(r"`([^`\n]+)`")

#: Hand-read floor per page: the domain values a person counted on each page
#: (2026-12-29). A floor, not an equality, so a new example is ordinary; a
#: scan that stops seeing a page's examples fails here.
FLOORS = {
    "README.md": 3,
    "docs/agent-guide/trace-format.md": 6,
    "docs/agent-guide/schemas.md": 3,
    "docs/agent-guide/playbooks.md": 10,
    "docs/agent-guide/operations.md": 25,
    "docs/getting-started/integrate-your-agent.md": 3,
    "docs/getting-started/README.md": 2,
    "skills/README.md": 1,
    "docs/design/classification-layer.md": 3,
}

#: Pages whose hand read found a single example, and why one is the whole page.
_SOLE_EXAMPLE = {
    "skills/README.md": "the page carries one tool-call domain hint, in Customizing",
}


def _domain_values(text: str) -> list[str]:
    values = [m.group(1) for pattern in _PATTERNS for m in pattern.finditer(text)]
    for match in _EG.finditer(text):
        values.extend(_TICKED.findall(match.group(1)))
    return values


@pytest.mark.parametrize("page", PAGES)
def test_no_example_domain_is_a_kind_of_work(page: str) -> None:
    values = _domain_values((ROOT / page).read_text())
    assert [v for v in values if v.lower() in KIND_OF_WORK] == []


def test_every_page_has_a_floor() -> None:
    assert set(FLOORS) == set(PAGES)


@pytest.mark.parametrize("page", PAGES)
def test_the_scan_sees_each_pages_examples(page: str) -> None:
    """Hand-read floor per page, so one page's examples cannot hide another's."""
    values = _domain_values((ROOT / page).read_text())
    assert_hand_read_floor(
        len(values),
        FLOORS[page],
        subject=f"domain example values on {page}",
        hint="re-count the page by hand before lowering its floor",
        sole_site_reason=_SOLE_EXAMPLE.get(page),
    )


def test_the_scan_sees_the_examples_it_guards() -> None:
    """Each pattern finds the example values these pages hold."""
    text = "\n".join((ROOT / page).read_text() for page in PAGES)
    values = _domain_values(text)
    for expected in ("orders-api", "payments-service", "storefront-web"):
        assert expected in values


#: A planted kind-of-work value in each form, inside a doc-shaped string.
_PLANTED = (
    '"domain": "backend"',
    "domain='infra'",
    "--domain platform",
    "--default-domain frontend",
    "`domain:backend`",
    (
        "| `domain` | `string` | No | `null` | Domain scope "
        "(e.g., `platform`, `frontend`). |"
    ),
    "The domain tag, e.g. `backend` or `infra`, scopes reads.",
    "```yaml\ncontext:\n  domain: backend\n```",
    "```yaml\n- domain: devops  # the team\n```",
    'WHERE type = "meeting-notes" AND domain = "data-platform"',
    # Spacing around ``=`` is free, either side and of any width.
    'WHERE domain  ="infra"',
    "AND domain\t=\t\t'backend'",
)


@pytest.mark.parametrize("sample", _PLANTED)
def test_a_planted_kind_of_work_value_is_caught(sample: str) -> None:
    assert [v for v in _domain_values(sample) if v in KIND_OF_WORK], sample


def test_prose_and_yaml_forms_read_every_value_they_list() -> None:
    assert _domain_values("domain (e.g., `platform`, `frontend`)") == [
        "platform",
        "frontend",
    ]
    assert _domain_values("Set the domain, e.g. `orders-api` or `infra`.") == [
        "orders-api",
        "infra",
    ]
    # A YAML key that is not alone on its line, or not ``domain``, is not read.
    assert _domain_values("subdomain: backend\nthe domain: backend is wrong") == []
