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

ROOT = Path(__file__).resolve().parents[2]

PAGES = (
    "README.md",
    "docs/agent-guide/trace-format.md",
    "docs/agent-guide/schemas.md",
    "docs/agent-guide/playbooks.md",
    "docs/agent-guide/operations.md",
    "docs/getting-started/integrate-your-agent.md",
)

#: Kinds of work, not projects. Extend when a new one turns up.
KIND_OF_WORK = ("backend", "frontend", "platform", "infra", "data-platform", "devops")

#: Every way these pages pass a domain value: JSON, Python keyword, CLI flag,
#: query string, and the trace-to-graph ``domain:`` node id.
_VALUE = r"([A-Za-z0-9_-]+)"
_PATTERNS = (
    re.compile(r"[\"']domain[\"']\s*:\s*[\"']" + _VALUE + r"[\"']"),
    re.compile(r"\bdomain=[\"']?" + _VALUE),
    re.compile(r"--(?:default-)?domain\s+" + _VALUE),
    re.compile(r"`domain:" + _VALUE + r"`"),
)


def _domain_values(text: str) -> list[str]:
    return [m.group(1) for pattern in _PATTERNS for m in pattern.finditer(text)]


@pytest.mark.parametrize("page", PAGES)
def test_no_example_domain_is_a_kind_of_work(page: str) -> None:
    values = _domain_values((ROOT / page).read_text())
    assert [v for v in values if v.lower() in KIND_OF_WORK] == []


def test_the_scan_sees_the_examples_it_guards() -> None:
    """Hand-read floor: each pattern finds the example values these pages hold."""
    text = "\n".join((ROOT / page).read_text() for page in PAGES)
    values = _domain_values(text)
    for expected in ("orders-api", "payments-service", "storefront-web"):
        assert expected in values
    assert len(values) >= 20
    # And a planted kind-of-work value in each form is caught.
    planted = (
        '"domain": "backend"',
        "domain='infra'",
        "--domain platform",
        "--default-domain frontend",
        "`domain:backend`",
    )
    for sample in planted:
        assert [v for v in _domain_values(sample) if v in KIND_OF_WORK], sample
