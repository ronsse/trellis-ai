"""The reference page and operations guide list exactly the registered MCP tools.

The count sits in the reference page's architecture diagram and again in its MCP
paragraph, and a tool added or retired changes neither on its own. Deprecated
tools stay registered (and callable), so the docs count them and so does this
test: the registrations are the source, not a second hand-kept number. The
operations guide states a count and a split (#1326) over three tables, and
the reference page keeps one table; each table must name exactly the registered tools.
"""

from __future__ import annotations

import re
from pathlib import Path

from trellis.mcp.auth import set_auth_enforced
from trellis.mcp.server import mcp

REFERENCE = Path(__file__).resolve().parents[3] / "docs" / "reference.md"
OPERATIONS = (
    Path(__file__).resolve().parents[3] / "docs" / "agent-guide" / "operations.md"
)

#: The operations guide's three table headings, in the order its count sentence
#: splits them.
_OPERATIONS_TABLES = (
    "**Core tools**",
    "**Sectioned-context tools",
    "**Structured tools",
)

_WORDS = {
    10: "ten",
    11: "eleven",
    12: "twelve",
    13: "thirteen",
    14: "fourteen",
    15: "fifteen",
    16: "sixteen",
    17: "seventeen",
    18: "eighteen",
    19: "nineteen",
    20: "twenty",
}


async def _registered_tool_names() -> set[str]:
    # ``list_tools`` is scope-filtered, so an anonymous listing is empty;
    # drop enforcement to enumerate. The suite's autouse fixture restores it.
    set_auth_enforced(enforced=False)
    try:
        return {tool.name for tool in await mcp.list_tools()}
    finally:
        set_auth_enforced(enforced=True)


async def _registered_tool_count() -> int:
    return len(await _registered_tool_names())


def _table_tools(text: str, heading: str) -> list[str]:
    """Tool names in the first column of the table following ``heading``."""
    start = text.index(heading)
    names: list[str] = []
    in_table = False
    for line in text[start:].splitlines()[1:]:
        if line.startswith("|"):
            in_table = True
            match = re.match(r"\| `(\w+)` \|", line)
            if match:
                names.append(match.group(1))
        elif in_table:
            break
    return names


def _operations_mcp_section() -> str:
    text = OPERATIONS.read_text()
    start = text.index("Start with `trellis-mcp`.")
    return text[start:]


async def test_the_architecture_diagram_names_the_registered_count() -> None:
    claimed = re.findall(r"MCP Server<br/>(\d+) tools", REFERENCE.read_text())
    assert [int(n) for n in claimed] == [await _registered_tool_count()]


async def test_the_mcp_paragraph_names_the_registered_count() -> None:
    count = await _registered_tool_count()
    assert count in _WORDS, f"extend _WORDS to spell {count}"
    claimed = re.findall(r"\b(\w+) macro tools\.", REFERENCE.read_text())
    assert [w.lower() for w in claimed] == [_WORDS[count]]


async def test_the_operations_guide_count_and_split_match_its_tables() -> None:
    section = _operations_mcp_section()
    claimed = re.search(
        r"(\d+) tools: (\d+) core tools and (\d+) sectioned-context tools"
        r"[^.]*?, and (\d+) structured tools",
        section,
    )
    assert claimed is not None
    total, *split = (int(n) for n in claimed.groups())
    tables = [_table_tools(section, heading) for heading in _OPERATIONS_TABLES]
    assert split == [len(table) for table in tables]
    assert total == sum(split) == await _registered_tool_count()


async def test_the_operations_guide_tables_name_exactly_the_registered_tools() -> None:
    section = _operations_mcp_section()
    listed = [
        name
        for heading in _OPERATIONS_TABLES
        for name in _table_tools(section, heading)
    ]
    assert len(listed) == len(set(listed))
    assert set(listed) == await _registered_tool_names()


async def test_the_reference_table_names_exactly_the_registered_tools() -> None:
    text = REFERENCE.read_text()
    section = text[text.index("**MCP server**") :]
    listed = _table_tools(section, "**MCP server**")
    assert len(listed) == len(set(listed))
    assert set(listed) == await _registered_tool_names()
