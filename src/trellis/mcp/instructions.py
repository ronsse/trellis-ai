"""Which ``initialize`` instructions the MCP server sends.

The knob is ``TRELLIS_MCP_INSTRUCTIONS``.

``loop`` (the default) is the text every build before this knob sent: retrieve
before non-trivial work, record after it, grade every pack. ``on_request``
tells a client to use the tools when the user asks for memory to be consulted
or saved, and keeps the reference a caller needs once asked. Both texts live
in :mod:`trellis_wire.loop_text`; this module only reads the operator's choice.

The choice is read once, when :mod:`trellis.mcp.app` builds the server, the
same way the transport and auth knobs in :mod:`trellis.mcp.auth` are process
start parameters. It is not a settings-store entry: the instructions are sent
once per session at ``initialize``, so a live override could never reach a
session already open.

An unrecognised value does not stop the server, unlike a bad transport: the
text is guidance, and the shipped guidance is a safe answer. It resolves to
``loop`` and is reported by :func:`report_mcp_instructions_choice` as a
``mcp_instructions_env_unrecognised`` warning naming the variable, never the
value it held (the class-prior scope knob's posture). The report is separate
from the resolution because the server is built at import, before
``main()`` points structlog at stderr; a warning logged then would go to
stdout, which carries the stdio transport's JSON-RPC frames.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import structlog

from trellis_wire.loop_text import MCP_INSTRUCTION_MODES, mcp_instructions

logger = structlog.get_logger(__name__)

MCP_INSTRUCTIONS_ENV = "TRELLIS_MCP_INSTRUCTIONS"
DEFAULT_MCP_INSTRUCTIONS_MODE = "loop"


@dataclass(frozen=True)
class McpInstructionsChoice:
    """The resolved mode, and whether a set value was refused to reach it."""

    mode: str
    unrecognised: bool = False


def resolve_mcp_instructions_mode(
    env: Mapping[str, str] | None = None,
) -> McpInstructionsChoice:
    """Read ``TRELLIS_MCP_INSTRUCTIONS`` from ``env`` (default ``os.environ``).

    Unset or blank is ``loop``. Case and surrounding space are ignored. Any
    other value is ``loop`` with ``unrecognised=True``. Logs nothing; see the
    module docstring.
    """
    source = os.environ if env is None else env
    raw = source.get(MCP_INSTRUCTIONS_ENV, "").strip().lower()
    if not raw:
        return McpInstructionsChoice(mode=DEFAULT_MCP_INSTRUCTIONS_MODE)
    if raw in MCP_INSTRUCTION_MODES:
        return McpInstructionsChoice(mode=raw)
    return McpInstructionsChoice(mode=DEFAULT_MCP_INSTRUCTIONS_MODE, unrecognised=True)


def resolve_mcp_instructions(env: Mapping[str, str] | None = None) -> str:
    """The ``initialize`` instructions ``env`` selects."""
    return mcp_instructions(resolve_mcp_instructions_mode(env).mode)


def report_mcp_instructions_choice(choice: McpInstructionsChoice) -> None:
    """Warn when ``choice`` came from a value that was not recognised."""
    if choice.unrecognised:
        logger.warning(
            "mcp_instructions_env_unrecognised",
            var=MCP_INSTRUCTIONS_ENV,
            effective=choice.mode,
            expected=list(MCP_INSTRUCTION_MODES),
        )


__all__ = [
    "DEFAULT_MCP_INSTRUCTIONS_MODE",
    "MCP_INSTRUCTIONS_ENV",
    "McpInstructionsChoice",
    "report_mcp_instructions_choice",
    "resolve_mcp_instructions",
    "resolve_mcp_instructions_mode",
]
