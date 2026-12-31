"""The FastMCP instance and its middleware chain.

Middleware is registered here, in the order it runs.
"""

from __future__ import annotations

from fastmcp import FastMCP

from trellis.logging import install_store_driver_filter
from trellis.mcp.access_log import AccessLogMiddleware
from trellis.mcp.instructions import resolve_mcp_instructions_mode
from trellis.mcp.rejections import (
    _ExplainArgumentRejections,
    _SanitizeUncaughtToolErrors,
)
from trellis.mcp.wiring import _get_registry
from trellis_wire.loop_text import mcp_instructions

# The ``instructions`` string is returned in the MCP ``initialize`` response and
# is the only guidance that travels with the connector itself — every client
# (Claude Code, claude.ai, Cowork, any other host) receives it without local
# setup. Host-side skills and hooks cannot be assumed: they exist on one machine
# and do not follow the server. So the behavioural contract lives here.
#
# It earns its tokens by carrying the three things measurement showed were
# actually going wrong on a live deployment (2026-08-15, skynet corpus), not a
# description of what the product is:
#   * retrieval was the starved half of the loop — 6 of 88 sessions ever called
#     a retrieval tool, against 1143 governed writes and 15 assembled packs;
#   * feedback arrived without item attribution, which cannot join to the pack
#     in ``trellis.learning.pack_observations`` and so drove nothing;
#   * ``domain=`` was widely believed unsafe after a since-fixed hard-exclusion
#     defect, so callers avoided a working scope. (Superseded: scoping still
#     drops items tagged with another domain, so the paragraph now says what
#     it drops and to omit ``domain=`` to search across projects.)
# Keep it short — it is injected into every session on every client.
#
# The text lives in ``trellis_wire.loop_text``, beside every other statement of
# the loop, so the surfaces are edited in one file. Which text is sent is the
# operator's ``TRELLIS_MCP_INSTRUCTIONS`` (``trellis.mcp.instructions``): the
# loop above by default, or ``on_request`` for a deployment that consults
# Trellis only when the user asks. Read once, here; an unrecognised value is
# reported by ``server.main()`` once logging goes to stderr.

#: Tag on a tool whose reply can carry a ``**pack_id:**`` line, so a client can
#: grade what the call served. The packaged Claude Code hooks
#: (``trellis_cli.hooks.PACK_TOOLS``) keep a literal copy of these names, to
#: start without importing this server; ``tests/unit/mcp/test_hook_text_claims.py``
#: compares the copy to the tools carrying this tag, so a tagged tool the hooks
#: do not know fails it. Tag every tool whose reply can print a pack id.
PACK_TOOL_TAG = "returns-pack"

#: The operator's instructions choice, as resolved when the server was built.
MCP_INSTRUCTIONS_CHOICE = resolve_mcp_instructions_mode()

mcp = FastMCP(
    "trellis",
    instructions=mcp_instructions(MCP_INSTRUCTIONS_CHOICE.mode),
)

# fastmcp installed its ``RichHandler``s on the non-propagating ``fastmcp``
# logger when it was imported above, and logs a failed tool call there with
# ``exc_info``, chained from what the tool raised. Filter them now, so every
# transport and every in-process client withholds a ``StoreDriverError``'s
# driver text (#1384).
install_store_driver_filter()


mcp.add_middleware(_SanitizeUncaughtToolErrors())


mcp.add_middleware(_ExplainArgumentRejections(mcp))
# The lambda defers the lookup to call time, so a test that replaces the
# registry on ``wiring`` is seen by the access log as well.
mcp.add_middleware(AccessLogMiddleware(lambda: _get_registry()))  # noqa: PLW0108
