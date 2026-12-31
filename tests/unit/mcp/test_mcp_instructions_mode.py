"""``TRELLIS_MCP_INSTRUCTIONS`` picks the server's ``initialize`` text.

``loop`` (the default) must stay byte-identical to the golden in
``golden/loop_text_surfaces.json``; ``on_request`` is pinned by
``golden/mcp_instructions_on_request.txt``, edited by hand when the wording
changes on purpose. The env knob is proven through the real server object in a
fresh interpreter, so no test depends on when ``trellis.mcp.app`` was first
imported in this process.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import structlog
from structlog.testing import capture_logs

import trellis.mcp.server as server_mod
from tests.integration._live_server import repo_src_pythonpath
from trellis.mcp.auth import set_auth_enforced
from trellis.mcp.instructions import (
    MCP_INSTRUCTIONS_ENV,
    McpInstructionsChoice,
    report_mcp_instructions_choice,
    resolve_mcp_instructions,
    resolve_mcp_instructions_mode,
)
from trellis_wire.loop_text import (
    MCP_INSTRUCTION_MODES,
    MCP_ON_REQUEST_SCOPE,
    mcp_instructions,
)

GOLDEN_DIR = Path(__file__).parent / "golden"
LOOP_GOLDEN = GOLDEN_DIR / "loop_text_surfaces.json"
ON_REQUEST_GOLDEN = GOLDEN_DIR / "mcp_instructions_on_request.txt"
WORKTREE_SRC = Path(__file__).resolve().parents[3] / "src"

#: The loop-only sentences ``on_request`` must not carry.
LOOP_ONLY_PHRASES = (
    "BEFORE non-trivial work",
    "AFTER meaningful work",
    "loop, not a lookup",
    "retrieval that never happens",
)


def _loop_golden() -> str:
    text: str = json.loads(LOOP_GOLDEN.read_text(encoding="utf-8"))["mcp_instructions"]
    return text


def _registered_tool_names() -> set[str]:
    async def read() -> set[str]:
        set_auth_enforced(enforced=False)
        try:
            return {tool.name for tool in await server_mod.mcp.list_tools()}
        finally:
            set_auth_enforced(enforced=True)

    return asyncio.run(read())


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z_]+", text))


class TestRenderedText:
    def test_default_render_is_the_loop_golden(self) -> None:
        assert mcp_instructions() == _loop_golden()
        assert mcp_instructions("loop") == _loop_golden()

    def test_on_request_matches_its_golden(self) -> None:
        expected = ON_REQUEST_GOLDEN.read_text(encoding="utf-8")
        assert mcp_instructions("on_request") == expected

    def test_on_request_drops_the_loop_only_sentences(self) -> None:
        text = mcp_instructions("on_request")
        for phrase in LOOP_ONLY_PHRASES:
            assert phrase in mcp_instructions("loop"), phrase
            assert phrase not in text, phrase

    def test_on_request_says_when_to_use_the_tools(self) -> None:
        text = mcp_instructions("on_request")
        assert MCP_ON_REQUEST_SCOPE in text
        assert "not as an automatic step" in MCP_ON_REQUEST_SCOPE
        assert "subagent" in MCP_ON_REQUEST_SCOPE
        # Second paragraph, straight after the product line both modes share.
        loop_first = mcp_instructions("loop").split("\n\n")[0]
        paragraphs = text.split("\n\n")
        assert paragraphs[0] == loop_first
        assert paragraphs[1] == MCP_ON_REQUEST_SCOPE

    def test_on_request_names_every_tool_the_loop_text_names(self) -> None:
        tools = _registered_tool_names()
        named = tools & _words(mcp_instructions("loop"))
        # Hand-read floor: get_context, save_experience, record_feedback,
        # propose_correction, save_memory, get_items, find_entity, get_graph.
        assert len(named) >= 8, sorted(named)
        missing = named - _words(mcp_instructions("on_request"))
        assert not missing, sorted(missing)

    def test_on_request_keeps_the_reference_a_caller_needs(self) -> None:
        text = mcp_instructions("on_request")
        for fact in (
            "`get_context(intent=...)`",
            "`session_id`",
            "drops other domains'",
            "omit it to search across projects",
            "`pack_id`",
            "backticks",
            "An empty pack is a real answer",
            "**Withheld:**",
            "`result` is an object",
            "`error`",
            "helpful_item_ids",
            "unhelpful_item_ids",
            "cannot join to the pack",
            "`propose_correction(",
        ):
            assert fact in text, fact

    def test_on_request_is_no_longer_than_the_loop_text(self) -> None:
        assert len(mcp_instructions("on_request")) <= len(mcp_instructions("loop"))

    def test_an_unknown_mode_is_refused_by_the_renderer(self) -> None:
        with pytest.raises(ValueError, match="mode must be one of"):
            mcp_instructions("sometimes")


class TestResolver:
    @pytest.mark.parametrize(
        ("env", "mode", "unrecognised"),
        [
            ({}, "loop", False),
            ({MCP_INSTRUCTIONS_ENV: ""}, "loop", False),
            ({MCP_INSTRUCTIONS_ENV: "   "}, "loop", False),
            ({MCP_INSTRUCTIONS_ENV: "loop"}, "loop", False),
            ({MCP_INSTRUCTIONS_ENV: "on_request"}, "on_request", False),
            ({MCP_INSTRUCTIONS_ENV: " On_Request "}, "on_request", False),
            ({MCP_INSTRUCTIONS_ENV: "on-request"}, "loop", True),
            ({MCP_INSTRUCTIONS_ENV: "never"}, "loop", True),
        ],
    )
    def test_resolves_the_mode(
        self, env: dict[str, str], mode: str, unrecognised: bool
    ) -> None:
        choice = resolve_mcp_instructions_mode(env)
        assert choice == McpInstructionsChoice(mode=mode, unrecognised=unrecognised)
        assert resolve_mcp_instructions(env) == mcp_instructions(mode)

    def test_reads_os_environ_when_given_no_mapping(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv(MCP_INSTRUCTIONS_ENV, "on_request")
        assert resolve_mcp_instructions_mode().mode == "on_request"

    def test_every_renderer_mode_is_reachable(self) -> None:
        reached = {
            resolve_mcp_instructions_mode({MCP_INSTRUCTIONS_ENV: mode}).mode
            for mode in MCP_INSTRUCTION_MODES
        }
        assert reached == set(MCP_INSTRUCTION_MODES)


class TestReport:
    def _logs(self, choice: McpInstructionsChoice) -> list[dict[str, object]]:
        prior = structlog.get_config()
        structlog.configure(
            wrapper_class=structlog.make_filtering_bound_logger(logging.WARNING),
        )
        try:
            with capture_logs() as logs:
                report_mcp_instructions_choice(choice)
        finally:
            structlog.configure(**prior)
        return logs

    def test_an_unrecognised_value_is_one_warning_naming_the_variable(self) -> None:
        choice = resolve_mcp_instructions_mode({MCP_INSTRUCTIONS_ENV: "zz-bogus-zz"})
        logs = self._logs(choice)
        assert len(logs) == 1
        assert logs[0]["event"] == "mcp_instructions_env_unrecognised"
        assert logs[0]["log_level"] == "warning"
        assert logs[0]["var"] == MCP_INSTRUCTIONS_ENV
        assert logs[0]["effective"] == "loop"
        assert "zz-bogus-zz" not in repr(logs)

    @pytest.mark.parametrize("value", ["", "loop", "on_request"])
    def test_a_recognised_value_logs_nothing(self, value: str) -> None:
        choice = resolve_mcp_instructions_mode({MCP_INSTRUCTIONS_ENV: value})
        assert self._logs(choice) == []

    def test_main_reports_the_choice_the_server_was_built_with(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("TRELLIS_MCP_TRANSPORT", raising=False)
        choice = McpInstructionsChoice(mode="loop", unrecognised=True)
        monkeypatch.setattr(server_mod, "MCP_INSTRUCTIONS_CHOICE", choice)
        report = MagicMock()
        monkeypatch.setattr(server_mod, "report_mcp_instructions_choice", report)
        monkeypatch.setattr(server_mod.mcp, "run", MagicMock())

        server_mod.main()

        report.assert_called_once_with(choice)


def _server_instructions_in_a_fresh_process(
    tmp_path: Path, value: str | None
) -> tuple[str, str, str]:
    """Import the real server with ``value`` set; return (instructions, out, err)."""
    env = {
        key: val
        for key, val in os.environ.items()
        if key not in {MCP_INSTRUCTIONS_ENV, "PYTHONPATH"}
    }
    env.update({"PYTHONPATH": repo_src_pythonpath()})
    env["TRELLIS_CONFIG_DIR"] = str(tmp_path / "config")
    env["TRELLIS_DATA_DIR"] = str(tmp_path / "data")
    if value is not None:
        env[MCP_INSTRUCTIONS_ENV] = value
    out_file = tmp_path / "instructions.json"
    code = (
        "import json, sys, trellis\n"
        "import trellis.mcp.server as s\n"
        "json.dump({'file': trellis.__file__, 'text': s.mcp.instructions},"
        " open(sys.argv[1], 'w', encoding='utf-8'))\n"
    )
    proc = subprocess.run(  # noqa: S603 - fixed interpreter and code
        [sys.executable, "-c", code, str(out_file)],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    payload = json.loads(out_file.read_text(encoding="utf-8"))
    assert str(payload["file"]).startswith(str(WORKTREE_SRC)), payload["file"]
    return str(payload["text"]), proc.stdout, proc.stderr


class TestTheRealServer:
    def test_on_request_reaches_the_constructed_server(self, tmp_path: Path) -> None:
        text, _, _ = _server_instructions_in_a_fresh_process(tmp_path, "on_request")
        assert text == mcp_instructions("on_request")

    def test_unset_builds_the_loop_server(self, tmp_path: Path) -> None:
        text, _, _ = _server_instructions_in_a_fresh_process(tmp_path, None)
        assert text == _loop_golden()

    def test_a_bad_value_builds_the_loop_server_and_writes_nothing_to_stdout(
        self, tmp_path: Path
    ) -> None:
        """Import must stay silent on stdout: it carries stdio JSON-RPC."""
        text, out, _ = _server_instructions_in_a_fresh_process(tmp_path, "bogus")
        assert text == _loop_golden()
        assert out == ""
