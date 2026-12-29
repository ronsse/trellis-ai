"""Claude Code PostToolUse hook — auto-lint files Claude just edited.

Runs after every successful Edit/Write/MultiEdit tool call. Reads the
tool's input from stdin (JSON), extracts the edited file path, and runs
ruff format + ruff check --fix on it if it's a Python file.

Silent on success. On lint error, prints the ruff output and exits 2:
for PostToolUse that does not block anything (the tool already ran), it is
the only exit code whose stderr Claude Code feeds back to the model.

Wired up in .claude/settings.json under hooks.PostToolUse.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

_LINTED_EXTS = {".py"}
# Extend here when you want the hook to also format e.g. toml/yaml.
# ruff currently only formats Python; for other types, add another tool.


def _find_ruff(edited: Path) -> str | None:
    """Locate ruff without relying on the hook shell's PATH.

    Hooks run in a non-interactive shell where a project venv is not
    activated, so a bare ``ruff`` is often missing. Prefer the venv of the
    checkout the edited file lives in (a worktree lints with its own pin),
    then the session's project venv, then PATH.
    """
    roots = [*edited.resolve().parents]
    project_dir = os.environ.get("CLAUDE_PROJECT_DIR")
    if project_dir:
        roots.append(Path(project_dir))
    for root in roots:
        candidate = root / ".venv" / "bin" / "ruff"
        if candidate.is_file():
            return str(candidate)
    return shutil.which("ruff")


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        # Malformed hook input — don't block the agent, just no-op.
        return 0

    tool_input = payload.get("tool_input", {})
    file_path = tool_input.get("file_path", "")
    if not file_path:
        return 0

    path = Path(file_path)
    if path.suffix.lower() not in _LINTED_EXTS:
        return 0
    if not path.exists():
        return 0

    ruff = _find_ruff(path)
    if ruff is None:
        # Say so and exit non-zero (non-blocking): a hook that cannot lint
        # must not look like a hook that linted and found nothing.
        sys.stderr.write(
            "[claude_postedit_lint] ruff not found in a .venv or on PATH; "
            "file was not linted. Run `uv sync --extra dev`.\n"
        )
        return 1

    # Run ruff format then ruff check --fix. Both are safe — they only
    # make in-place changes that the project has already approved via
    # pyproject.toml config. F401 is left to CI: at edit time an import
    # often lands one edit before its first use, and --fix would delete it.
    failed = False
    for cmd in (
        [ruff, "format", str(path)],
        [ruff, "check", "--fix", "--extend-ignore", "F401", str(path)],
    ):
        result = subprocess.run(  # noqa: S603
            cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            failed = True
            sys.stderr.write(
                f"\n[claude_postedit_lint] {' '.join(cmd)} failed:\n"
                f"{result.stdout}{result.stderr}\n"
            )

    # Advisory, not gating: exit 2 on PostToolUse cannot undo the edit, it
    # only routes the stderr above to the model. Exit 0 would hide it.
    return 2 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
