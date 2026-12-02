"""Owner-only JSONL files that survive an interrupted run."""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import structlog

from trellis.core.path_presence import path_is_present
from trellis_workers.model_eval.contract import EvalConfigError

logger = structlog.get_logger(__name__)


def inside_git_work_tree(path: Path) -> bool:
    """Whether *path* (resolved) is in, or is, a git work tree."""
    resolved = path.resolve()
    return any(path_is_present(p / ".git") for p in (resolved, *resolved.parents))


def prepare_output_dir(out_dir: Path, *, private_data: str) -> None:
    """Create *out_dir* 0700, or tighten it; refuse a git work tree.

    Raises:
        EvalConfigError: *out_dir* is inside a git work tree, or is present
            but not a directory (a file, or a dangling link).
    """
    if inside_git_work_tree(out_dir):
        msg = (
            f"refusing output directory {out_dir}: it is inside a git work tree, "
            f"and {private_data} are private data"
        )
        raise EvalConfigError(msg)
    if not path_is_present(out_dir):
        out_dir.mkdir(parents=True, mode=0o700)
    elif not out_dir.is_dir():
        msg = f"output path {out_dir} is not a directory (or is a dangling link)"
        raise EvalConfigError(msg)
    out_dir.chmod(0o700)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Every object row of *path*; a torn line is skipped, never fatal."""
    if not path_is_present(path):
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            # A line torn by an interrupted run; the call it belonged to has
            # no call row yet, so it is re-run.
            logger.warning("model_eval_torn_row_skipped", file=path.name)
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def open_private(path: Path, flags: int) -> int:
    """``os.open``, creating *path* 0600 and tightening an existing file to it."""
    fd = os.open(path, flags | os.O_CREAT, 0o600)
    os.fchmod(fd, 0o600)
    return fd


def write_private(path: Path, text: str) -> None:
    """Replace *path*'s content with *text*, creating it 0600."""
    fd = open_private(path, os.O_WRONLY | os.O_TRUNC)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        handle.write(text)


def ends_torn(path: Path) -> bool:
    """Whether *path* is non-empty and its last byte is not a newline."""
    if not path_is_present(path) or path.stat().st_size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"


def append_jsonl(path: Path, rows: Iterable[Mapping[str, Any]]) -> None:
    """Append *rows*, one sorted-key JSON object per line, 0600."""
    # A line torn by an interrupted run must not swallow the next row.
    torn = ends_torn(path)
    fd = open_private(path, os.O_WRONLY | os.O_APPEND)
    with os.fdopen(fd, "a", encoding="utf-8") as handle:
        if torn:
            handle.write("\n")
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()
