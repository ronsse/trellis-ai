"""Per-file watermark cursor — incremental sweeps over a large corpus.

The operator's transcript directory is large (~190 MB) and grows daily; the
sweep must never re-read the whole corpus. The watermark stores an
``(mtime, size)`` cursor per transcript file, client-side, so an unchanged
session is skipped before it is even opened. Session identity is the JSONL
file stem (the Claude Code session UUID).

This is the first of two idempotency layers: the watermark skips unchanged
*files*; :func:`~trellis.ingest_corpus.sync.sync_records`' content-hash
short-circuit skips unchanged *memories* when a file is re-processed anyway
(e.g. after a watermark reset).

A cursor can also carry the session's **judge progress**
(:class:`JudgeProgress`): how many of the session's turns the distillation
judge has already read, and a fingerprint of those turns. The ``(mtime,
size)`` pair alone says only that a file changed, so a session that grew was
judged again from its first turn; the progress lets the sweep judge only what
was added. A cursor written before progress existed simply has none, which
reads as "never judged".
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import structlog

logger = structlog.get_logger(__name__)

_PROGRESS_TURNS = "judged_turns"
_PROGRESS_FINGERPRINT = "judged_fingerprint"
_MALFORMED_RETRIES = "judge_malformed_retries"


@dataclass(frozen=True)
class JudgeProgress:
    """How far the distillation judge has read one session.

    ``turns`` is the number of leading turns (of the resolved thread) the
    judge has read; ``fingerprint`` is
    :func:`~trellis_workers.session_capture.incremental.turns_fingerprint` of
    exactly those turns, so a transcript rewritten under the same name reads
    as a different session rather than as one that grew.
    """

    turns: int
    fingerprint: str


class WatermarkStore:
    """A JSON-backed ``{path: {mtime, size[, judge progress]}}`` cursor."""

    def __init__(self, path: Path) -> None:
        self._path = path
        self._cursors: dict[str, dict[str, Any]] = {}
        self._dirty = False
        self._load()

    def _load(self) -> None:
        if not self._path.exists():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            # A corrupt watermark degrades to a full re-scan (safe, just
            # slower) rather than crashing the sweep.
            logger.warning("watermark_unreadable_resetting", path=str(self._path))
            return
        cursors = raw.get("cursors") if isinstance(raw, dict) else None
        if isinstance(cursors, dict):
            self._cursors = {
                str(key): value
                for key, value in cursors.items()
                if isinstance(value, dict)
            }

    def is_unchanged(self, file_path: Path) -> bool:
        """``True`` iff *file_path* has the same size and mtime as recorded."""
        cursor = self._cursors.get(str(file_path))
        if cursor is None:
            return False
        try:
            stat = file_path.stat()
        except OSError:
            return False
        return (
            cursor.get("size") == stat.st_size and cursor.get("mtime") == stat.st_mtime
        )

    def progress(self, file_path: Path) -> JudgeProgress | None:
        """The judge progress recorded for *file_path*; ``None`` if never judged.

        A malformed entry reads as ``None`` too, which falls back to a full
        judge: re-reading costs a judge call, skipping would lose material.
        """
        cursor = self._cursors.get(str(file_path))
        if cursor is None:
            return None
        turns = cursor.get(_PROGRESS_TURNS)
        fingerprint = cursor.get(_PROGRESS_FINGERPRINT)
        if (
            isinstance(turns, bool)
            or not isinstance(turns, int)
            or turns < 1
            or not isinstance(fingerprint, str)
            or not fingerprint
        ):
            return None
        return JudgeProgress(turns=turns, fingerprint=fingerprint)

    def record(
        self,
        file_path: Path,
        stat: os.stat_result | None = None,
        *,
        progress: JudgeProgress | None = None,
    ) -> None:
        """Stamp *file_path*'s ``(mtime, size)`` into the cursor.

        Callers that read the file MUST pass a ``stat`` taken **before**
        reading (the append-during-sweep race): a fresh post-read stat can
        claim bytes appended between read-EOF and the stat call, permanently
        skipping that tail. Recording the pre-read snapshot instead means an
        appended tail makes the file compare as changed, so the session is
        re-processed next sweep (safe — the write path is idempotent).

        The fresh-stat fallback (``stat=None``) is only for callers that do
        not read the file between the watermark check and the record.

        ``progress`` replaces the session's judge progress; ``None`` keeps
        whatever progress the cursor already had, so a session that was not
        judged this sweep (sampled out, too little new material) does not
        forget how far an earlier sweep read it.
        """
        if stat is None:
            try:
                stat = file_path.stat()
            except OSError:
                return
        key = str(file_path)
        cursor: dict[str, Any] = {"size": stat.st_size, "mtime": stat.st_mtime}
        previous = self._cursors.get(key, {})
        if progress is not None:
            cursor[_PROGRESS_TURNS] = progress.turns
            cursor[_PROGRESS_FINGERPRINT] = progress.fingerprint
        elif _PROGRESS_TURNS in previous and _PROGRESS_FINGERPRINT in previous:
            cursor[_PROGRESS_TURNS] = previous[_PROGRESS_TURNS]
            cursor[_PROGRESS_FINGERPRINT] = previous[_PROGRESS_FINGERPRINT]
        self._cursors[key] = cursor
        self._dirty = True

    def note_malformed(self, file_path: Path) -> int:
        """Count one unparsed judge reply against *file_path*'s cursor.

        Returns the count so far, ``0`` when the path has no cursor. The count
        lives beside ``(mtime, size)`` and is dropped by the next
        :meth:`record`, so it measures consecutive failures since the cursor
        last moved, whether or not the file grew in between.
        """
        cursor = self._cursors.get(str(file_path))
        if cursor is None:
            return 0
        seen = cursor.get(_MALFORMED_RETRIES)
        count = seen + 1 if isinstance(seen, int) and not isinstance(seen, bool) else 1
        cursor[_MALFORMED_RETRIES] = count
        self._dirty = True
        return count

    def save(self) -> None:
        """Atomically persist the cursor map (temp file + rename)."""
        if not self._dirty:
            return
        payload: dict[str, Any] = {"version": 1, "cursors": self._cursors}
        self._path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(dir=str(self._path.parent), suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump(payload, handle)
            Path(tmp_name).replace(self._path)
        except OSError:
            logger.exception("watermark_save_failed", path=str(self._path))
            Path(tmp_name).unlink(missing_ok=True)
            return
        self._dirty = False
