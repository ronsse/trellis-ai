"""Shared fixtures for the ``capture:`` namespace tests (#1448).

A capture row written the way the session-capture sweep writes one (through
``sync_records`` with the sweep's ``source_key`` and handler metadata), a
transcript for a session a caller might name, and a backfill run over them.
Invented session ids and project names only.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from tests.unit.workers.session_capture.conftest import (
    assistant_turn,
    tool_result_turn,
    user_turn,
    write_transcript,
)
from trellis.ingest_corpus.models import SyncRecord
from trellis.ingest_corpus.sync import sync_records
from trellis_workers.session_capture.backfill import backfill_project_records
from trellis_workers.session_capture.capture import (
    capture_doc_id,
    capture_id_prefix,
)
from trellis_workers.session_capture.project import encode_project_dir

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry
    from trellis_workers.session_capture.backfill import BackfillReport

SOURCE = "claude-code"
#: The session a caller would like its row joined to: its transcript ran in
#: :data:`VICTIM_PROJECT`.
VICTIM_SESSION = "sess-victim-0001"
VICTIM_PROJECT = "widget-app"
#: The session the sweep-written capture really came from.
OWN_SESSION = "sess-own-0001"
OWN_PROJECT = "gadget-app"
PLANTED_ID = f"{capture_id_prefix(SOURCE)}attacker-planted"


def write_session(root: Path, launch: Path, session: str) -> Path:
    """An error session (capture-mandatory) launched in ``launch``."""
    launch.mkdir(parents=True, exist_ok=True)
    cwd = str(launch)
    path = root / encode_project_dir(cwd) / f"{session}.jsonl"
    records = [
        user_turn("run the deploy", session_id=session),
        assistant_turn("running the migration", "Bash", session_id=session),
        tool_result_turn(is_error=True),
    ]
    for record in records:
        record["cwd"] = cwd
    write_transcript(path, records)
    return path


def write_both_sessions(tmp_path: Path) -> Path:
    """Transcripts for the victim's and the capture's own session; the root."""
    root = tmp_path / "projects"
    write_session(root, tmp_path / "code" / VICTIM_PROJECT, VICTIM_SESSION)
    write_session(root, tmp_path / "code" / OWN_PROJECT, OWN_SESSION)
    return root


def sweep_capture(
    registry: StoreRegistry,
    *,
    session_id: str = OWN_SESSION,
    text: str = "A memory the sweep distilled from its own session. " * 3,
    extra: dict[str, Any] | None = None,
) -> str:
    """Write one capture row through the sweep's seam; its doc id."""
    doc_id = capture_doc_id(SOURCE, text)
    sync_records(
        registry,
        [
            SyncRecord(
                doc_id=doc_id,
                source_key=f"session/{session_id}#0",
                content=text,
                handler_metadata={
                    "session_id": session_id,
                    "signal": "pattern",
                    "distilled": True,
                    **(extra or {}),
                },
            )
        ],
        source_system=SOURCE,
        id_prefix=capture_id_prefix(SOURCE),
        root_label="test",
        requested_by="worker:session-capture",
        detect_moves=False,
    )
    return doc_id


def run_backfill(registry: StoreRegistry, root: Path) -> BackfillReport:
    return backfill_project_records(
        registry, transcripts_root=root, source_system=SOURCE, apply=True
    )


__all__ = [
    "OWN_PROJECT",
    "OWN_SESSION",
    "PLANTED_ID",
    "SOURCE",
    "VICTIM_PROJECT",
    "VICTIM_SESSION",
    "run_backfill",
    "sweep_capture",
    "write_both_sessions",
    "write_session",
]
