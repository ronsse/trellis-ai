"""``trellis ingest evidence`` and a ``capture:`` id (#1448).

This command writes through ``put_document`` directly, so the funnel's refusal
(``tests/unit/mutate/test_reserved_capture_id.py``) does not cover it and it
carries its own, with the same code and message and the same exit status under
either ``--format``. Its write never carries a ``lifecycle``, the one change the
funnel accepts at a capture id, so every id under the prefix is refused, an
existing row's included.

Defective subject: drop the ``is_capture_doc_id`` check in ``ingest_evidence``
and the exit code is 0 with a row written.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.core.reserved_doc_ids import reserved_capture_id_message
from trellis_cli.main import app
from trellis_cli.stores import get_document_store

runner = CliRunner()

RESERVED_ID = "capture:claude-code:planted"


@pytest.fixture(autouse=True)
def _temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "stores").mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))


def _evidence_file(tmp_path: Path, evidence_id: str) -> str:
    path = tmp_path / "evidence.json"
    path.write_text(
        json.dumps(
            {
                "evidence_id": evidence_id,
                "evidence_type": "snippet",
                "content": "a decoy a caller filed under a capture id",
                "source_origin": "manual",
            }
        )
    )
    return str(path)


@pytest.mark.parametrize("existing", [False, True])
def test_ingest_evidence_refuses_a_capture_id(tmp_path: Path, existing: bool) -> None:
    path = _evidence_file(tmp_path, RESERVED_ID)
    if existing:
        get_document_store().put(RESERVED_ID, "the sweep's text", {"session_id": "s"})
    before = get_document_store().get(RESERVED_ID)

    text = runner.invoke(app, ["ingest", "evidence", path])
    as_json = runner.invoke(app, ["ingest", "evidence", path, "--format", "json"])

    assert text.exit_code == 2
    assert "session-capture sweep" in plain(text.stdout)
    assert as_json.exit_code == text.exit_code
    payload = json.loads(as_json.stdout.strip())
    assert payload["status"] == "error"
    assert payload["error_type"] == "ValidationError"
    assert payload["code"] == "reserved_capture_id"
    assert payload["message"] == reserved_capture_id_message("evidence_id", RESERVED_ID)
    assert get_document_store().get(RESERVED_ID) == before


@pytest.mark.parametrize("evidence_id", ["capture", "Capture:x", "my-capture:x"])
def test_an_id_that_only_resembles_the_prefix_is_written(
    tmp_path: Path, evidence_id: str
) -> None:
    path = _evidence_file(tmp_path, evidence_id)

    result = runner.invoke(app, ["ingest", "evidence", path, "--format", "json"])

    assert result.exit_code == 0, result.stdout
    assert get_document_store().get(evidence_id) is not None
