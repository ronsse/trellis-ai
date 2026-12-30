"""``trellis worker backfill-project-records``: the CLI contract.

The backfill itself is covered in
``tests/unit/workers/session_capture/test_backfill_project_records.py``; these
pin the front door: dry run by default, ``--apply`` writes, the exit code does
not depend on ``--format``, and no path or transcript text is printed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.core.document_write import put_document
from trellis.ops.domain_resolution import DOMAIN_RESOLUTION_KEY
from trellis.stores.registry import StoreRegistry
from trellis_cli.exit_codes import EXIT_INTERNAL
from trellis_cli.main import worker_app
from trellis_cli.stores import _reset_registry
from trellis_workers.session_capture import capture
from trellis_workers.session_capture.project import encode_project_dir

runner = CliRunner()

SESSION = "sess-fake-cli-0001"
DOC_ID = "capture:claude-code:fakecli0001"


@pytest.fixture(autouse=True)
def _launch_dirs_are_not_ephemeral(monkeypatch: pytest.MonkeyPatch) -> None:
    """``tmp_path`` is under ``/tmp`` on CI, which the backfill skips as throwaway."""
    monkeypatch.setattr(
        "trellis_workers.session_capture.backfill.is_ephemeral_project",
        lambda _path, _root: False,
    )


@pytest.fixture
def temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> StoreRegistry:
    data_dir = tmp_path / "data"
    stores_dir = data_dir / "stores"
    stores_dir.mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    monkeypatch.delenv("TRELLIS_CAPTURE_SOURCE_SYSTEM", raising=False)
    _reset_registry()
    yield StoreRegistry(stores_dir=stores_dir)
    _reset_registry()


def _seed(registry: StoreRegistry, tmp_path: Path) -> Path:
    """One unrecorded capture and its transcript; the transcripts root."""
    launch = tmp_path / "code" / "widget-app"
    launch.mkdir(parents=True)
    root = tmp_path / "projects"
    path = root / encode_project_dir(str(launch)) / f"{SESSION}.jsonl"
    path.parent.mkdir(parents=True)
    path.write_text(
        json.dumps({"type": "user", "cwd": str(launch), "message": {}}) + "\n",
        encoding="utf-8",
    )
    put_document(
        registry.knowledge.document_store,
        None,
        DOC_ID,
        "A synthetic captured memory.",
        # The marks every sweep write leaves (#1448): without them the
        # backfill counts the row ``not_a_capture``.
        {
            "session_id": SESSION,
            "distilled": True,
            "source_system": "claude-code",
            "source_path": f"session/{SESSION}#0",
        },
        preserve_updated_at=False,
    )
    return root


def _invoke(root: Path, *args: str) -> Any:
    return runner.invoke(
        worker_app,
        ["backfill-project-records", "--transcripts-root", str(root), *args],
    )


def _metadata(registry: StoreRegistry) -> dict[str, Any]:
    doc = registry.knowledge.document_store.get(DOC_ID)
    assert doc is not None
    return dict(doc["metadata"])


class TestBackfillProjectRecordsCli:
    def test_the_default_is_a_dry_run(
        self, temp_stores: StoreRegistry, tmp_path: Path
    ) -> None:
        root = _seed(temp_stores, tmp_path)

        result = _invoke(root, "--format", "json")

        assert result.exit_code == 0, result.output
        payload = json.loads(result.stdout)
        assert payload["status"] == "ok"
        assert payload["dry_run"] is True
        assert payload["outcomes"]["would_write"] == 1
        assert payload["outcomes"]["written"] == 0
        assert payload["by_resolved"] == {"widget-app": 1}
        assert DOMAIN_RESOLUTION_KEY not in _metadata(temp_stores)

    def test_apply_writes_and_a_second_apply_writes_nothing(
        self, temp_stores: StoreRegistry, tmp_path: Path
    ) -> None:
        root = _seed(temp_stores, tmp_path)

        first = json.loads(_invoke(root, "--apply", "--format", "json").stdout)
        second = json.loads(_invoke(root, "--apply", "--format", "json").stdout)

        assert first["outcomes"]["written"] == 1
        assert second["outcomes"]["written"] == 0
        assert second["outcomes"]["already_recorded"] == 1
        record = _metadata(temp_stores)[DOMAIN_RESOLUTION_KEY]
        assert (record["raw"], record["backfilled"]) == ("widget-app", True)

    def test_no_path_or_session_id_is_printed(
        self, temp_stores: StoreRegistry, tmp_path: Path
    ) -> None:
        root = _seed(temp_stores, tmp_path)

        for args in (("--format", "json"), ()):
            output = plain(_invoke(root, *args).output)
            assert str(tmp_path) not in output
            assert SESSION not in output
            assert DOC_ID not in output

    def test_text_shows_the_counts(
        self, temp_stores: StoreRegistry, tmp_path: Path
    ) -> None:
        root = _seed(temp_stores, tmp_path)

        result = _invoke(root)

        assert result.exit_code == 0, result.output
        output = plain(result.output)
        assert "would_write 1" in output
        assert "widget-app 1" in output

    @pytest.mark.parametrize("fmt", ["json", "text"])
    def test_an_error_exits_nonzero_whatever_the_format(
        self,
        temp_stores: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        fmt: str,
    ) -> None:
        root = _seed(temp_stores, tmp_path)

        def boom(*_a: Any) -> Any:
            msg = "rule exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(capture, "session_project", boom)

        result = _invoke(root, "--format", fmt)

        assert result.exit_code == EXIT_INTERNAL
        if fmt == "json":
            payload = json.loads(result.stdout)
            assert payload["status"] == "partial"
            assert payload["outcomes"]["error"] == 1

    def test_a_limit_below_one_is_a_usage_error(
        self, temp_stores: StoreRegistry, tmp_path: Path
    ) -> None:
        root = _seed(temp_stores, tmp_path)
        assert _invoke(root, "--limit", "0").exit_code == 2

    def test_the_sweeps_root_is_the_default(
        self,
        temp_stores: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        root = _seed(temp_stores, tmp_path)
        monkeypatch.setenv("TRELLIS_CAPTURE_TRANSCRIPTS_ROOT", str(root))

        result = runner.invoke(
            worker_app, ["backfill-project-records", "--format", "json"]
        )

        assert json.loads(result.stdout)["outcomes"]["would_write"] == 1
