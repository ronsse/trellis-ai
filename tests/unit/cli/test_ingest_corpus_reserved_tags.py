"""``--tag`` on ``ingest corpus`` / ``conversations`` refuses reserved keys (#1456).

Before this, ``--tag lifecycle=current`` re-synced over a governed archive and
served the note again, and ``--tag evidence_ref=...`` planted a working
pointer. The refusal reads one roster: the frontmatter guard's keys, the
governed pointer keys every caller document door refuses, and
``content_tags``. Nothing is written, and the exit code is the same in both
output formats.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from tests.cli_output import plain
from trellis.classify.feedback import apply_noise_tags
from trellis.ingest_corpus.handlers.markdown import RESERVED_FRONTMATTER_KEYS
from trellis.ingest_corpus.models import corpus_doc_id
from trellis.ingest_corpus.sync import RESERVED_OPERATOR_TAG_KEYS
from trellis.mutate.evidence_pointer_keys import DOCUMENT_POINTER_REFUSALS
from trellis_cli.exit_codes import EXIT_VALIDATION
from trellis_cli.main import app
from trellis_cli.stores import _get_registry, _reset_registry

runner = CliRunner()

RESERVED = sorted(RESERVED_OPERATOR_TAG_KEYS)


@pytest.fixture(autouse=True)
def _temp_stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data_dir = tmp_path / "data"
    (data_dir / "stores").mkdir(parents=True)
    monkeypatch.setenv("TRELLIS_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("TRELLIS_DATA_DIR", str(data_dir))
    _reset_registry()


@pytest.fixture
def vault(tmp_path: Path) -> Path:
    root = tmp_path / "vault"
    root.mkdir()
    (root / "note.md").write_text("Body about pangolins.\n")
    return root


def _docs() -> list[dict]:
    _reset_registry()
    return _get_registry().knowledge.document_store.list_documents(limit=100)


def _args(path: Path, fmt: str, *tags: str, command: str = "corpus") -> list[str]:
    args = ["ingest", command, str(path)]
    for tag in tags:
        args += ["--tag", tag]
    return args + (["--format", "json"] if fmt == "json" else [])


def test_the_roster_is_the_frontmatter_guard_plus_the_pointer_keys() -> None:
    expected = (
        RESERVED_FRONTMATTER_KEYS | DOCUMENT_POINTER_REFUSALS.keys() | {"content_tags"}
    )
    assert expected == RESERVED_OPERATOR_TAG_KEYS


@pytest.mark.parametrize("fmt", ["json", "text"])
@pytest.mark.parametrize("key", RESERVED)
def test_a_reserved_key_is_refused_and_nothing_is_written(
    vault: Path, key: str, fmt: str
) -> None:
    result = runner.invoke(app, _args(vault, fmt, "team=core", f"{key}=x"))
    assert result.exit_code == EXIT_VALIDATION, result.output
    assert _docs() == []
    if fmt == "json":
        data = json.loads(result.stdout.strip())
        assert data["status"] == "error"
        assert data["refused"] == [key]
    else:
        assert key in " ".join(plain(result.output).split())


@pytest.mark.parametrize("fmt", ["json", "text"])
def test_every_refused_key_is_named_once(vault: Path, fmt: str) -> None:
    result = runner.invoke(
        app, _args(vault, fmt, "lifecycle=current", "evidence_ref=doc-x", "team=a")
    )
    assert result.exit_code == EXIT_VALIDATION
    if fmt == "json":
        assert json.loads(result.stdout.strip())["refused"] == [
            "evidence_ref",
            "lifecycle",
        ]


def test_an_ordinary_tag_still_lands(vault: Path) -> None:
    result = runner.invoke(app, _args(vault, "json", "team=core"))
    assert result.exit_code == 0, result.output
    (doc,) = _docs()
    assert doc["metadata"]["team"] == "core"


def test_conversations_refuses_them_too(tmp_path: Path) -> None:
    export = tmp_path / "conversations.json"
    export.write_text(
        json.dumps(
            [
                {
                    "uuid": "c1",
                    "name": "Synthetic",
                    "chat_messages": [{"sender": "human", "text": "Hello there."}],
                }
            ]
        )
    )
    for fmt in ("json", "text"):
        result = runner.invoke(
            app, _args(export, fmt, "lifecycle=current", command="conversations")
        )
        assert result.exit_code == EXIT_VALIDATION, result.output
    assert _docs() == []


def test_an_archived_note_stays_archived(vault: Path) -> None:
    """The issue's repro: ``--tag lifecycle=current`` no longer undoes an archive."""
    assert runner.invoke(app, _args(vault, "json")).exit_code == 0
    doc_id = corpus_doc_id("corpus", "note.md")
    archived = runner.invoke(
        app,
        ["curate", "archive", doc_id, "--reason", "test", "--format", "json"],
    )
    assert archived.exit_code == 0, archived.output
    (vault / "note.md").write_text("Body about pangolins, edited.\n")

    result = runner.invoke(app, _args(vault, "json", "lifecycle=current"))

    assert result.exit_code == EXIT_VALIDATION
    (doc,) = _docs()
    assert doc["metadata"]["lifecycle"]["state"] == "archived"
    assert doc["content"] == "Body about pangolins.\n"


def test_the_dry_run_json_carries_the_demotion_count(vault: Path) -> None:
    result = runner.invoke(
        app, ["ingest", "corpus", str(vault), "--dry-run", "--format", "json"]
    )
    assert result.exit_code == 0
    assert json.loads(result.stdout.strip())["counts"]["demotions_kept"] == 0


@pytest.mark.parametrize("dry_run", [True, False])
def test_the_text_output_names_a_kept_demotion(vault: Path, dry_run: bool) -> None:
    (vault / "note.md").write_text(
        "---\ncontent_tags:\n  domain: [orders-api]\n---\nBody about pangolins.\n"
    )
    assert runner.invoke(app, _args(vault, "json")).exit_code == 0
    _reset_registry()
    registry = _get_registry()
    doc_id = corpus_doc_id("corpus", "note.md")
    apply_noise_tags(
        [doc_id], registry.knowledge.document_store, registry.knowledge.vector_store
    )
    (vault / "note.md").write_text(
        "---\ncontent_tags:\n  domain: [orders-api]\n---\nBody, edited.\n"
    )
    _reset_registry()
    result = runner.invoke(
        app, ["ingest", "corpus", str(vault), *(["--dry-run"] if dry_run else [])]
    )
    assert result.exit_code == 0, result.output
    verb = "would keep" if dry_run else "kept"
    assert f"demotions {verb} 1" in " ".join(plain(result.output).split())
