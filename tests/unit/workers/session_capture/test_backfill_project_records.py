"""The project-record backfill for captures written before the record existed.

Every capture here is made by the real sweep with the record switched off
(the shape of a capture written before #1435), so the backfill runs against
rows the sweep actually stores. Transcripts and names are synthetic.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, ClassVar

import pytest

from trellis.core import derived_metadata
from trellis.core.document_write import put_document
from trellis.ingest_corpus.models import SyncRecord, chunk_doc_id
from trellis.ingest_corpus.sync import sync_records
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
)
from trellis.retrieve import strategies
from trellis.retrieve.builder_factory import build_pack_builder
from trellis.schemas.enums import TraceSource
from trellis.schemas.trace import Trace, TraceContext
from trellis.stores.registry import StoreRegistry
from trellis_workers.session_capture import backfill, capture
from trellis_workers.session_capture.backfill import (
    ALREADY_RECORDED,
    AMBIGUOUS,
    BACKFILLED_KEY,
    EPHEMERAL,
    ERROR,
    NOT_A_CAPTURE,
    REDACTED,
    STALE_KEPT,
    STALE_VERSION,
    TRANSCRIPT_MISSING,
    VANISHED,
    VECTOR_CHUNKED,
    WOULD_WRITE,
    WRITTEN,
    BackfillReport,
    backfill_project_records,
)
from trellis_workers.session_capture.capture import run_capture
from trellis_workers.session_capture.project import (
    NONE_HOME,
    PROJECT_FROM_CWD,
    PROJECT_FROM_CWD_ABSENT,
    RULE_VERSION,
    encode_project_dir,
    project_domain_record,
    session_project,
)

from .conftest import (
    FakeLLMClient,
    assistant_turn,
    candidates_json,
    good_candidate,
    tool_result_turn,
    user_turn,
    write_transcript,
)

SOURCE = "claude-code"
PREFIX = f"capture:{SOURCE}:"


@pytest.fixture
def registry(tmp_path: Path) -> Any:
    clear_domain_vocabulary_cache()
    reg = StoreRegistry(
        stores_dir=tmp_path / "stores",
        classify_config={"domain_aliases": {"widgetz": "widget-app"}},
    )
    reg.operational.trace_store.append(
        Trace(
            source=TraceSource.AGENT,
            intent="seed a known domain",
            context=TraceContext(agent_id="a", domain="widget-app"),
        )
    )
    yield reg
    reg.close()
    clear_domain_vocabulary_cache()


@pytest.fixture(autouse=True)
def _launch_dirs_are_not_ephemeral(monkeypatch: pytest.MonkeyPatch) -> None:
    """``tmp_path`` is under ``/tmp`` on CI, which the sweep skips as throwaway.

    The backfill skips the same transcripts, so its name is patched too; a test
    of that skip restores the real function (``_REAL_IS_EPHEMERAL``).
    """
    monkeypatch.setattr(
        "trellis_workers.session_capture.capture.is_ephemeral_project",
        lambda _path, _root: False,
    )
    monkeypatch.setattr(backfill, "is_ephemeral_project", lambda _path, _root: False)


_REAL_IS_EPHEMERAL = backfill.is_ephemeral_project


def _root(tmp_path: Path) -> Path:
    return tmp_path / "projects"


def _transcript(
    root: Path,
    cwd: str | None,
    *,
    session: str = "sess-fake-0001",
    project_dir: str | None = None,
    nested_under: str | None = None,
) -> Path:
    """An error session (capture-mandatory) whose records carry ``cwd``."""
    directory = root / (project_dir or (encode_project_dir(cwd) if cwd else "-x"))
    if nested_under is not None:
        directory = directory / nested_under / "subagents"
    path = directory / f"{session}.jsonl"
    records = [
        user_turn("run the deploy", session_id=session),
        assistant_turn("running the migration", "Bash", session_id=session),
        tool_result_turn(is_error=True),
    ]
    for record in records:
        if cwd is not None:
            record["cwd"] = cwd
    write_transcript(path, records)
    return path


def _capture_without_record(
    registry: StoreRegistry,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    path_cwd: str | None,
    *,
    memory_tag: str,
    memory: str | None = None,
    **transcript: Any,
) -> str:
    """Sweep one new session the way the sweep ran before #1435; its doc id."""
    path = _transcript(_root(tmp_path), path_cwd, **transcript)
    before = {d["doc_id"] for d in _captures(registry)}
    memory = memory or good_candidate()["memory"] + f" Marker {memory_tag}."
    with monkeypatch.context() as m:
        m.setattr(capture, "_session_domain_record", lambda *_a: None)
        report = run_capture(
            registry,
            transcripts_root=_root(tmp_path),
            watermark_path=tmp_path / "wm.json",
            llm_client=FakeLLMClient([candidates_json(good_candidate(memory=memory))]),
        )
    assert report.memories_written == 1, path
    [doc_id] = {d["doc_id"] for d in _captures(registry)} - before
    assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]
    return doc_id


def _captures(registry: StoreRegistry) -> list[dict[str, Any]]:
    docs = registry.knowledge.document_store.list_documents(
        limit=1000, include_chunks=False
    )
    return [d for d in docs if d["doc_id"].startswith(PREFIX)]


def _doc(registry: StoreRegistry, doc_id: str) -> dict[str, Any]:
    doc = registry.knowledge.document_store.get(doc_id)
    assert doc is not None
    return doc


def _run(registry: StoreRegistry, tmp_path: Path, **kwargs: Any) -> BackfillReport:
    return backfill_project_records(
        registry, transcripts_root=_root(tmp_path), source_system=SOURCE, **kwargs
    )


def _launch(tmp_path: Path, name: str = "widget-app") -> Path:
    launch = tmp_path / "code" / name
    launch.mkdir(parents=True, exist_ok=True)
    return launch


def _sweep_record(registry: StoreRegistry, path: Path, root: Path) -> dict[str, Any]:
    """What the sweep writes for ``path``: the same two functions it calls."""
    record = project_domain_record(registry, session_project(path, root))
    assert record is not None
    return record


# ---------------------------------------------------------------------------
# Dry run, apply, and what the write leaves unchanged
# ---------------------------------------------------------------------------


class TestDryRunAndApply:
    def test_a_dry_run_counts_and_writes_nothing(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="a"
        )
        before = _doc(registry, doc_id)

        report = _run(registry, tmp_path)

        assert report.dry_run is True
        assert report.outcomes[WOULD_WRITE] == 1
        assert report.outcomes[WRITTEN] == 0
        assert report.by_resolved == {"widget-app": 1}
        assert report.vector_rows == {}
        assert _doc(registry, doc_id) == before

    def test_apply_writes_the_sweeps_record_marked_backfilled(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = _launch(tmp_path, "Widget_App")
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="b"
        )
        path = (
            _root(tmp_path) / encode_project_dir(str(launch)) / "sess-fake-0001.jsonl"
        )

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[WRITTEN] == 1
        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert record == {
            **_sweep_record(registry, path, _root(tmp_path)),
            BACKFILLED_KEY: True,
        }
        assert record == {
            "raw": "Widget_App",
            "resolved": "widget-app",
            "how": "normalised",
            "project_from": PROJECT_FROM_CWD,
            "v": RULE_VERSION,
            BACKFILLED_KEY: True,
        }
        assert report.by_how == {"normalised": 1}
        assert report.by_project_from == {PROJECT_FROM_CWD: 1}

    def test_the_write_adds_one_key_and_moves_nothing_else(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="c"
        )
        before = _doc(registry, doc_id)

        _run(registry, tmp_path, apply=True)

        after = _doc(registry, doc_id)
        assert after["doc_id"] == before["doc_id"] == doc_id
        assert after["content"] == before["content"]
        assert after["content_hash"] == before["content_hash"]
        assert after["updated_at"] == before["updated_at"]
        assert after["created_at"] == before["created_at"]
        added = set(after["metadata"]) - set(before["metadata"])
        assert added == {DOMAIN_RESOLUTION_KEY}
        assert {
            k: v for k, v in after["metadata"].items() if k != DOMAIN_RESOLUTION_KEY
        } == before["metadata"]
        assert "domain" not in after["metadata"]
        assert "domain" not in (after["metadata"].get("content_tags") or {})

    def test_a_second_apply_writes_nothing(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="d"
        )
        _run(registry, tmp_path, apply=True)
        once = _doc(registry, doc_id)
        calls: list[str] = []
        real_apply = backfill.apply_derived_metadata
        monkeypatch.setattr(
            backfill,
            "apply_derived_metadata",
            lambda *a, **k: calls.append(a[1]) or real_apply(*a, **k),
        )

        again = _run(registry, tmp_path, apply=True)

        assert again.outcomes[WRITTEN] == 0
        assert again.outcomes[ALREADY_RECORDED] == 1
        assert calls == []
        assert _doc(registry, doc_id) == once

    def test_a_capture_the_sweep_recorded_is_left_alone(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        _transcript(_root(tmp_path), str(_launch(tmp_path)))
        run_capture(
            registry,
            transcripts_root=_root(tmp_path),
            watermark_path=tmp_path / "wm.json",
            llm_client=FakeLLMClient([candidates_json(good_candidate())]),
        )
        [doc] = _captures(registry)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[ALREADY_RECORDED] == 1
        assert report.outcomes[WRITTEN] == 0
        assert (
            BACKFILLED_KEY
            not in _doc(registry, doc["doc_id"])["metadata"][DOMAIN_RESOLUTION_KEY]
        )

    def test_limit_caps_the_writes(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = str(_launch(tmp_path))
        for n in range(3):
            _capture_without_record(
                registry,
                tmp_path,
                monkeypatch,
                launch,
                memory_tag=f"lim{n}",
                session=f"sess-fake-lim{n}",
            )

        report = _run(registry, tmp_path, apply=True, limit=2)

        assert report.outcomes[WRITTEN] == 2
        assert report.limit_reached is True
        recorded = [
            d for d in _captures(registry) if DOMAIN_RESOLUTION_KEY in d["metadata"]
        ]
        assert len(recorded) == 2

    def test_a_limit_below_one_is_refused(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        with pytest.raises(ValueError, match="limit"):
            _run(registry, tmp_path, limit=0)


# ---------------------------------------------------------------------------
# The join to the transcript
# ---------------------------------------------------------------------------


class TestTheJoin:
    def test_a_missing_transcript_leaves_no_record(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = _launch(tmp_path)
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="e"
        )
        # Another session's transcript stays, so a join that fell back to
        # "some transcript" instead of this capture's own would find one.
        other = _capture_without_record(
            registry,
            tmp_path,
            monkeypatch,
            str(_launch(tmp_path, "gadget-app")),
            memory_tag="e2",
            session="sess-fake-other",
        )
        (
            _root(tmp_path) / encode_project_dir(str(launch)) / "sess-fake-0001.jsonl"
        ).unlink()

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[TRANSCRIPT_MISSING] == 1
        assert report.outcomes[WRITTEN] == 1
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]
        assert DOMAIN_RESOLUTION_KEY in _doc(registry, other)["metadata"]

    def test_a_capture_with_no_session_id_is_not_a_capture(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="f"
        )
        doc = _doc(registry, doc_id)
        metadata = {k: v for k, v in doc["metadata"].items() if k != "session_id"}
        put_document(
            registry.knowledge.document_store,
            None,
            doc_id,
            doc["content"],
            metadata,
            preserve_updated_at=True,
        )

        report = _run(registry, tmp_path, apply=True)

        # The sweep always writes the id, so a row without it is not one the
        # sweep shaped (#1448); it was ``transcript_missing`` before.
        assert report.outcomes[NOT_A_CAPTURE] == 1
        assert report.outcomes[TRANSCRIPT_MISSING] == 0
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]

    def test_a_subagent_transcript_reads_its_parent_sessions_project(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = _launch(tmp_path, "gadget-app")
        doc_id = _capture_without_record(
            registry,
            tmp_path,
            monkeypatch,
            str(launch),
            memory_tag="g",
            session="agent-fake-0001",
            nested_under="sess-fake-parent",
        )
        assert _doc(registry, doc_id)["metadata"]["session_id"] == "agent-fake-0001"

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[WRITTEN] == 1
        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert (record["raw"], record["project_from"]) == ("gadget-app", "cwd")

    def test_a_removed_launch_directory_reads_cwd_absent(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = _launch(tmp_path)
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="h"
        )
        launch.rmdir()

        report = _run(registry, tmp_path, apply=True)

        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert (record["raw"], record["project_from"]) == (
            "widget-app",
            PROJECT_FROM_CWD_ABSENT,
        )
        assert report.by_project_from == {PROJECT_FROM_CWD_ABSENT: 1}

    def test_a_session_with_no_project_gets_the_sweeps_none_record(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, "/home/someone", memory_tag="i"
        )

        report = _run(registry, tmp_path, apply=True)

        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == {
            "raw": None,
            "resolved": None,
            "how": NONE_HOME,
            "v": RULE_VERSION,
            BACKFILLED_KEY: True,
        }
        assert report.by_resolved == {"(none)": 1}
        assert report.by_project_from == {}

    def test_two_transcripts_that_disagree_are_ambiguous(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="j"
        )
        # The same session id under a second project directory.
        _transcript(_root(tmp_path), str(_launch(tmp_path, "gadget-app")))

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[AMBIGUOUS] == 1
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]

    def test_two_transcripts_that_agree_are_written(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = _launch(tmp_path)
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="k"
        )
        # A copy of the session nested elsewhere in the same project.
        _transcript(_root(tmp_path), str(launch), nested_under="sess-fake-elsewhere")

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[WRITTEN] == 1
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]["raw"] == (
            "widget-app"
        )

    def test_a_failing_rule_is_an_error_and_writes_nothing(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="l"
        )

        def boom(*_a: Any) -> Any:
            msg = "rule exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(capture, "session_project", boom)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[ERROR] == 1
        assert report.errored == 1
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]

    def test_a_redaction_tombstone_is_not_written(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="m"
        )
        doc = _doc(registry, doc_id)
        tombstone = {
            "session_id": doc["metadata"]["session_id"],
            "lifecycle": {"state": "archived", "deprecation_reason": "redacted"},
        }
        registry.knowledge.document_store.put(doc_id, "", tombstone)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[REDACTED] == 1
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]


# ---------------------------------------------------------------------------
# Stale rule versions
# ---------------------------------------------------------------------------


def _stamp(registry: StoreRegistry, doc_id: str, record: dict[str, Any]) -> None:
    doc = _doc(registry, doc_id)
    put_document(
        registry.knowledge.document_store,
        None,
        doc_id,
        doc["content"],
        {**doc["metadata"], DOMAIN_RESOLUTION_KEY: record},
        preserve_updated_at=True,
    )


class TestStaleVersions:
    @pytest.mark.parametrize(
        "old",
        [
            {"raw": None, "resolved": None, "how": "none_cwd_mismatch", "v": 1},
            {"raw": None, "resolved": None, "how": "none_cwd_mismatch"},
        ],
    )
    def test_a_stale_record_is_reported_and_kept_without_the_flag(
        self,
        registry: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        old: dict[str, Any],
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="n"
        )
        _stamp(registry, doc_id, old)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[STALE_VERSION] == 1
        assert report.outcomes[WRITTEN] == 0
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == old

    def test_the_flag_rewrites_a_stale_record_once(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="o"
        )
        _stamp(
            registry,
            doc_id,
            {"raw": None, "resolved": None, "how": "none_cwd_mismatch", "v": 1},
        )

        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert report.outcomes[WRITTEN] == 1
        assert report.stale_replaced == 1
        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert (record["raw"], record["v"], record[BACKFILLED_KEY]) == (
            "widget-app",
            RULE_VERSION,
            True,
        )
        again = _run(registry, tmp_path, apply=True, stale_versions=True)
        assert again.outcomes[ALREADY_RECORDED] == 1
        assert again.outcomes[WRITTEN] == 0

    def test_a_current_record_is_not_rewritten_by_the_flag(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="p"
        )
        current = {"raw": None, "resolved": None, "how": "none_home", "v": RULE_VERSION}
        _stamp(registry, doc_id, current)

        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert report.outcomes[ALREADY_RECORDED] == 1
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == current


# ---------------------------------------------------------------------------
# A sweep writing between the read and the write
# ---------------------------------------------------------------------------


class TestConcurrentSweep:
    def test_a_record_written_meanwhile_is_kept(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="q"
        )
        theirs = {"raw": "x", "resolved": "x", "how": "new", "v": RULE_VERSION}
        computed = backfill._computed_record

        def sweep_lands_meanwhile(*args: Any) -> Any:
            result = computed(*args)
            _stamp(registry, doc_id, theirs)
            return result

        monkeypatch.setattr(backfill, "_computed_record", sweep_lands_meanwhile)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[ALREADY_RECORDED] == 1
        assert report.outcomes[WRITTEN] == 0
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == theirs

    def test_a_metadata_write_meanwhile_survives_the_backfill(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The bag written is the one read just before the write, not the first."""
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="r"
        )
        computed = backfill._computed_record

        def stamp_lands_meanwhile(*args: Any) -> Any:
            result = computed(*args)
            doc = _doc(registry, doc_id)
            put_document(
                registry.knowledge.document_store,
                None,
                doc_id,
                doc["content"],
                {**doc["metadata"], "lifecycle": {"state": "superseded"}},
                preserve_updated_at=True,
            )
            return result

        monkeypatch.setattr(backfill, "_computed_record", stamp_lands_meanwhile)

        _run(registry, tmp_path, apply=True)

        metadata = _doc(registry, doc_id)["metadata"]
        assert metadata["lifecycle"] == {"state": "superseded"}
        assert metadata[DOMAIN_RESOLUTION_KEY]["raw"] == "widget-app"


# ---------------------------------------------------------------------------
# Vector rows and chunks end where a new capture's do
# ---------------------------------------------------------------------------


def _fake_vector(text: str) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    return [b / 255 for b in digest[:8]]


#: A mirrored key's value no document here carries: every vector row this
#: file embeds has diverged from its document in it, so a backfill that
#: mirrored every key (``put_document``'s mirror) would be seen repairing it.
_DIVERGENT_IMPORTANCE = 0.123


def _embed(registry: StoreRegistry, doc_id: str) -> None:
    """A vector row as an embed would leave it, then one mirrored key diverged."""
    doc = _doc(registry, doc_id)
    assert doc["metadata"].get("auto_importance") != _DIVERGENT_IMPORTANCE
    registry.knowledge.vector_store.upsert(
        doc_id,
        _fake_vector(doc["content"]),
        {
            **doc["metadata"],
            "doc_id": doc_id,
            "content": doc["content"][:200],
            "auto_importance": _DIVERGENT_IMPORTANCE,
        },
    )


class TestVectorRowsAndChunks:
    def test_an_unchunked_captures_vector_row_gains_the_record_by_key(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="s"
        )
        _embed(registry, doc_id)
        before = registry.knowledge.vector_store.get(doc_id)
        assert before is not None

        report = _run(registry, tmp_path, apply=True)

        after = registry.knowledge.vector_store.get(doc_id)
        assert after is not None
        assert after["vector"] == pytest.approx(before["vector"])
        assert (
            after["metadata"][DOMAIN_RESOLUTION_KEY]
            == (_doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY])
        )
        assert {
            k: v for k, v in after["metadata"].items() if k != DOMAIN_RESOLUTION_KEY
        } == before["metadata"]
        assert report.vector_rows == {"synced": 1}

    def test_an_unembedded_capture_reports_no_vector_row(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="t"
        )
        report = _run(registry, tmp_path, apply=True)
        assert report.vector_rows == {"absent": 1}

    def test_a_chunked_capture_records_on_the_parent_only(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        """A long capture written through the sweep's seam, as it stores one."""
        _transcript(_root(tmp_path), str(_launch(tmp_path)))
        text = "\n\n".join(f"Paragraph {n}. " + "word " * 300 for n in range(8))
        doc_id = capture.capture_doc_id(SOURCE, text)
        sync_records(
            registry,
            [
                SyncRecord(
                    doc_id=doc_id,
                    source_key="session/sess-fake-0001#0",
                    content=text,
                    handler_metadata={"session_id": "sess-fake-0001"},
                )
            ],
            source_system=SOURCE,
            id_prefix=PREFIX,
            root_label="test",
            requested_by="test",
            detect_moves=False,
        )
        parent = _doc(registry, doc_id)
        assert parent["metadata"]["chunk_count"] > 1
        chunk_ids = [
            chunk_doc_id(doc_id, i) for i in range(parent["metadata"]["chunk_count"])
        ]
        chunks_before = [_doc(registry, c) for c in chunk_ids]

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[WRITTEN] == 1
        assert report.captures_scanned == 1
        assert report.vector_rows == {VECTOR_CHUNKED: 1}
        assert DOMAIN_RESOLUTION_KEY in _doc(registry, doc_id)["metadata"]
        assert [_doc(registry, c) for c in chunk_ids] == chunks_before


# ---------------------------------------------------------------------------
# Nothing served changes
# ---------------------------------------------------------------------------


INTENT = "frobnicator schema migration before the web tier boots"


class _PinnedClock(datetime):
    @classmethod
    def now(cls, tz: Any = None) -> datetime:  # noqa: ARG003 - one fixed instant
        return datetime(2027, 1, 1, tzinfo=UTC)


_DISTINCT_MEMORIES = (
    (
        "The frobnicator schema migration must run before the web tier boots, or "
        "the boot probe fails with a missing-table error in the deploy playbook."
    ),
    (
        "Rotate the gizmo cache key whenever the frobnicator schema changes; a "
        "stale key serves rows from the previous migration until it expires."
    ),
    (
        "The web tier health check reads the migration ledger, so a skipped "
        "frobnicator step shows up as a failed readiness probe, not a crash."
    ),
)


def _pack_view(registry: StoreRegistry) -> list[tuple[Any, ...]]:
    pack = build_pack_builder(registry, surface="test").build(
        INTENT, clearance="internal", session_id=None
    )
    return [
        (
            item.item_id,
            item.rank,
            item.relevance_score,
            item.excerpt,
            item.strategy_source,
            repr(sorted(item.metadata.items())),
            repr(sorted(item.score_breakdown.items())),
        )
        for item in pack.items
    ]


class TestNothingServedChanges:
    def test_packs_are_identical_before_and_after_apply(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = str(_launch(tmp_path))
        doc_ids = [
            _capture_without_record(
                registry,
                tmp_path,
                monkeypatch,
                launch,
                memory_tag=f"pack{n}",
                memory=memory,
                session=f"sess-fake-pack{n}",
            )
            for n, memory in enumerate(_DISTINCT_MEMORIES)
        ]
        for doc_id in doc_ids:
            _embed(registry, doc_id)
        registry._embedding_fn_cache = _fake_vector  # type: ignore[attr-defined]
        # One pinned clock: recency decay reads "now", so two builds apart in
        # time would differ in the last digits of every score.
        monkeypatch.setattr(strategies, "datetime", _PinnedClock)
        before = _pack_view(registry)
        assert {row[0] for row in before} >= set(doc_ids)
        # Both document axes serve: the semantic one reads the vector rows
        # the backfill mirrors the record onto.
        assert {row[4] for row in before} == {"keyword", "semantic"}

        report = _run(registry, tmp_path, apply=True)
        assert report.outcomes[WRITTEN] == 3

        assert _pack_view(registry) == before


# ---------------------------------------------------------------------------
# --apply changes one key on each row, and says what it refused
# ---------------------------------------------------------------------------


def _changed_keys(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


class TestOneKeyOnly:
    def test_a_divergent_vector_row_keeps_its_divergence(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """An archive that reached only the document row stays unmirrored."""
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="dv"
        )
        _embed(registry, doc_id)
        doc = _doc(registry, doc_id)
        registry.knowledge.document_store.put(
            doc_id,
            doc["content"],
            {**doc["metadata"], "lifecycle": {"state": "archived"}},
            preserve_updated_at=True,
        )
        vector_store = registry.knowledge.vector_store
        before = vector_store.get(doc_id)
        doc_before = _doc(registry, doc_id)
        assert before is not None
        assert "lifecycle" not in before["metadata"]

        report = _run(registry, tmp_path, apply=True)

        after = vector_store.get(doc_id)
        assert after is not None
        assert _changed_keys(before["metadata"], after["metadata"]) == [
            DOMAIN_RESOLUTION_KEY
        ]
        assert after["metadata"]["auto_importance"] == _DIVERGENT_IMPORTANCE
        assert _changed_keys(
            doc_before["metadata"], _doc(registry, doc_id)["metadata"]
        ) == [DOMAIN_RESOLUTION_KEY]
        assert report.outcomes[WRITTEN] == 1
        assert report.vector_rows == {"synced": 1}

    def test_a_redaction_landing_before_the_write_is_redacted_not_error(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Inside the gap the tombstone guard refuses the write: ``redacted``."""
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="rb"
        )
        _embed(registry, doc_id)
        vector_before = registry.knowledge.vector_store.get(doc_id)
        real_put = derived_metadata.put_document

        def redaction_lands_first(store: Any, *args: Any, **kwargs: Any) -> Any:
            session_id = store.get(doc_id)["metadata"]["session_id"]
            store.put(doc_id, "", {"session_id": session_id, **_TOMBSTONE})
            return real_put(store, *args, **kwargs)

        monkeypatch.setattr(derived_metadata, "put_document", redaction_lands_first)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[REDACTED] == 1
        assert report.outcomes[ERROR] == 0
        assert report.errored == 0
        after = _doc(registry, doc_id)
        assert after["content"] == ""
        assert DOMAIN_RESOLUTION_KEY not in after["metadata"]
        assert registry.knowledge.vector_store.get(doc_id) == vector_before
        assert report.vector_rows == {}

    def test_a_redaction_before_the_re_read_is_redacted(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="rr"
        )
        computed = backfill._computed_record

        def redaction_lands_meanwhile(*args: Any) -> Any:
            result = computed(*args)
            session_id = _doc(registry, doc_id)["metadata"]["session_id"]
            registry.knowledge.document_store.put(
                doc_id, "", {"session_id": session_id, **_TOMBSTONE}
            )
            return result

        monkeypatch.setattr(backfill, "_computed_record", redaction_lands_meanwhile)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[REDACTED] == 1
        assert report.errored == 0
        assert DOMAIN_RESOLUTION_KEY not in _doc(registry, doc_id)["metadata"]

    def test_a_row_deleted_before_the_re_read_is_vanished(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="vn"
        )
        computed = backfill._computed_record

        def row_deleted_meanwhile(*args: Any) -> Any:
            result = computed(*args)
            registry.knowledge.document_store.delete(doc_id)
            return result

        monkeypatch.setattr(backfill, "_computed_record", row_deleted_meanwhile)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[VANISHED] == 1
        assert registry.knowledge.document_store.get(doc_id) is None


_TOMBSTONE = {"lifecycle": {"state": "archived", "deprecation_reason": "redacted"}}


# ---------------------------------------------------------------------------
# Temp-directory sessions and records that would get worse
# ---------------------------------------------------------------------------


class TestEphemeral:
    def test_a_temp_dir_session_gets_no_record(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry,
            tmp_path,
            monkeypatch,
            "/tmp/tmpab12cd34",  # noqa: S108 - a synthetic path, never opened
            memory_tag="tmp",
            session="sess-fake-tmp1",
        )
        monkeypatch.setattr(backfill, "is_ephemeral_project", _REAL_IS_EPHEMERAL)
        before = _doc(registry, doc_id)

        dry = _run(registry, tmp_path)
        report = _run(registry, tmp_path, apply=True)

        assert dry.outcomes[EPHEMERAL] == 1
        assert report.outcomes[EPHEMERAL] == 1
        assert report.outcomes[WRITTEN] == 0
        assert report.by_how == {}
        assert _doc(registry, doc_id) == before

    def test_a_session_with_durable_and_temp_transcripts_is_refused(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The id cannot say which transcript the capture came from."""
        launch = _launch(tmp_path)
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="dur"
        )
        _transcript(_root(tmp_path), str(launch), project_dir="-tmp-tmpab12cd34")
        monkeypatch.setattr(
            backfill,
            "is_ephemeral_project",
            lambda path, root: path.relative_to(root).parts[0].startswith("-tmp-tmp"),
        )
        before = _doc(registry, doc_id)

        report = _run(registry, tmp_path, apply=True)

        assert report.outcomes[WRITTEN] == 0
        assert report.outcomes[AMBIGUOUS] == 1
        assert _doc(registry, doc_id) == before


class TestStaleKept:
    _CAPTURE_TIME: ClassVar[dict[str, Any]] = {
        "raw": "widget-app",
        "resolved": "widget-app",
        "how": "alias",
        "project_from": PROJECT_FROM_CWD,
        "v": 1,
    }

    def _stale_capture_with_removed_launch(
        self,
        registry: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        existing: dict[str, Any],
    ) -> str:
        launch = _launch(tmp_path)
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(launch), memory_tag="sk"
        )
        _stamp(registry, doc_id, existing)
        launch.rmdir()
        return doc_id

    def test_a_capture_time_record_is_kept_over_cwd_absent(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = self._stale_capture_with_removed_launch(
            registry, tmp_path, monkeypatch, dict(self._CAPTURE_TIME)
        )

        dry = _run(registry, tmp_path, stale_versions=True)
        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert dry.outcomes[STALE_KEPT] == 1
        assert report.outcomes[STALE_KEPT] == 1
        assert report.outcomes[WRITTEN] == 0
        assert report.stale_replaced == 0
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == (
            self._CAPTURE_TIME
        )

    @pytest.mark.parametrize("marker", ["true", 1, False, None])
    def test_only_a_literal_true_marks_a_record_backfilled(
        self,
        registry: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        marker: object,
    ) -> None:
        existing = {**self._CAPTURE_TIME, BACKFILLED_KEY: marker}
        doc_id = self._stale_capture_with_removed_launch(
            registry, tmp_path, monkeypatch, existing
        )

        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert report.outcomes[STALE_KEPT] == 1
        assert report.outcomes[WRITTEN] == 0
        assert _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY] == existing

    def test_a_backfilled_stale_record_is_rewritten_even_to_cwd_absent(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        existing = {**self._CAPTURE_TIME, BACKFILLED_KEY: True}
        doc_id = self._stale_capture_with_removed_launch(
            registry, tmp_path, monkeypatch, existing
        )

        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert report.outcomes[WRITTEN] == 1
        assert report.stale_replaced == 1
        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert (record["project_from"], record["v"]) == (
            PROJECT_FROM_CWD_ABSENT,
            RULE_VERSION,
        )

    def test_a_capture_time_record_is_rewritten_when_the_launch_dir_exists(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        doc_id = _capture_without_record(
            registry, tmp_path, monkeypatch, str(_launch(tmp_path)), memory_tag="ske"
        )
        _stamp(registry, doc_id, dict(self._CAPTURE_TIME))

        report = _run(registry, tmp_path, apply=True, stale_versions=True)

        assert report.outcomes[WRITTEN] == 1
        record = _doc(registry, doc_id)["metadata"][DOMAIN_RESOLUTION_KEY]
        assert record["project_from"] == PROJECT_FROM_CWD


# ---------------------------------------------------------------------------
# A whole-store row diff: only domain_resolution moves, on both stores
# ---------------------------------------------------------------------------


def _rows(db: Path, table: str, key: str) -> dict[str, dict[str, Any]]:
    con = sqlite3.connect(db)
    try:
        con.row_factory = sqlite3.Row
        query = f"select * from {table}"  # noqa: S608 - a fixed table name
        return {row[key]: dict(row) for row in con.execute(query)}
    finally:
        con.close()


def _row_changes(
    before: dict[str, dict[str, Any]],
    after: dict[str, dict[str, Any]],
    *,
    ignore: frozenset[str] = frozenset(),
) -> dict[str, tuple[list[str], list[str]]]:
    """Per changed row: ``(changed columns, changed metadata keys)``."""
    assert set(before) == set(after)
    changes = {}
    for row_id, old in before.items():
        new = after[row_id]
        columns = sorted(c for c in old if old[c] != new[c] and c not in ignore)
        if not columns:
            continue
        keys = _changed_keys(
            json.loads(old["metadata_json"]), json.loads(new["metadata_json"])
        )
        changes[row_id] = (columns, keys)
    return changes


class TestWholeStoreRowDiff:
    def test_apply_moves_only_domain_resolution_on_either_store(
        self, registry: StoreRegistry, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        launch = str(_launch(tmp_path))
        ds = registry.knowledge.document_store
        vs = registry.knowledge.vector_store
        names = [
            "plain_embedded",
            "plain_unembedded",
            "superseded",
            "successor",
            "noise",
            "archived_doc_only",
            "shadow_tagged",
            "labelled",
            "tombstone",
        ]
        ids = {
            name: _capture_without_record(
                registry,
                tmp_path,
                monkeypatch,
                launch,
                memory_tag=f"rd{n}",
                session=f"sess-fake-rd{n}",
            )
            for n, name in enumerate(names)
        }
        extras: dict[str, dict[str, Any]] = {
            "superseded": {
                "lifecycle": {"state": "superseded", "superseded_by": ids["successor"]}
            },
            "successor": {"updates_doc_id": ids["superseded"]},
            "noise": {
                "content_tags": {"signal_quality": "noise", "domain": "widget-app"},
                "auto_importance": 0.1,
            },
            "shadow_tagged": {
                "content_tags_shadow": {"domain": "gadget-app"},
                "data_classification": {
                    "sensitivity": "internal",
                    "classified_by": ["synthetic"],
                },
            },
            "labelled": {"labels": ["synthetic-label"]},
        }
        for name, extra in extras.items():
            doc = _doc(registry, ids[name])
            put_document(
                ds,
                vs,
                ids[name],
                doc["content"],
                {**doc["metadata"], **extra},
                preserve_updated_at=True,
            )
        embedded = {
            ids[name]
            for name in (
                "plain_embedded",
                "superseded",
                "noise",
                "archived_doc_only",
                "labelled",
            )
        }
        for doc_id in embedded:
            _embed(registry, doc_id)
        # Archived on the document only, after the embed: a divergent row.
        archived = _doc(registry, ids["archived_doc_only"])
        ds.put(
            ids["archived_doc_only"],
            archived["content"],
            {**archived["metadata"], "lifecycle": {"state": "archived"}},
            preserve_updated_at=True,
        )
        tombstone_session = _doc(registry, ids["tombstone"])["metadata"]["session_id"]
        ds.put(ids["tombstone"], "", {"session_id": tombstone_session, **_TOMBSTONE})
        # A chunked capture, through the sweep's seam.
        _transcript(_root(tmp_path), launch, session="sess-fake-rdchunk")
        text = "\n\n".join(f"Paragraph {n}. " + "word " * 300 for n in range(8))
        parent = capture.capture_doc_id(SOURCE, text)
        sync_records(
            registry,
            [
                SyncRecord(
                    doc_id=parent,
                    source_key="session/sess-fake-rdchunk#0",
                    content=text,
                    handler_metadata={"session_id": "sess-fake-rdchunk"},
                )
            ],
            source_system=SOURCE,
            id_prefix=PREFIX,
            root_label="test",
            requested_by="test",
            detect_moves=False,
        )
        # Not a capture, though its session_id matches a transcript.
        put_document(
            ds,
            vs,
            "note:synthetic-other",
            "An unrelated note.",
            {"session_id": "sess-fake-rd0"},
            preserve_updated_at=False,
        )
        _embed(registry, "note:synthetic-other")
        stores = tmp_path / "stores"
        docs_before = _rows(stores / "documents.db", "documents", "doc_id")
        vectors_before = _rows(stores / "vectors.db", "vectors", "item_id")
        assert len([d for d in docs_before if d.startswith(f"{parent}")]) > 2

        report = _run(registry, tmp_path, apply=True)

        docs_after = _rows(stores / "documents.db", "documents", "doc_id")
        vectors_after = _rows(stores / "vectors.db", "vectors", "item_id")
        written = {ids[n] for n in names if n != "tombstone"} | {parent}
        one_key = (["metadata_json"], [DOMAIN_RESOLUTION_KEY])
        assert _row_changes(docs_before, docs_after) == dict.fromkeys(written, one_key)
        # The SQLite vector upsert is INSERT OR REPLACE over a row whose
        # ``created_at`` defaults to the current second, so that column moves
        # whenever the clock ticks between embed and apply. Nothing reads it.
        assert _row_changes(
            vectors_before, vectors_after, ignore=frozenset({"created_at"})
        ) == dict.fromkeys(embedded, one_key)
        assert report.outcomes[WRITTEN] == len(written)
        assert report.outcomes[REDACTED] == 1
        assert report.captures_scanned == len(written) + 1
        assert report.vector_rows == {
            "synced": len(embedded),
            "absent": len(written) - len(embedded) - 1,
            VECTOR_CHUNKED: 1,
        }
