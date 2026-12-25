"""Session capture records which project a memory came from, and nothing else.

The sweep adds ``metadata["domain_resolution"]`` to each capture it writes:
the project the session ran in, resolved through the same resolver and
vocabulary a trace's ``context.domain`` goes through. ``domain`` and
``content_tags`` are untouched, and no reader consults the record. Every
project, path and name here is invented.
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Any

import pytest

import trellis.ops.domain_resolution as resolution_mod
from trellis.core.hashing import content_hash
from trellis.ops.domain_resolution import (
    DOMAIN_RESOLUTION_KEY,
    clear_domain_vocabulary_cache,
)
from trellis.retrieve.servable import strip_non_servable
from trellis.retrieve.strategies import _passes_domain_scope
from trellis.schemas.enums import TraceSource
from trellis.schemas.pack import PackItem
from trellis.schemas.trace import Trace, TraceContext
from trellis.stores.registry import StoreRegistry
from trellis_workers.session_capture import capture, project
from trellis_workers.session_capture.capture import run_capture
from trellis_workers.session_capture.project import (
    NONE_CONTAINER,
    NONE_CWD_MISMATCH,
    NONE_HOME,
    NONE_MOUNT,
    NONE_NO_CWD,
    PROJECT_FROM_CWD,
    PROJECT_FROM_CWD_ABSENT,
    PROJECT_FROM_WORKTREE,
    RULE_VERSION,
    SessionProject,
    encode_project_dir,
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

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def registry(tmp_path: Path) -> StoreRegistry:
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


def _with_cwd(record: dict[str, Any], cwd: str | None) -> dict[str, Any]:
    if cwd is not None:
        record["cwd"] = cwd
    return record


def _session(root: Path, cwd: str | None, *, project_dir: str | None = None) -> Path:
    """An error session (capture-mandatory) whose records carry ``cwd``.

    The project directory is named the way Claude Code names it, from the
    cwd, unless ``project_dir`` overrides it.
    """
    directory = project_dir or (encode_project_dir(cwd) if cwd else "-nowhere")
    path = root / directory / "sess-fake-0001.jsonl"
    write_transcript(
        path,
        [
            _with_cwd(user_turn("run the deploy"), cwd),
            _with_cwd(assistant_turn("running the migration", "Bash"), cwd),
            _with_cwd(tool_result_turn(is_error=True), cwd),
        ],
    )
    return path


def _sweep(registry: StoreRegistry, tmp_path: Path, *, wm: str = "wm.json") -> Any:
    return run_capture(
        registry,
        transcripts_root=tmp_path / "projects",
        watermark_path=tmp_path / wm,
        llm_client=FakeLLMClient([candidates_json(good_candidate())]),
    )


def _captures(registry: StoreRegistry) -> list[dict[str, Any]]:
    docs = registry.knowledge.document_store.list_documents(limit=1000)
    return [d for d in docs if d["doc_id"].startswith("capture:claude-code:")]


# ---------------------------------------------------------------------------
# Where the project comes from
# ---------------------------------------------------------------------------


class TestSessionProject:
    def test_encoding_matches_the_claude_code_directory_name(self) -> None:
        assert encode_project_dir("/srv/x/widget-app") == "-srv-x-widget-app"
        assert encode_project_dir("/a/b.c/d_e") == "-a-b-c-d-e"

    def test_the_launch_directory_names_the_project(self, tmp_path: Path) -> None:
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        root = tmp_path / "projects"
        path = _session(root, str(launch))
        assert session_project(path, root) == SessionProject(
            "widget-app", PROJECT_FROM_CWD
        )

    def test_a_cwd_below_the_launch_directory_reads_the_launch_directory(
        self, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "widget-app"
        (launch / "src").mkdir(parents=True)
        root = tmp_path / "projects"
        path = _session(
            root, str(launch / "src"), project_dir=encode_project_dir(str(launch))
        )
        assert session_project(path, root).name == "widget-app"

    def test_a_subagent_transcript_reads_the_first_path_part(
        self, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        root = tmp_path / "projects"
        directory = encode_project_dir(str(launch))
        path = root / directory / "sess-parent" / "subagents" / "agent-a1.jsonl"
        write_transcript(path, [_with_cwd(user_turn("go"), str(launch))])
        assert session_project(path, root).name == "widget-app"

    def test_a_hyphenated_name_is_kept_whole(self, tmp_path: Path) -> None:
        """Decoding the directory name would split ``widget-app`` at the hyphen."""
        launch = tmp_path / "widget-app"
        launch.mkdir()
        root = tmp_path / "projects"
        assert session_project(_session(root, str(launch)), root).name == "widget-app"

    def test_no_cwd_records_none(self, tmp_path: Path) -> None:
        root = tmp_path / "projects"
        path = _session(root, None)
        assert session_project(path, root) == SessionProject(None, NONE_NO_CWD)

    def test_a_cwd_that_does_not_match_the_directory_records_none(
        self, tmp_path: Path
    ) -> None:
        root = tmp_path / "projects"
        path = _session(root, "/srv/x/widget-app", project_dir="-srv-y-other-app")
        assert session_project(path, root) == SessionProject(None, NONE_CWD_MISMATCH)

    @pytest.mark.parametrize(
        "cwd",
        [
            "/",
            "/root",
            "/home/someone",
            "/Users/someone",
            "/home",
            "/mnt/c/Users/someone",
            "/var/home/someone",
            "/export/home/someone",
            "/srv/x/HOME/someone",
        ],
    )
    def test_a_home_directory_records_none(self, tmp_path: Path, cwd: str) -> None:
        root = tmp_path / "projects"
        found = session_project(_session(root, cwd), root)
        assert found.name is None
        assert found.source in {NONE_HOME, NONE_CONTAINER}

    def test_the_sweeps_own_home_records_none(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        home = tmp_path / "custom-home"
        home.mkdir()
        monkeypatch.setattr(project.Path, "home", classmethod(lambda _cls: home))
        root = tmp_path / "projects"
        assert session_project(_session(root, str(home)), root) == SessionProject(
            None, NONE_HOME
        )

    @pytest.mark.parametrize("cwd", ["/mnt/disk1", "/media/disk1", "/Volumes/disk1"])
    def test_a_mount_point_records_none(self, tmp_path: Path, cwd: str) -> None:
        root = tmp_path / "projects"
        assert session_project(_session(root, cwd), root) == SessionProject(
            None, NONE_MOUNT
        )

    @pytest.mark.parametrize("name", ["projects", "src", "Desktop", "repos"])
    def test_a_container_directory_records_none(
        self, tmp_path: Path, name: str
    ) -> None:
        root = tmp_path / "projects-root"
        found = session_project(_session(root, f"/srv/x/{name}"), root)
        assert found == SessionProject(None, NONE_CONTAINER)

    def test_a_claude_worktree_reads_the_repository(self, tmp_path: Path) -> None:
        launch = tmp_path / "widget-app" / ".claude" / "worktrees" / "fix-branch"
        root = tmp_path / "projects"
        assert session_project(_session(root, str(launch)), root) == SessionProject(
            "widget-app", PROJECT_FROM_WORKTREE
        )

    def test_a_linked_worktree_reads_its_main_repository(self, tmp_path: Path) -> None:
        repo = tmp_path / "code" / "widget-app"
        (repo / ".git" / "worktrees" / "fix-branch").mkdir(parents=True)
        launch = tmp_path / "trees" / "fix-branch"
        launch.mkdir(parents=True)
        (launch / ".git").write_text(
            f"gitdir: {repo / '.git' / 'worktrees' / 'fix-branch'}\n"
        )
        root = tmp_path / "projects"
        assert session_project(_session(root, str(launch)), root) == SessionProject(
            "widget-app", PROJECT_FROM_WORKTREE
        )

    @pytest.mark.parametrize(
        ("gitdir", "repo_name"),
        [
            ("../.git/worktrees/wt", "repo1"),
            ("../../repo2/.git/worktrees/wt2", "repo2"),
        ],
    )
    def test_a_relative_gitdir_is_read_from_the_worktree(
        self, tmp_path: Path, gitdir: str, repo_name: str
    ) -> None:
        if repo_name == "repo1":
            launch = tmp_path / "repo1" / "wt"  # a worktree inside its repo
        else:
            launch = tmp_path / "trees" / "wt2"
        launch.mkdir(parents=True)
        (launch / ".git").write_text(f"gitdir: {gitdir}\n")
        root = tmp_path / "projects"
        assert session_project(_session(root, str(launch)), root) == SessionProject(
            repo_name, PROJECT_FROM_WORKTREE
        )

    def test_a_fifo_where_the_git_file_sits_does_not_block(
        self, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        os.mkfifo(launch / ".git")
        root = tmp_path / "projects"
        path = _session(root, str(launch))
        found: list[SessionProject] = []
        worker = threading.Thread(
            target=lambda: found.append(session_project(path, root)), daemon=True
        )
        worker.start()
        worker.join(timeout=5)
        if worker.is_alive():
            # Unblock the reader so the test process can exit, then fail.
            fd = os.open(launch / ".git", os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
            pytest.fail("session_project blocked on a FIFO at <launch>/.git")
        assert found == [SessionProject("widget-app", PROJECT_FROM_CWD)]

    def test_a_symlink_to_a_gitdir_file_reads_the_repository(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "code" / "widget-app"
        (repo / ".git" / "worktrees" / "fix-branch").mkdir(parents=True)
        real = tmp_path / "elsewhere" / "fix-branch.git"
        real.parent.mkdir()
        real.write_text(f"gitdir: {repo / '.git' / 'worktrees' / 'fix-branch'}\n")
        launch = tmp_path / "trees" / "fix-branch"
        launch.mkdir(parents=True)
        (launch / ".git").symlink_to(real)
        root = tmp_path / "projects"
        assert session_project(_session(root, str(launch)), root) == SessionProject(
            "widget-app", PROJECT_FROM_WORKTREE
        )

    @staticmethod
    def _run_unblocked(path: Path, root: Path, fifo: Path) -> list[SessionProject]:
        found: list[SessionProject] = []
        worker = threading.Thread(
            target=lambda: found.append(session_project(path, root)), daemon=True
        )
        worker.start()
        worker.join(timeout=5)
        if worker.is_alive():
            # Unblock the reader so the test process can exit, then fail.
            fd = os.open(fifo, os.O_WRONLY | os.O_NONBLOCK)
            os.close(fd)
            pytest.fail("session_project blocked on a FIFO behind <launch>/.git")
        return found

    def test_a_symlink_to_a_fifo_does_not_block(self, tmp_path: Path) -> None:
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        fifo = tmp_path / "pipe"
        os.mkfifo(fifo)
        (launch / ".git").symlink_to(fifo)
        root = tmp_path / "projects"
        found = self._run_unblocked(_session(root, str(launch)), root, fifo)
        assert found == [SessionProject("widget-app", PROJECT_FROM_CWD)]

    def test_a_fifo_swapped_in_after_the_stat_does_not_block(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The ``stat`` saw a regular file; the ``open`` meets a FIFO."""
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        git_file = launch / ".git"
        os.mkfifo(git_file)
        regular = tmp_path / "regular"
        regular.write_text("not a gitdir\n")
        real_stat = os.stat

        def stale_stat(target: Any, *args: Any, **kwargs: Any) -> os.stat_result:
            if os.fspath(target) == os.fspath(git_file):
                return real_stat(regular)
            return real_stat(target, *args, **kwargs)

        monkeypatch.setattr(project.os, "stat", stale_stat)
        root = tmp_path / "projects"
        found = self._run_unblocked(_session(root, str(launch)), root, git_file)
        assert found == [SessionProject("widget-app", PROJECT_FROM_CWD)]

    def test_a_relative_cwd_is_refused(self, tmp_path: Path) -> None:
        root = tmp_path / "projects"
        path = _session(root, "widget-app", project_dir="widget-app")
        assert session_project(path, root) == SessionProject(None, NONE_NO_CWD)

    def test_a_vanished_launch_directory_is_marked(self, tmp_path: Path) -> None:
        root = tmp_path / "projects"
        gone = tmp_path / "gone" / "widget-app"
        assert session_project(_session(root, str(gone)), root) == SessionProject(
            "widget-app", PROJECT_FROM_CWD_ABSENT
        )


# ---------------------------------------------------------------------------
# The sweep records it, and changes nothing else
# ---------------------------------------------------------------------------


class TestSweepRecords:
    @pytest.fixture(autouse=True)
    def _launch_dirs_are_not_ephemeral(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """Keep the sweep from skipping these sessions as throwaway.

        Each launch directory is under ``tmp_path``, and the sweep skips a
        session whose project directory encodes a path under the system temp
        root. On CI ``tmp_path`` is under ``/tmp``, so without this every
        session here is skipped before a capture is written.
        """
        monkeypatch.setattr(
            "trellis_workers.session_capture.capture.is_ephemeral_project",
            lambda _path, _root: False,
        )

    def test_a_capture_records_its_project_and_keeps_domain_unset(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "Widget_App"
        launch.mkdir(parents=True)
        _session(tmp_path / "projects", str(launch))

        report = _sweep(registry, tmp_path)

        assert report.memories_written == 1
        [doc] = _captures(registry)
        metadata = doc["metadata"]
        assert metadata[DOMAIN_RESOLUTION_KEY] == {
            "raw": "Widget_App",
            "resolved": "widget-app",
            "how": "normalised",
            "project_from": PROJECT_FROM_CWD,
            "v": RULE_VERSION,
        }
        assert "domain" not in metadata
        assert "domain" not in (metadata.get("content_tags") or {})

    def test_an_alias_resolves_through_the_shared_vocabulary(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "widgetz"
        launch.mkdir(parents=True)
        _session(tmp_path / "projects", str(launch))
        _sweep(registry, tmp_path)
        [doc] = _captures(registry)
        record = doc["metadata"][DOMAIN_RESOLUTION_KEY]
        assert (record["resolved"], record["how"]) == ("widget-app", "alias")

    def test_a_session_with_no_project_records_an_explicit_none(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        _session(tmp_path / "projects", "/home/someone")
        _sweep(registry, tmp_path)
        [doc] = _captures(registry)
        assert doc["metadata"][DOMAIN_RESOLUTION_KEY] == {
            "raw": None,
            "resolved": None,
            "how": NONE_HOME,
            "v": RULE_VERSION,
        }

    @pytest.mark.parametrize(
        ("module", "target"),
        [
            (resolution_mod, "read_domain_vocabulary"),
            (resolution_mod, "resolve_domain"),
            (capture, "session_project"),
        ],
    )
    def test_a_raising_resolver_neither_fails_nor_skips_the_write(
        self,
        registry: StoreRegistry,
        tmp_path: Path,
        monkeypatch: pytest.MonkeyPatch,
        module: Any,
        target: str,
    ) -> None:
        def boom(*_a: Any, **_k: Any) -> Any:
            msg = "resolver exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(module, target, boom)
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        _session(tmp_path / "projects", str(launch))

        report = _sweep(registry, tmp_path)

        assert report.memories_written == 1
        assert report.sessions_errored == 0
        [doc] = _captures(registry)
        assert DOMAIN_RESOLUTION_KEY not in doc["metadata"]

    def test_the_record_changes_neither_content_nor_its_hash(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        launch = tmp_path / "code" / "widget-app"
        launch.mkdir(parents=True)
        _session(tmp_path / "projects", str(launch))
        _sweep(registry, tmp_path)
        [doc] = _captures(registry)
        assert doc["content_hash"] == content_hash(doc["content"])
        assert doc["doc_id"] == capture.capture_doc_id("claude-code", doc["content"])
        assert "widget-app" not in doc["content"]

    def test_a_reput_keeps_the_first_record_and_its_clock(
        self, registry: StoreRegistry, tmp_path: Path
    ) -> None:
        """The same memory from a second project is the same row: unchanged."""
        first = tmp_path / "code" / "widget-app"
        second = tmp_path / "code" / "gadget-app"
        first.mkdir(parents=True)
        second.mkdir(parents=True)
        _session(tmp_path / "projects", str(first))
        _sweep(registry, tmp_path)
        [before] = _captures(registry)

        _session(tmp_path / "projects2", str(second))
        report = run_capture(
            registry,
            transcripts_root=tmp_path / "projects2",
            watermark_path=tmp_path / "wm2.json",
            llm_client=FakeLLMClient([candidates_json(good_candidate())]),
        )

        assert report.memories_skipped_unchanged == 1
        [after] = _captures(registry)
        assert after["metadata"][DOMAIN_RESOLUTION_KEY]["raw"] == "widget-app"
        assert after["metadata"] == before["metadata"]
        assert after["updated_at"] == before["updated_at"]


# ---------------------------------------------------------------------------
# No reader sees it
# ---------------------------------------------------------------------------


_RECORD = {"raw": "gadget-app", "resolved": "gadget-app", "how": "exact"}


class TestNoReaderSeesIt:
    def test_the_record_never_reaches_a_pack_item(self) -> None:
        item = PackItem(
            item_id="capture:claude-code:x",
            item_type="document",
            excerpt="body",
            metadata={"session_id": "s", DOMAIN_RESOLUTION_KEY: _RECORD},
        )
        [served] = strip_non_servable([item])
        assert DOMAIN_RESOLUTION_KEY not in served.metadata
        assert served.metadata == {"session_id": "s"}

    @pytest.mark.parametrize("asked", ["widget-app", "gadget-app"])
    def test_domain_scoping_ignores_the_record(self, asked: str) -> None:
        """A domain-less capture passes every scope, whatever it recorded."""
        assert _passes_domain_scope({DOMAIN_RESOLUTION_KEY: _RECORD}, asked)
        assert _passes_domain_scope({}, asked)


class TestVocabularyFailureIsCached:
    """A broken vocabulary read is read and logged once per TTL window."""

    def test_one_read_and_one_traceback_per_window(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from structlog.testing import capture_logs

        calls: list[object] = []

        def boom(reg: object) -> Any:
            calls.append(reg)
            msg = "vocabulary exploded"
            raise RuntimeError(msg)

        monkeypatch.setattr(resolution_mod, "read_domain_vocabulary", boom)
        with capture_logs() as logs:
            for _ in range(5):
                assert resolution_mod.domain_resolution_record(registry, "x") is None
        assert len(calls) == 1
        warnings = [e for e in logs if e["log_level"] == "warning"]
        assert [e["event"] for e in warnings] == [
            "domain_resolution.vocabulary_read_failed"
        ]

    def test_the_window_expires(
        self, registry: StoreRegistry, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        calls: list[object] = []

        def boom(reg: object) -> Any:
            calls.append(reg)
            msg = "vocabulary exploded"
            raise RuntimeError(msg)

        clock = [1000.0]
        monkeypatch.setattr(resolution_mod, "read_domain_vocabulary", boom)
        monkeypatch.setattr(resolution_mod.time, "monotonic", lambda: clock[0])
        resolution_mod.domain_resolution_record(registry, "x")
        clock[0] += resolution_mod.VOCABULARY_TTL_SECONDS + 1
        resolution_mod.domain_resolution_record(registry, "x")
        assert len(calls) == 2
