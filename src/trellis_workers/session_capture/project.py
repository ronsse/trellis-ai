"""Which project a captured session ran in, recorded and never applied.

A memory the sweep distils carries no ``domain``. Whether to stamp one is a
serving decision that is not taken here; this module only records, under
``metadata["domain_resolution"]``, the project the session ran in and how it
resolves against the deployment's domain vocabulary, so that decision can
later be measured. No reader consults the record: it is stripped at the
serving boundary (:mod:`trellis.retrieve.servable`) and domain scoping reads
``domain`` alone.

**Where the project comes from.** Claude Code writes a session to
``<root>/<project-dir>/<session>.jsonl``, where ``<project-dir>`` is the
session's launch directory with every character other than an ASCII letter or
digit replaced by ``-`` (:func:`encode_project_dir`). That encoding cannot be
reversed: ``-srv-widget-app`` is ``/srv/widget-app`` or ``/srv/widget/app``.
So the name is read from the ``cwd`` field the transcript's records carry, and
trusted only once one of its ancestors (or the cwd itself) encodes to exactly
the project directory, which is then the launch directory. ``raw`` is that
directory's last component: a project name, never a path, so no user name
from the rest of the path is stored.

**Sessions that name no project** record ``raw: None, resolved: None`` and a
``how`` that says why. The rule is conservative, a structural check of the
path and never a reading of the content:

* :data:`NONE_NO_CWD`: no record carries a usable ``cwd``.
* :data:`NONE_CWD_MISMATCH`: no ancestor of the cwd encodes to the directory.
* :data:`NONE_HOME`: the launch directory is ``/``, ``/root``,
  ``/home/<user>``, ``/Users/<user>`` or the sweep's own home.
* :data:`NONE_MOUNT`: a mount root, ``/mnt/<x>``, ``/media/<x>``,
  ``/media/<user>/<x>`` or ``/Volumes/<x>``.
* :data:`NONE_CONTAINER`: a directory whose name is a generic container of
  projects (:data:`CONTAINER_NAMES`), such as ``projects`` or ``src``.

**Worktrees.** A launch directory that is a git worktree is named for its
branch, not its project. A path under ``<repo>/.claude/worktrees/`` and a
directory whose ``.git`` file points into ``<repo>/.git/worktrees/`` both
read as ``<repo>``'s name (:data:`PROJECT_FROM_WORKTREE`). A launch directory
that no longer exists cannot be checked and is marked
:data:`PROJECT_FROM_CWD_ABSENT`, so a report can discount it.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from trellis.core.path_presence import path_is_present
from trellis.ops.domain_resolution import domain_resolution_record

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry

#: ``project_from`` when the launch directory itself names the project.
PROJECT_FROM_CWD = "cwd"
#: ``project_from`` when a worktree was read back to its repository.
PROJECT_FROM_WORKTREE = "worktree"
#: ``project_from`` when the launch directory is gone, so it was not checked.
PROJECT_FROM_CWD_ABSENT = "cwd_absent"

#: ``how`` values for a session that names no project.
NONE_NO_CWD = "none_no_cwd"
NONE_CWD_MISMATCH = "none_cwd_mismatch"
NONE_HOME = "none_home"
NONE_MOUNT = "none_mount"
NONE_CONTAINER = "none_container"

#: Directory names, casefolded, that hold projects rather than being one.
CONTAINER_NAMES = frozenset(
    {
        "code",
        "desktop",
        "dev",
        "documents",
        "downloads",
        "git",
        "github",
        "home",
        "media",
        "mnt",
        "opt",
        "projects",
        "repos",
        "src",
        "srv",
        "tmp",
        "users",
        "volumes",
        "work",
        "workspace",
        "workspaces",
    }
)

_HOME_ROOTS = frozenset({"home", "Users"})
_MOUNT_ROOTS = frozenset({"mnt", "media", "Volumes"})

#: How many leading records are read looking for a ``cwd``. Claude Code puts
#: it on every conversation record, so the first few suffice.
_CWD_SCAN_RECORDS = 50

#: The most of a ``.git`` file read; a worktree's is one short line.
_GIT_FILE_MAX_BYTES = 4096

_NON_ALNUM = re.compile(r"[^A-Za-z0-9]")


@dataclass(frozen=True)
class SessionProject:
    """A session's project name, or ``None`` with the reason in ``source``.

    ``source`` is a ``PROJECT_FROM_*`` value when ``name`` is set and a
    ``NONE_*`` value when it is not.
    """

    name: str | None
    source: str


def encode_project_dir(path: str) -> str:
    """The project-directory name Claude Code derives from a launch directory."""
    return _NON_ALNUM.sub("-", path)


def _first_cwd(path: Path) -> str | None:
    """The first absolute ``cwd`` among the transcript's leading records."""
    with path.open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            if index >= _CWD_SCAN_RECORDS:
                return None
            try:
                record = json.loads(line)
            except ValueError:
                continue
            cwd = record.get("cwd") if isinstance(record, dict) else None
            if isinstance(cwd, str) and cwd.startswith("/"):
                return cwd
    return None


def _launch_directory(cwd: str, project_dir: str) -> PurePosixPath | None:
    """The cwd, or its nearest ancestor, that encodes to ``project_dir``."""
    candidate = PurePosixPath(cwd)
    for directory in (candidate, *candidate.parents):
        if encode_project_dir(str(directory)) == project_dir:
            return directory
    return None


def _no_project_reason(directory: PurePosixPath) -> str | None:
    """The ``NONE_*`` reason ``directory`` names no project, else ``None``."""
    parts = directory.parts
    if len(parts) <= 1 or str(directory) == "/root":
        return NONE_HOME
    if len(parts) == 3 and parts[1] in _HOME_ROOTS:  # noqa: PLR2004 - /home/<user>
        return NONE_HOME
    try:
        if directory == PurePosixPath(Path.home()):
            return NONE_HOME
    except (RuntimeError, KeyError):
        pass  # no resolvable home for the sweep's user
    if (len(parts) == 3 and parts[1] in _MOUNT_ROOTS) or (  # noqa: PLR2004
        len(parts) == 4 and parts[1] == "media"  # noqa: PLR2004 - /media/<user>/<x>
    ):
        return NONE_MOUNT
    if directory.name.casefold() in CONTAINER_NAMES:
        return NONE_CONTAINER
    return None


def _worktree_repository(directory: PurePosixPath) -> PurePosixPath | None:
    """The repository a worktree belongs to, from its path or its ``.git`` file."""
    parts = directory.parts
    for index in range(1, len(parts) - 1):
        if parts[index] == ".claude" and parts[index + 1] == "worktrees":
            return PurePosixPath(*parts[:index])
    try:
        with Path(directory, ".git").open(encoding="utf-8") as handle:
            text = handle.read(_GIT_FILE_MAX_BYTES)
    except (OSError, UnicodeDecodeError):
        return None  # a plain repository, no repository, or unreadable
    if not text.startswith("gitdir:"):
        return None
    gitdir = PurePosixPath(text.removeprefix("gitdir:").strip())
    git_parts = gitdir.parts
    for index in range(len(git_parts) - 1):
        if git_parts[index] == ".git" and git_parts[index + 1] == "worktrees":
            return PurePosixPath(*git_parts[:index])
    return None


def session_project(path: Path, root: Path) -> SessionProject:
    """Which project the session in ``path`` ran in, under the module's rule.

    The project directory is the first part of ``path`` below ``root``, as
    :func:`~trellis_workers.session_capture.transcripts.is_ephemeral_project`
    reads it, so a sub-agent transcript nested under its parent session reads
    the same project. Raises on an unreadable file; the caller wraps it.
    """
    project_dir = path.relative_to(root).parts[0]
    cwd = _first_cwd(path)
    if cwd is None:
        return SessionProject(None, NONE_NO_CWD)
    launch = _launch_directory(cwd, project_dir)
    if launch is None:
        return SessionProject(None, NONE_CWD_MISMATCH)
    repository = _worktree_repository(launch)
    directory = repository or launch
    reason = _no_project_reason(directory)
    if reason is not None:
        return SessionProject(None, reason)
    if repository is not None:
        return SessionProject(directory.name, PROJECT_FROM_WORKTREE)
    try:
        present = path_is_present(Path(launch))
    except OSError:
        present = True  # there, but not stat-able: not known to be gone
    return SessionProject(
        directory.name, PROJECT_FROM_CWD if present else PROJECT_FROM_CWD_ABSENT
    )


def project_domain_record(
    registry: StoreRegistry, found: SessionProject
) -> dict[str, Any] | None:
    """The ``metadata["domain_resolution"]`` record for a session's project.

    A named project goes through the shared resolver
    (:func:`~trellis.ops.domain_resolution.domain_resolution_record`) and
    gains ``project_from``; ``None`` when that resolver fails. A session that
    names no project records ``raw`` and ``resolved`` as ``None`` with the
    reason as ``how``.
    """
    if found.name is None:
        return {"raw": None, "resolved": None, "how": found.source}
    record = domain_resolution_record(registry, found.name)
    if record is None:
        return None
    return {**record, "project_from": found.source}


__all__ = [
    "CONTAINER_NAMES",
    "NONE_CONTAINER",
    "NONE_CWD_MISMATCH",
    "NONE_HOME",
    "NONE_MOUNT",
    "NONE_NO_CWD",
    "PROJECT_FROM_CWD",
    "PROJECT_FROM_CWD_ABSENT",
    "PROJECT_FROM_WORKTREE",
    "SessionProject",
    "encode_project_dir",
    "project_domain_record",
    "session_project",
]
