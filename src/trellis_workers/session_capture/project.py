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
directory's last component, never a path, so the rest of the path (where a
user name usually sits) is not stored. The last component itself is stored,
so a home directory the rule below does not recognise records its name.

**Sessions that name no project** record ``raw: None, resolved: None`` and a
``how`` that says why. The rule is conservative, a structural check of the
path and never a reading of the content:

* :data:`NONE_NO_CWD`: no record carries a usable ``cwd``.
* :data:`NONE_CWD_MISMATCH`: no ancestor of the cwd encodes to the directory.
* :data:`NONE_HOME`: the launch directory is ``/``, ``/root``, the sweep's
  own home, or any directory whose parent is named ``home`` or ``Users``
  (case-insensitive, at any depth: ``/home/<u>``, ``/var/home/<u>``,
  ``/mnt/c/Users/<u>``). A home under another layout (``/data/<u>``) is not
  recognised and records its last component.
* :data:`NONE_MOUNT`: a mount root, ``/mnt/<x>``, ``/media/<x>``,
  ``/media/<user>/<x>`` or ``/Volumes/<x>``.
* :data:`NONE_CONTAINER`: a directory whose name is a generic container of
  projects (:data:`CONTAINER_NAMES`), such as ``projects`` or ``src``.

**Worktrees.** A launch directory that is a git worktree is named for its
branch, not its project. A path under ``<repo>/.claude/worktrees/`` and a
directory whose ``.git`` file points into ``<repo>/.git/worktrees/`` both
read as ``<repo>``'s name (:data:`PROJECT_FROM_WORKTREE`); a relative
``gitdir:`` is resolved against the worktree. The ``.git`` file is read only
when it is a regular file or a symlink to one, so a FIFO or device there
cannot block the sweep.
A launch directory
that no longer exists cannot be checked and is marked
:data:`PROJECT_FROM_CWD_ABSENT`, so a report can discount it.
"""

from __future__ import annotations

import json
import os
import re
import stat
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from trellis.core.path_presence import path_is_present
from trellis.ops.domain_resolution import domain_resolution_record

if TYPE_CHECKING:
    from trellis.stores.registry import StoreRegistry

#: Version of the rules in this module, recorded as ``v`` on every record.
#: Bump it whenever a ``NONE_*``, worktree or launch-directory rule changes:
#: the first record wins on a re-put, so a report must be able to tell "the
#: session had no project" from "an older rule could not tell".
#: 2: a ``.git`` that is a symlink to a regular gitdir file is followed.
RULE_VERSION = 2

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

#: Parent-directory names, casefolded, whose children are home directories.
_HOME_PARENTS = frozenset({"home", "users"})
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
    if len(parts) > 2 and directory.parent.name.casefold() in _HOME_PARENTS:  # noqa: PLR2004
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


def _read_git_file(git_file: Path) -> str | None:
    """The start of a ``.git`` file, or ``None`` when it is not a readable file.

    Only a regular file is read, a symlink to one included. A FIFO or device
    would block a plain ``open`` where no wrapper can catch it, so the open is
    non-blocking and the descriptor itself is checked again, closing the gap
    between the ``stat`` and the ``open``.
    """
    try:
        if not stat.S_ISREG(git_file.stat().st_mode):
            return None  # a plain repository's directory, or anything odd
        fd = os.open(git_file, os.O_RDONLY | os.O_NONBLOCK)
        with os.fdopen(fd, encoding="utf-8") as handle:
            if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
                return None  # replaced by something else since the stat
            return handle.read(_GIT_FILE_MAX_BYTES)
    except (OSError, UnicodeDecodeError):
        return None  # no repository, or unreadable


def _worktree_repository(directory: PurePosixPath) -> PurePosixPath | None:
    """The repository a worktree belongs to, from its path or its ``.git`` file."""
    parts = directory.parts
    for index in range(1, len(parts) - 1):
        if parts[index] == ".claude" and parts[index + 1] == "worktrees":
            return PurePosixPath(*parts[:index])
    text = _read_git_file(Path(directory, ".git"))
    if text is None or not text.startswith("gitdir:"):
        return None
    target = text.removeprefix("gitdir:").strip()
    # git 2.48+ may write a relative gitdir, relative to the worktree.
    # ``/`` keeps an absolute target as is; normpath folds the ``..`` parts.
    gitdir = PurePosixPath(os.path.normpath(directory / target))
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
    # A stat on a dead network mount can block; that is not cheaply made
    # safe, and a launch directory on one is rare enough to accept the risk.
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
        return {"raw": None, "resolved": None, "how": found.source, "v": RULE_VERSION}
    record = domain_resolution_record(registry, found.name)
    if record is None:
        return None
    return {**record, "project_from": found.source, "v": RULE_VERSION}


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
    "RULE_VERSION",
    "SessionProject",
    "encode_project_dir",
    "project_domain_record",
    "session_project",
]
