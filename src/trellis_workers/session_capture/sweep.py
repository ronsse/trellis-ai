"""One capture sweep — the code path behind every front door.

``python -m trellis_workers.session_capture``, the ``trellis-session-capture``
console script and ``trellis worker capture-sessions`` all call
:func:`run_sweep`. It builds the store registry from the operator's Trellis
config (or takes one from the caller), builds the local distillation model
client from that config, and runs one sweep. The env vars it reads and the
systemd timer that schedules it are documented in
``docs/agent-guide/session-auto-capture.md``.

This lives beside ``__main__`` rather than inside it so the ``trellis worker``
front door can ``import`` it normally: importing ``…session_capture.__main__``
from another module loads a *second* copy under ``python -m``, where the same
file is already running as ``__main__`` — enough to make
:class:`CaptureJudgeUnavailableError` fail an ``except`` clause by identity.

**The judge is not optional.** ``distill_session`` fail-closes on a missing
client, so a sweep without one triggers nothing, writes nothing, and advances
no watermark — a perfectly clean-looking no-op. The missing-client case
therefore raises (:class:`CaptureJudgeUnavailableError`) instead of returning
an empty report, and the per-session case is counted by
:func:`judge_unavailable_sessions` rather than left as a log warning.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import structlog

from trellis.core.write_config import reconcile_completion_tokens
from trellis.llm.routing import LLMConsumer
from trellis.mcp.reconcile import reconcile_on_write_enabled
from trellis.stores.registry import StoreRegistry
from trellis_workers.session_capture.capture import (
    DEFAULT_SAMPLE_DENOMINATOR,
    DEFAULT_SOURCE_SYSTEM,
    rejoin_sessions,
    run_capture,
)
from trellis_workers.session_capture.distill import (
    DEFAULT_DISTILL_MODEL,
    capture_system_prompt,
    completion_tokens,
)

if TYPE_CHECKING:
    from datetime import datetime

    from trellis.llm import LLMClient
    from trellis_workers.session_capture.capture import RejoinReport
    from trellis_workers.session_capture.models import CaptureReport

logger = structlog.get_logger(__name__)

ENV_ROOT = "TRELLIS_CAPTURE_TRANSCRIPTS_ROOT"
ENV_WATERMARK = "TRELLIS_CAPTURE_WATERMARK"
ENV_SAMPLE = "TRELLIS_CAPTURE_SAMPLE_DENOMINATOR"
ENV_SOURCE_SYSTEM = "TRELLIS_CAPTURE_SOURCE_SYSTEM"
ENV_MODEL = "TRELLIS_DISTILL_MODEL"
ENV_STRICT = "TRELLIS_CAPTURE_STRICT"

#: Settings-registry wiring for :func:`strict_mode` — env wins over a
#: stored override, which wins over the default (``True``). Both the
#: ``trellis worker capture-sessions`` front door and the standalone
#: ``python -m trellis_workers.session_capture`` / ``trellis-session-capture``
#: entry point build a :class:`StoreRegistry` and resolve a setting from it.
#: See ``trellis.core.settings_registry``'s ``capture_strict`` entry.
STRICT_SETTING = "capture_strict"

#: Actionable remediation appended to every judge-unavailable message.
JUDGE_REMEDIATION = (
    "Configure an 'llm:' block in config.yaml (provider, api_key_env, model, "
    "base_url for a local endpoint) and install the matching extra "
    "([llm-openai] / [llm-anthropic])."
)


class CaptureJudgeUnavailableError(RuntimeError):
    """No distillation judge could be built, so the sweep would be a no-op."""


def _config_dir() -> Path:
    return Path(os.environ.get("TRELLIS_CONFIG_DIR", str(Path.home() / ".trellis")))


def _default_root() -> Path:
    return Path.home() / ".claude" / "projects"


def transcripts_root() -> Path:
    """The transcripts root: ``TRELLIS_CAPTURE_TRANSCRIPTS_ROOT``, else the default.

    Defaults to Claude Code's ``~/.claude/projects``.
    """
    return Path(os.environ.get(ENV_ROOT, str(_default_root())))


def capture_source_system() -> str:
    """The capture source system: ``$TRELLIS_CAPTURE_SOURCE_SYSTEM`` or the default."""
    return os.environ.get(ENV_SOURCE_SYSTEM, DEFAULT_SOURCE_SYSTEM)


def _default_watermark() -> Path:
    return _config_dir() / "capture-watermark.json"


def _sample_denominator() -> int:
    raw = os.environ.get(ENV_SAMPLE, "").strip()
    if not raw:
        return DEFAULT_SAMPLE_DENOMINATOR
    try:
        value = int(raw)
    except ValueError:
        return DEFAULT_SAMPLE_DENOMINATOR
    return value if value >= 1 else DEFAULT_SAMPLE_DENOMINATOR


_OPT_OUT_TOKENS = {"0", "false", "no", "off"}


def strict_mode(settings: Mapping[str, Any] | None = None) -> bool:
    """Whether a *partial* sweep should fail the run.

    A sweep is partial when the judge went away part-way through and left
    sessions unjudged, or when a session raised and was skipped
    (``CaptureReport.sessions_errored``), or when a session was kept off the
    route because a store could not be asked whether it may leave the host
    (``CaptureReport.sessions_skipped_egress_unreadable``). Default ``True``:
    such a sweep did not do the job it was scheduled to do, and a green
    systemd unit would hide that. Set ``TRELLIS_CAPTURE_STRICT=0`` (or store
    ``capture_strict:
    false`` via the settings surface) to report the counts and exit zero
    instead — those sessions stay un-watermarked and are retried on the next
    sweep, so an operator who considers a single transient model timeout in
    a forty-session run self-healing rather than a failure can opt out. The
    *total* no-op (no judge at all) always fails, strict or not: nothing is
    retried because nothing ran.

    ``settings`` is an optional settings-store snapshot
    (:func:`trellis.stores.settings_store.load_settings_values`); the env
    var wins when set, then the stored override, then the ``True``
    default. ``None`` (no settings-store snapshot at all, rather than one
    that merely omits ``capture_strict``) skips straight to env-then-default.
    """
    raw = os.environ.get(ENV_STRICT, "").strip().lower()
    if raw:
        return raw not in _OPT_OUT_TOKENS
    if settings is not None and STRICT_SETTING in settings:
        stored = settings[STRICT_SETTING]
        # A stored ``null`` means "no override" every other knob in this
        # codebase reads as "fall back to the default" -- not as Python's
        # own ``bool(None) is False``, which would silently flip the
        # fail-closed default to permissive.
        if stored is None:
            return True
        if isinstance(stored, str):
            return stored.strip().lower() not in _OPT_OUT_TOKENS
        # Only a real bool is trusted as-is. ``bool(stored)`` here would
        # read a stored 0 / 0.0 as non-strict -- a type the governed
        # write path should refuse for a bool-typed setting, but a stray
        # non-bool that reaches this far (a hand-edited settings.json,
        # a future relaxation of the write path) must fail closed to
        # the strict default rather than silently flip it.
        return stored if isinstance(stored, bool) else True
    return True


def build_judge_client(registry: StoreRegistry) -> LLMClient:
    """Build the local judge client, or raise loudly.

    This used to swallow every failure and return ``None``, which combined
    with ``distill_session``'s fail-closed contract to turn a misconfigured
    ``llm:`` block into a silent no-op sweep. Raising keeps the fail-closed
    behaviour (nothing is captured without a judge) while making the cause
    reach the operator.

    Raises:
        CaptureJudgeUnavailableError: the client could not be built, or the
            registry has no ``llm:`` configuration at all.
    """
    try:
        client = registry.build_llm_client(consumer=LLMConsumer.SESSION_CAPTURE)
    except Exception as exc:
        msg = f"could not build the distillation judge: {exc}. {JUDGE_REMEDIATION}"
        raise CaptureJudgeUnavailableError(msg) from exc
    if client is None:
        msg = f"no distillation judge is configured. {JUDGE_REMEDIATION}"
        raise CaptureJudgeUnavailableError(msg)
    return client


def judge_unavailable_sessions(report: CaptureReport) -> int:
    """Sessions the judge could not adjudicate during a sweep.

    These are left un-watermarked for a later retry, so the run is a partial
    failure — an explicit count rather than a warning buried in the log.
    """
    return sum(
        1 for warning in report.warnings if warning.get("kind") == "distill_unavailable"
    )


def run_sweep(
    *,
    registry: StoreRegistry | None = None,
    dry_run: bool = False,
) -> CaptureReport:
    """Run one capture sweep against the operator's configured stores.

    Args:
        registry: Store registry to sweep into. ``None`` builds one from the
            config dir — the standalone entry point's behaviour. Callers that
            already own a registry (the ``trellis worker`` front door) pass
            theirs so both paths honour the same config resolution.
        dry_run: Plan the sweep without writing memories or advancing the
            watermark.

    ``TRELLIS_CAPTURE_PROMPT_VARIANT`` and ``TRELLIS_CAPTURE_COMPLETION_TOKENS``
    are resolved here, before the judge is built, so an unknown prompt
    variant or an invalid completion budget fails the run before any session
    is judged.

    Raises:
        CaptureJudgeUnavailableError: no distillation judge could be built.
        ConfigError: ``TRELLIS_CAPTURE_PROMPT_VARIANT`` names no known prompt,
            or ``TRELLIS_CAPTURE_COMPLETION_TOKENS`` is set and is not a
            positive integer, or reconcile-on-write is on and
            ``TRELLIS_RECONCILE_COMPLETION_TOKENS`` is set and is not one.
    """
    root = transcripts_root()
    watermark = Path(os.environ.get(ENV_WATERMARK, str(_default_watermark())))
    source_system = capture_source_system()
    model_id = os.environ.get(ENV_MODEL, DEFAULT_DISTILL_MODEL)
    judge_system_prompt = capture_system_prompt()
    judge_completion_tokens = completion_tokens()

    store_registry = registry
    if store_registry is None:
        store_registry = StoreRegistry.from_config_dir()
    if reconcile_on_write_enabled(store_registry):
        # The reconcile judge's budget is resolved per sweep inside the
        # reconcile pass; reading it here makes a refused value fail the run
        # before any session is judged, as the capture budget does.
        reconcile_completion_tokens(store_registry)
    client = build_judge_client(store_registry)

    return run_capture(
        store_registry,
        transcripts_root=root,
        watermark_path=watermark,
        llm_client=client,
        source_system=source_system,
        sample_denominator=_sample_denominator(),
        distill_model_id=model_id,
        dry_run=dry_run,
        judge_system_prompt=judge_system_prompt,
        judge_completion_tokens=judge_completion_tokens,
    )


def run_rejoin(
    *,
    since: datetime,
    registry: StoreRegistry | None = None,
    dry_run: bool = False,
) -> RejoinReport:
    """Rewrite the stale pack joins of every transcript modified at or after *since*.

    The ``--rejoin-since`` mode: it resolves the transcripts root and source
    system exactly as :func:`run_sweep` does, but builds **no judge** (so
    :class:`CaptureJudgeUnavailableError` cannot fire and no ``llm:`` block is
    needed) and never touches the watermark file, whose path is not even
    resolved. See :func:`~trellis_workers.session_capture.capture.rejoin_sessions`.
    """
    root = transcripts_root()
    source_system = capture_source_system()
    store_registry = registry
    if store_registry is None:
        store_registry = StoreRegistry.from_config_dir()
    return rejoin_sessions(
        store_registry,
        transcripts_root=root,
        since=since,
        source_system=source_system,
        dry_run=dry_run,
    )
