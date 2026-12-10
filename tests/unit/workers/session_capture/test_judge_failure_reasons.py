"""Judge failure reasons, their per-sweep counts, and the sweep's cost estimate.

A failed judge call used to be recorded as the exception's class name and one
``model_error`` bucket, so an exhausted credit balance, a revoked key and a
malformed request read the same. These tests pin the closed-set reason, that
the provider's message (which can quote the prompt) never reaches a log line,
the per-reason counts on the report and its event, and the cost estimate.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest
from structlog.testing import capture_logs

from tests.structlog_isolation import reset_structlog_global_state
from trellis.llm.types import LLMResponse, TokenUsage
from trellis.stores.base.event_log import EventType
from trellis_workers.session_capture import distill
from trellis_workers.session_capture.capture import run_capture
from trellis_workers.session_capture.distill import (
    JUDGE_FAILURE_REASONS,
    DistillOutcome,
    classify_judge_error,
    distill_session,
)
from trellis_workers.session_capture.judge_cost import (
    BASIS_CONFIGURED,
    BASIS_UNPRICED,
    ENV_INPUT_PRICE,
    ENV_OUTPUT_PRICE,
)
from trellis_workers.session_capture.models import (
    ROLE_ASSISTANT,
    ROLE_USER,
    CaptureReport,
    SessionDigest,
)

from .conftest import (
    candidates_json,
    good_candidate,
    tool_result_turn,
    user_turn,
    write_transcript,
)


@pytest.fixture(autouse=True)
def _visible_logs() -> None:
    """An earlier CLI test can leave a log level memoised in every logger
    proxy, which blinds ``capture_logs``; start each test from defaults."""
    reset_structlog_global_state()


#: Stands in for prompt text a provider might quote back in its error.
SENTINEL = "QUOTED-PROMPT-TEXT-7f3a"


class FakeStatusError(Exception):
    """Shaped like an SDK ``APIStatusError``: a ``status_code`` and a message."""

    def __init__(self, status_code: int, message: str, code: str | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class FakeAPITimeoutError(Exception):
    """Shaped like an SDK timeout: no status code, class name says timeout."""


class FakeAPIConnectionError(Exception):
    """Shaped like an SDK connection error: no status code."""


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (
            FakeStatusError(400, f"Your credit balance is too low. {SENTINEL}"),
            "billing",
        ),
        (FakeStatusError(402, f"payment required {SENTINEL}"), "billing"),
        (
            FakeStatusError(429, f"quota {SENTINEL}", code="insufficient_quota"),
            "billing",
        ),
        (FakeStatusError(401, f"invalid x-api-key {SENTINEL}"), "auth"),
        (FakeStatusError(403, f"forbidden {SENTINEL}"), "auth"),
        (FakeStatusError(429, f"slow down {SENTINEL}"), "rate_limited"),
        (FakeStatusError(529, f"overloaded {SENTINEL}"), "overloaded"),
        (FakeStatusError(503, f"unavailable {SENTINEL}"), "overloaded"),
        (FakeStatusError(400, f"messages: bad field {SENTINEL}"), "bad_request"),
        (FakeStatusError(404, f"model not found {SENTINEL}"), "bad_request"),
        (FakeStatusError(500, f"internal {SENTINEL}"), "server_error"),
        (FakeStatusError(502, f"bad gateway {SENTINEL}"), "server_error"),
        (FakeAPITimeoutError(SENTINEL), "timeout"),
        (FakeAPIConnectionError(SENTINEL), "connection"),
        (ConnectionRefusedError(SENTINEL), "connection"),
        (RuntimeError(SENTINEL), "other"),
    ],
)
def test_each_status_maps_to_one_closed_set_reason(
    exc: Exception, expected: str
) -> None:
    assert classify_judge_error(exc) == expected
    assert expected in JUDGE_FAILURE_REASONS


def test_a_non_int_status_code_is_not_read_as_a_status() -> None:
    exc = FakeStatusError(400, "x")
    exc.status_code = "400"  # type: ignore[assignment]
    assert classify_judge_error(exc) == "other"


class _RaisingClient:
    def __init__(self, exc: Exception) -> None:
        self._exc = exc

    async def generate(self, **_kwargs: Any) -> LLMResponse:
        raise self._exc


def _digest() -> SessionDigest:
    d = SessionDigest(session_id="sess-fake-0001", source_path="x")
    d.add_turn(ROLE_USER, "please fix the failing deploy step")
    d.add_turn(ROLE_ASSISTANT, "the migration must run first")
    d.has_error = True
    return d


def _assert_logged_safely(logs: list[dict[str, Any]], expected: str) -> None:
    """The guard: closed-set reason and status logged, message nowhere."""
    errors = [e for e in logs if e["event"] == "distill_model_error"]
    assert len(errors) == 1
    assert errors[0]["reason"] == expected
    assert errors[0]["reason"] in JUDGE_FAILURE_REASONS
    # A traceback renders the exception's message, so asking for one
    # (``exc_info=True``) would put the provider's text back in the log.
    assert "exc_info" not in errors[0]
    assert SENTINEL not in repr(logs)


def test_billing_outage_logs_reason_and_status_never_the_message() -> None:
    exc = FakeStatusError(400, f"Your credit balance is too low. {SENTINEL}")
    with capture_logs() as logs:
        result = distill_session(_RaisingClient(exc), _digest())

    assert result.outcome is DistillOutcome.UNAVAILABLE
    # Kept for the offline judge eval, which counts ``model_error`` rows.
    assert result.unavailable_reason == "model_error"
    assert result.failure_reason == "billing"
    _assert_logged_safely(logs, "billing")
    error = next(e for e in logs if e["event"] == "distill_model_error")
    assert error["status_code"] == 400
    assert error["error"] == "FakeStatusError"


def test_the_log_guard_catches_a_classifier_that_returns_the_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the guard against a defective subject: it must fail.

    The plausible regression is a "reason" that is really the provider's
    text. With the classifier swapped for one that returns ``str(exc)``, the
    guard above has to raise, or it is not checking anything.
    """
    monkeypatch.setattr(distill, "classify_judge_error", str)
    exc = FakeStatusError(400, f"Your credit balance is too low. {SENTINEL}")
    with capture_logs() as logs:
        distill_session(_RaisingClient(exc), _digest())

    with pytest.raises(AssertionError):
        _assert_logged_safely(logs, "billing")


def test_pre_call_failures_carry_their_own_reason() -> None:
    assert distill_session(None, _digest()).failure_reason == "no_client"


def test_an_asyncio_timeout_is_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Slow:
        async def generate(self, **_kwargs: Any) -> LLMResponse:
            raise TimeoutError

    result = distill_session(_Slow(), _digest())
    assert result.unavailable_reason == "timeout"
    assert result.failure_reason == "timeout"


# --- the sweep report -------------------------------------------------------


def _registry(tmp_path: Path) -> MagicMock:
    from trellis.stores.sqlite.document import SQLiteDocumentStore
    from trellis.stores.sqlite.event_log import SQLiteEventLog
    from trellis.stores.sqlite.vector import SQLiteVectorStore

    reg = MagicMock()
    reg.knowledge.document_store = SQLiteDocumentStore(tmp_path / "docs.db")
    reg.knowledge.vector_store = SQLiteVectorStore(tmp_path / "vectors.db")
    reg.operational.event_log = SQLiteEventLog(tmp_path / "events.db")
    return reg


def _error_session(path: Path, session_id: str) -> None:
    write_transcript(
        path,
        [
            user_turn("run the deploy", session_id),
            tool_result_turn(is_error=True, session_id=session_id),
        ],
    )


class _ScriptedClient:
    """Raises or answers per call, in order; usage on every answer."""

    def __init__(self, script: list[Exception | str]) -> None:
        self._script = script
        self.calls = 0

    async def generate(self, **_kwargs: Any) -> LLMResponse:
        step = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return LLMResponse(
            content=step,
            model="fake",
            usage=TokenUsage(
                prompt_tokens=1000,
                completion_tokens=200,
                total_tokens=1200,
                reasoning_tokens=50,
            ),
        )


def _sweep(tmp_path: Path, client: Any, sessions: int) -> tuple[Any, MagicMock]:
    registry = _registry(tmp_path)
    root = tmp_path / "projects"
    for n in range(sessions):
        _error_session(root / "proj" / f"sess-fake-{n:04d}.jsonl", f"sess-fake-{n:04d}")
    report = run_capture(
        registry,
        transcripts_root=root,
        watermark_path=tmp_path / "wm.json",
        llm_client=client,
    )
    return report, registry


def _sweep_payload(registry: MagicMock) -> dict[str, Any]:
    events = registry.operational.event_log.get_events(
        event_type=EventType.CAPTURE_SWEEP_COMPLETED, limit=10
    )
    assert len(events) == 1
    return events[0].payload


def test_sweep_counts_unavailable_sessions_by_reason(tmp_path: Path) -> None:
    client = _ScriptedClient(
        [
            FakeStatusError(400, f"Your credit balance is too low. {SENTINEL}"),
            FakeStatusError(400, f"Your credit balance is too low. {SENTINEL}"),
            FakeStatusError(401, f"bad key {SENTINEL}"),
        ]
    )
    report, registry = _sweep(tmp_path, client, sessions=3)

    assert report.sessions_judge_unavailable == 3
    assert report.sessions_judge_unavailable_by_reason == {"billing": 2, "auth": 1}
    payload = _sweep_payload(registry)
    assert payload["sessions_judge_unavailable_by_reason"] == {
        "billing": 2,
        "auth": 1,
    }
    assert SENTINEL not in repr(payload)


def test_by_reason_sums_to_the_unavailable_count_on_a_mixed_sweep(
    tmp_path: Path,
) -> None:
    client = _ScriptedClient(
        [
            FakeStatusError(529, "overloaded"),
            candidates_json(good_candidate()),
        ]
    )
    report, _ = _sweep(tmp_path, client, sessions=3)

    assert report.sessions_triggered == 2
    assert report.sessions_judge_unavailable == 1
    assert report.sessions_judge_unavailable_by_reason == {"overloaded": 1}


# --- cost -------------------------------------------------------------------


def test_cost_is_null_and_explained_without_prices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(ENV_INPUT_PRICE, raising=False)
    monkeypatch.delenv(ENV_OUTPUT_PRICE, raising=False)
    client = _ScriptedClient([candidates_json(good_candidate())])
    report, registry = _sweep(tmp_path, client, sessions=1)

    assert report.judge_input_tokens == 1000
    assert report.judge_cost_estimate_usd is None
    assert report.judge_cost_basis == BASIS_UNPRICED
    assert report.judge_cost_note is not None
    assert ENV_INPUT_PRICE in report.judge_cost_note
    payload = _sweep_payload(registry)
    assert payload["judge_cost_estimate_usd"] is None
    assert payload["judge_cost_basis"] == BASIS_UNPRICED


def test_cost_prices_input_and_output_without_pricing_reasoning_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(ENV_INPUT_PRICE, "3")
    monkeypatch.setenv(ENV_OUTPUT_PRICE, "15")
    client = _ScriptedClient([candidates_json(good_candidate())])
    report, registry = _sweep(tmp_path, client, sessions=2)

    # 2 calls x (1000 in, 200 out incl. 50 reasoning):
    # 2000 * 3 / 1e6 + 400 * 15 / 1e6 = 0.006 + 0.006. Pricing the 100
    # reasoning tokens again would read 0.0135.
    assert report.judge_output_tokens == 400
    assert report.judge_reasoning_tokens == 100
    assert report.judge_cost_estimate_usd == pytest.approx(0.012)
    assert report.judge_cost_basis == BASIS_CONFIGURED
    assert _sweep_payload(registry)["judge_cost_estimate_usd"] == pytest.approx(0.012)


@pytest.mark.parametrize(
    ("input_price", "output_price", "named"),
    [
        ("3", None, ENV_OUTPUT_PRICE),
        ("three", "15", ENV_INPUT_PRICE),
        ("-1", "15", ENV_INPUT_PRICE),
        ("nan", "15", ENV_INPUT_PRICE),
        ("inf", "15", ENV_INPUT_PRICE),
        ("3", "-inf", ENV_OUTPUT_PRICE),
        ("-0", "15", ENV_INPUT_PRICE),
        ("3", "-0.0", ENV_OUTPUT_PRICE),
    ],
)
def test_partial_or_bad_prices_are_unpriced_and_name_the_knob(
    monkeypatch: pytest.MonkeyPatch,
    input_price: str | None,
    output_price: str | None,
    named: str,
) -> None:
    from trellis_workers.session_capture.judge_cost import apply_judge_cost

    for var, value in (
        (ENV_INPUT_PRICE, input_price),
        (ENV_OUTPUT_PRICE, output_price),
    ):
        if value is None:
            monkeypatch.delenv(var, raising=False)
        else:
            monkeypatch.setenv(var, value)
    report = CaptureReport(transcripts_root="/x", judge_input_tokens=10)
    apply_judge_cost(report)

    assert report.judge_cost_estimate_usd is None
    assert report.judge_cost_basis == BASIS_UNPRICED
    assert report.judge_cost_note is not None
    assert named in report.judge_cost_note


def test_zero_prices_are_a_real_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    """A local endpoint costs nothing; that is priced, not unpriced."""
    from trellis_workers.session_capture.judge_cost import apply_judge_cost

    monkeypatch.setenv(ENV_INPUT_PRICE, "0")
    monkeypatch.setenv(ENV_OUTPUT_PRICE, "0")
    report = CaptureReport(transcripts_root="/x", judge_input_tokens=10)
    apply_judge_cost(report)
    assert report.judge_cost_estimate_usd == 0.0
    # ``-0.0 == 0.0`` is true, so the sign is checked on its own.
    assert math.copysign(1.0, report.judge_cost_estimate_usd) == 1.0
    assert report.judge_cost_basis == BASIS_CONFIGURED


def test_an_unset_price_is_noted_but_not_logged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset is the default: said in the note, never as a warning per sweep."""
    from trellis_workers.session_capture.judge_cost import apply_judge_cost

    monkeypatch.delenv(ENV_INPUT_PRICE, raising=False)
    monkeypatch.delenv(ENV_OUTPUT_PRICE, raising=False)
    report = CaptureReport(transcripts_root="/x", judge_input_tokens=10)
    with capture_logs() as logs:
        apply_judge_cost(report)

    assert report.judge_cost_basis == BASIS_UNPRICED
    assert [e for e in logs if e["event"] == "capture_judge_price_invalid"] == []


def test_a_set_but_unusable_price_is_logged(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control for the test above: the log line exists and is captured."""
    from trellis_workers.session_capture.judge_cost import apply_judge_cost

    monkeypatch.setenv(ENV_INPUT_PRICE, "three")
    monkeypatch.delenv(ENV_OUTPUT_PRICE, raising=False)
    report = CaptureReport(transcripts_root="/x", judge_input_tokens=10)
    with capture_logs() as logs:
        apply_judge_cost(report)

    (warning,) = [e for e in logs if e["event"] == "capture_judge_price_invalid"]
    assert warning["log_level"] == "warning"
