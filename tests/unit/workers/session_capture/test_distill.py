"""Distillation: parsing and fail-closed behaviour (model mocked)."""

from __future__ import annotations

from typing import Any

import pytest

from trellis.llm.types import LLMResponse
from trellis_workers.session_capture import distill
from trellis_workers.session_capture.models import (
    ROLE_ASSISTANT,
    ROLE_USER,
    SessionDigest,
)

from .conftest import (
    BrokenLLMClient,
    FakeLLMClient,
    candidates_json,
    good_candidate,
)


def _digest() -> SessionDigest:
    d = SessionDigest(session_id="sess-fake-0001", source_path="x")
    d.add_turn(ROLE_USER, "please fix the failing deploy step")
    d.add_turn(ROLE_ASSISTANT, "the migration must run first")
    d.has_error = True
    return d


def test_parse_candidates_happy_path() -> None:
    raw = candidates_json(good_candidate())
    result = distill.parse_candidates(raw, "sess-fake-0001")
    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert len(result.candidates) == 1
    assert result.candidates[0].session_id == "sess-fake-0001"
    assert result.candidates[0].non_derivable is True


def test_parse_candidates_strips_nul_from_every_string_field() -> None:
    """A ``\\u0000`` in a reply decodes to a real NUL, and a store may refuse it."""
    nul = "\x00"
    raw = candidates_json(
        good_candidate(
            title=f"Widget{nul} deploy needs the migrate flag first",
            memory=good_candidate()["memory"] + f" tail{nul}end",
            memory_type=f"proce{nul}dural",
            signal=f"fail{nul}ure",
            evidence=f"playbook{nul} order",
        )
    )
    assert "\\u0000" in raw  # the reply carries the escape, not a raw NUL

    result = distill.parse_candidates(raw, "sess-fake-0001")

    assert result.outcome is distill.DistillOutcome.CANDIDATES
    candidate = result.candidates[0]
    for value in (
        candidate.title,
        candidate.memory,
        candidate.memory_type,
        candidate.signal,
        candidate.evidence,
    ):
        assert nul not in value
    assert candidate.title == "Widget deploy needs the migrate flag first"
    assert candidate.memory.endswith(" tailend")
    assert candidate.signal == "failure"


@pytest.mark.parametrize(
    "raw_type",
    ["factual", "note AKIAFAKEFAKEFAKEFAKE here", "", 7, None],
)
def test_memory_type_outside_the_two_legal_values_reads_as_semantic(
    raw_type: object,
) -> None:
    """Only the rendered memory is secret-scanned, so ``memory_type`` must not
    store whatever string the judge returned."""
    raw = candidates_json(good_candidate(memory_type=raw_type))
    result = distill.parse_candidates(raw, "sess-fake-0001")
    assert result.candidates[0].memory_type == "semantic"


@pytest.mark.parametrize("legal", sorted(distill.MEMORY_TYPES))
def test_a_legal_memory_type_is_kept(legal: str) -> None:
    raw = candidates_json(good_candidate(memory_type=legal))
    result = distill.parse_candidates(raw, "sess-fake-0001")
    assert result.candidates[0].memory_type == legal


def test_a_title_of_only_nul_is_unusable_not_empty_titled() -> None:
    raw = candidates_json(good_candidate(title="\x00\x00"))
    result = distill.parse_candidates(raw, "sess-fake-0001")
    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert result.candidates == ()


def test_parse_candidates_tolerates_code_fence() -> None:
    raw = "```json\n" + candidates_json(good_candidate()) + "\n```"
    result = distill.parse_candidates(raw, "s")
    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert len(result.candidates) == 1


def test_parse_candidates_malformed_is_distinct_from_empty() -> None:
    malformed = distill.parse_candidates("not json at all", "s")
    empty = distill.parse_candidates("[]", "s")

    assert malformed.outcome is distill.DistillOutcome.MALFORMED
    assert malformed.parse_error
    assert empty == distill.DistillResult(outcome=distill.DistillOutcome.EMPTY)


def test_parse_candidates_non_array_is_malformed() -> None:
    result = distill.parse_candidates('{"title": "x"}', "s")
    assert result.outcome is distill.DistillOutcome.MALFORMED


def test_parse_candidates_reads_a_non_finite_confidence_as_absent() -> None:
    """NaN, ±Infinity and a too-large number fall back to the absent-key 0.5.

    json.loads accepts all three. Before this, a 311-digit integer raised
    OverflowError out of the parse, and NaN clamped to the maximum 1.0.
    """
    topics = [
        "cache eviction",
        "queue retries",
        "schema drift",
        "lock ordering",
        "log rotation",
        "token refresh",
        "index rebuild",
        "clock skew",
        "port collision",
        "disk quota",
    ]
    confidences: list[object] = [
        0.9,
        0.3,
        7,
        -2,
        float("nan"),
        float("inf"),
        float("-inf"),
        10**310,
        "high",
        "nan",
    ]
    items = [
        good_candidate(
            title=f"{topic.capitalize()} needs its guard step",
            memory=(
                f"Synthetic note {index}: the {topic} step fails unless its "
                "guard runs first; add the guard before the deploy."
            ),
            confidence=confidence,
        )
        for index, (topic, confidence) in enumerate(
            zip(topics, confidences, strict=True)
        )
    ]

    result = distill.parse_candidates(candidates_json(*items), "sess-fake-0001")

    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert [c.title for c in result.candidates] == [i["title"] for i in items]
    assert [c.confidence for c in result.candidates] == [
        0.9,
        0.3,
        1.0,
        0.0,
        0.5,
        0.5,
        0.5,
        0.5,
        0.5,
        0.5,
    ]


def test_parse_candidates_reads_a_boolean_confidence_as_a_number() -> None:
    """bool is an int subclass, and distill reads it as one: true is 1.0.

    ``coerce_finite_float`` sets no bool policy. Each site keeps its own, and
    this one is unchanged from before the helper.
    """
    items = [
        good_candidate(
            title=f"{topic.capitalize()} needs its guard step",
            memory=(
                f"Synthetic note {index}: the {topic} step fails unless its "
                "guard runs first; add the guard before the deploy."
            ),
            confidence=confidence,
        )
        for index, (topic, confidence) in enumerate(
            [("retry budget", True), ("cache warmup", False)]
        )
    ]

    result = distill.parse_candidates(candidates_json(*items), "sess-fake-0001")

    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert [c.confidence for c in result.candidates] == [1.0, 0.0]


def test_parse_candidates_skips_items_missing_fields() -> None:
    raw = candidates_json({"title": "only a title"}, good_candidate())
    result = distill.parse_candidates(raw, "s")
    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert len(result.candidates) == 1


def test_build_messages_mark_an_oversize_cut() -> None:
    """A capped session announces the cut to the judge — size + reason (#310).

    A silent cut invites the model to confabulate the missing tail; the
    marker tells it material was removed and how much.

    The cut is measured against the salient cap **less the whole tool
    line**, label included, which #306 charges against the same budget
    rather than adding on top of it. The line is spelled out literally
    rather than recomputed from the code under test: a test that derives
    the budget the way ``build_distill_messages`` does would pass against
    any charge, including none at all — and against the half-charge that
    shipped first here, which charged the rollup and not its label.
    """
    digest = _digest()
    digest.record_tool_use("Bash", "u-1")
    digest.add_turn(ROLE_ASSISTANT, "y" * (distill._MAX_SALIENT_CHARS + 500))
    assert distill.render_tool_summary(digest) == "Bash x1"
    line = "Tools used (calls, and how many errored): Bash x1"
    user = distill.build_distill_messages(digest)[1].content
    assert line in user
    total = len(digest.salient_text)
    dropped = total - (distill._MAX_SALIENT_CHARS - len(line))
    assert (
        f'<elided chars="{dropped}" original_size_chars="{total}" reason="oversize" />'
    ) in user


def test_build_messages_under_cap_carry_no_elision_marker() -> None:
    user = distill.build_distill_messages(_digest())[1].content
    assert "<elided" not in user


def test_distill_no_client_is_unavailable() -> None:
    result = distill.distill_session(None, _digest())
    assert result.outcome is distill.DistillOutcome.UNAVAILABLE
    assert result.unavailable_reason == "no_client"


def test_distill_model_down_is_unavailable() -> None:
    result = distill.distill_session(BrokenLLMClient(), _digest())
    assert result.outcome is distill.DistillOutcome.UNAVAILABLE
    assert result.unavailable_reason == "model_error"


def test_distill_model_error_logs_the_exception_class_never_its_message() -> None:
    from structlog.testing import capture_logs

    class _Leaky:
        async def generate(self, **_kwargs: Any) -> Any:
            msg = "prompt text the provider echoed back"
            raise ValueError(msg)

    with capture_logs() as logs:
        result = distill.distill_session(_Leaky(), _digest())
    assert result.unavailable_reason == "model_error"
    (entry,) = [e for e in logs if e["event"] == "distill_model_error"]
    assert entry["error"] == "ValueError"
    assert "echoed" not in repr(entry)


class _CapRecorder:
    def __init__(self) -> None:
        self.max_tokens: list[int] = []

    async def generate(self, *, max_tokens: int, **_kwargs: Any) -> LLMResponse:
        self.max_tokens.append(max_tokens)
        return LLMResponse(content="[]")


def test_distill_max_tokens_defaults_to_the_sweep_cap_and_is_overridable() -> None:
    client = _CapRecorder()
    distill.distill_session(client, _digest())
    distill.distill_session(client, _digest(), max_tokens=4000, context_tokens=9000)
    assert client.max_tokens == [1200, 4000]
    assert distill.DEFAULT_COMPLETION_TOKENS == 1200


def test_distill_max_tokens_is_the_window_preflight_reserve() -> None:
    client = _CapRecorder()
    fits = distill.distill_session(client, _digest(), context_tokens=20000)
    too_large = distill.distill_session(
        client, _digest(), context_tokens=20000, max_tokens=20000
    )
    assert fits.outcome is distill.DistillOutcome.EMPTY
    assert too_large.unavailable_reason == "prompt_too_large"
    assert client.max_tokens == [1200]


def test_distill_success_returns_candidates() -> None:
    client = FakeLLMClient([candidates_json(good_candidate())])
    result = distill.distill_session(client, _digest())
    assert result.outcome is distill.DistillOutcome.CANDIDATES
    assert len(result.candidates) == 1


def test_distill_empty_judgment_is_empty_not_unavailable() -> None:
    # Judge responded with an empty array — "nothing worthy", safe to advance.
    client = FakeLLMClient(["[]"])
    assert distill.distill_session(client, _digest()) == distill.DistillResult(
        outcome=distill.DistillOutcome.EMPTY
    )


class TestSkipDisciplineInJudgePrompt:
    """#311: the judge prompt carries the skip-discipline rules on the wire.

    ``passes_worthiness`` only reads the model's three self-reported booleans
    plus an evidence string, so a self-certifying judge can land routine noise
    (a clean install, a bare listing) past the deterministic gate. The prompt
    is the only place that class is refused, which is why it is pinned here
    rather than left to the constant.
    """

    def _system(self) -> str:
        messages = distill.build_distill_messages(_digest())
        assert messages[0].role == "system"
        return " ".join(messages[0].content.split())

    def test_skip_criteria_present(self) -> None:
        system = self._system()
        assert "Skip discipline" in system
        assert "status check that found nothing notable" in system
        assert "dependency install or build that completed cleanly" in system
        assert "bare file or directory listing" in system
        assert "restatement of a finding" in system
        assert "research or a search that found nothing" in system

    def test_skips_are_silent(self) -> None:
        system = self._system()
        assert "return [] and nothing else" in system
        assert "never explain the skip in prose" in system
        # Non-schema output is discarded, so prose is not a storable artifact.
        assert "is not the JSON array is discarded" in system

    def test_anti_meta_guard_present(self) -> None:
        system = self._system()
        assert "NEVER what you or the capture process are doing" in system
        assert '"Analyzed the session and stored findings" is not a memory' in system
        # Scoped to the process, not the topic: a session ABOUT the capture
        # pipeline is ordinary subject matter.
        assert "ordinary subject matter" in system


class TestPromptWindowPreflight:
    """A prompt that cannot fit the judge's window must not be sent.

    Ollama truncates an oversize prompt server-side, returns 200, and
    hermes3:8b answers from the remnant rather than declining -- inventing
    memories that appear nowhere in the transcript. ``passes_worthiness``
    cannot catch that: a fabrication carries confident booleans and
    plausible-looking evidence.

    The check is a pre-flight against a *declared* window rather than a
    post-hoc read of ``usage.prompt_tokens``, because Ollama reports that
    field as tokens *newly evaluated* -- an identical prompt returns 1 on a
    cache hit (measured: 1212, then 1, then 1). A ratio test on it would fire
    hardest on a retry, the one path the fail-closed contract guarantees.
    """

    def test_oversize_prompt_returns_none_without_calling_the_model(
        self, monkeypatch
    ) -> None:
        # Window smaller than the reserve alone: nothing can fit.
        monkeypatch.setenv(distill.ENV_JUDGE_CONTEXT_TOKENS, "64")
        client = FakeLLMClient([candidates_json(good_candidate())])
        result = distill.distill_session(client, _digest())
        assert result.outcome is distill.DistillOutcome.UNAVAILABLE
        assert result.unavailable_reason == "prompt_too_large"
        # The model is never consulted: a prompt that cannot fit buys nothing.
        assert client.calls == []

    def test_default_config_fits_the_default_window(self) -> None:
        """The shipped cap must not trip the guard it ships with."""
        messages = distill.build_distill_messages(_digest())
        estimated = sum(len(m.content) for m in messages) // distill._CHARS_PER_TOKEN
        assert (
            estimated + distill._COMPLETION_RESERVE_TOKENS
            <= distill.DEFAULT_JUDGE_CONTEXT_TOKENS
        )

    def test_fitting_prompt_is_sent(self) -> None:
        client = FakeLLMClient([candidates_json(good_candidate())])
        result = distill.distill_session(client, _digest())
        assert result.outcome is distill.DistillOutcome.CANDIDATES
        assert len(result.candidates) == 1
        assert len(client.calls) == 1

    def test_declared_larger_window_admits_a_larger_prompt(self, monkeypatch) -> None:
        """Raising the declared window is what unlocks a raised cap."""
        big = "y" * 60_000
        digest = _digest()
        digest.add_turn(ROLE_ASSISTANT, big)
        monkeypatch.setenv(distill.ENV_MAX_SALIENT_CHARS, "60000")

        monkeypatch.setenv(distill.ENV_JUDGE_CONTEXT_TOKENS, "4096")
        result = distill.distill_session(FakeLLMClient(["[]"]), digest)
        assert result.outcome is distill.DistillOutcome.UNAVAILABLE

        monkeypatch.setenv(distill.ENV_JUDGE_CONTEXT_TOKENS, "32768")
        assert distill.distill_session(
            FakeLLMClient(["[]"]), digest
        ) == distill.DistillResult(outcome=distill.DistillOutcome.EMPTY)


class TestJudgeContextTokens:
    def test_default_when_unset(self) -> None:
        assert distill.judge_context_tokens({}) == distill.DEFAULT_JUDGE_CONTEXT_TOKENS

    def test_operator_declaration_applies(self) -> None:
        assert (
            distill.judge_context_tokens({distill.ENV_JUDGE_CONTEXT_TOKENS: "32768"})
            == 32768
        )

    def test_unparseable_falls_back_rather_than_raising(self) -> None:
        assert (
            distill.judge_context_tokens({distill.ENV_JUDGE_CONTEXT_TOKENS: "big"})
            == distill.DEFAULT_JUDGE_CONTEXT_TOKENS
        )


class TestMaxSalientCharsOverride:
    def test_default_when_unset(self) -> None:
        assert distill.max_salient_chars({}) == distill._MAX_SALIENT_CHARS

    def test_operator_override_applies(self) -> None:
        assert (
            distill.max_salient_chars({distill.ENV_MAX_SALIENT_CHARS: "16000"}) == 16000
        )

    def test_unparseable_falls_back_rather_than_raising(self) -> None:
        # A typo in one env var must not take out the nightly sweep.
        assert (
            distill.max_salient_chars({distill.ENV_MAX_SALIENT_CHARS: "lots"})
            == distill._MAX_SALIENT_CHARS
        )

    def test_non_positive_falls_back(self) -> None:
        assert (
            distill.max_salient_chars({distill.ENV_MAX_SALIENT_CHARS: "0"})
            == distill._MAX_SALIENT_CHARS
        )


class TestToolSummary:
    """#306: the prompt renders per-tool call and error counts.

    The line used to render ``sorted(set(names))``, which compressed a
    median 66 calls to 3 names on the reference corpus and folded 1,397
    errored results into one session-level boolean.
    """

    @staticmethod
    def _with_tools(*calls: tuple[str, bool]) -> SessionDigest:
        digest = SessionDigest(session_id="sess-fake-0001", source_path="x")
        for index, (name, errored) in enumerate(calls):
            use_id = f"u-{index}"
            digest.record_tool_use(name, use_id)
            digest.mark_tool_result(use_id, errored=errored)
        return digest

    def test_renders_counts_busiest_first(self) -> None:
        """Ordering is by calls, not by name.

        The busiest tool here is deliberately the one that sorts *last*
        alphabetically: with ``Bash`` in that slot the assertion passes
        under either ordering and the test cannot see the field it claims
        to pin (#447's uniform-fixture trap). Order is load-bearing twice
        over — it makes one digest render one string, and truncation drops
        from the quiet end.
        """
        digest = self._with_tools(
            ("Bash", False), ("Write", False), ("Write", False), ("Write", False)
        )
        assert distill.render_tool_summary(digest) == "Write x3, Bash x1"

    def test_ties_break_alphabetically(self) -> None:
        digest = self._with_tools(("Write", False), ("Bash", False))
        assert distill.render_tool_summary(digest) == "Bash x1, Write x1"

    def test_renders_error_counts_per_tool(self) -> None:
        digest = self._with_tools(("Bash", True), ("Bash", False), ("Read", False))
        assert distill.render_tool_summary(digest) == "Bash x2 (1 errored), Read x1"

    def test_empty_tool_stream_renders_none(self) -> None:
        digest = SessionDigest(session_id="sess-fake-0001", source_path="x")
        assert distill.render_tool_summary(digest) == "none"

    def test_truncation_is_marked_not_silent(self) -> None:
        """A cut list must not read as a complete one."""
        digest = self._with_tools(*((f"Tool{i:02d}", False) for i in range(40)))
        rendered = distill.render_tool_summary(digest, max_chars=60)
        assert len(rendered) <= 60
        assert rendered.endswith(" more)")
        # The surviving head is real entries, not a mid-word cut.
        assert rendered.startswith("Tool00 x1, ")

    def test_untruncated_list_carries_no_marker(self) -> None:
        digest = self._with_tools(("Bash", False), ("Read", False))
        assert "more)" not in distill.render_tool_summary(digest, max_chars=900)

    def test_summary_reaches_the_prompt(self) -> None:
        digest = _digest()
        digest.record_tool_use("Bash", "u-1")
        digest.record_tool_use("Bash", "u-2")
        digest.mark_tool_result("u-2", errored=True)
        user = distill.build_distill_messages(digest)[1].content
        assert "Bash x2 (1 errored)" in user

    @staticmethod
    def _oversize(tools: int) -> SessionDigest:
        """A session past the salient cap, carrying *tools* distinct tools."""
        digest = _digest()
        for index in range(tools):
            digest.record_tool_use(f"Tool{index:02d}", f"u-{index}")
        digest.add_turn(ROLE_ASSISTANT, "y" * (distill._MAX_SALIENT_CHARS * 2))
        return digest

    @staticmethod
    def _conversation(user: str) -> str:
        """The salient payload as rendered, without #310's elision marker.

        The marker rides *on top of* the cap by ``elide_text``'s documented
        contract, so a budget assertion that counted it would be asserting
        the wrong thing.
        """
        body = user.split("natural-language turns only):\n", 1)[1]
        body = body.rsplit("\n\nReturn the JSON array", 1)[0]
        return body.split("\n<elided ", 1)[0]

    def test_summary_is_charged_against_the_salient_budget(self) -> None:
        """Tools and conversation share one cap; they do not stack."""
        digest = self._oversize(tools=30)
        summary = distill.render_tool_summary(digest)
        user = distill.build_distill_messages(digest)[1].content
        assert summary in user
        assert len(summary) + len(self._conversation(user)) <= (
            distill._MAX_SALIENT_CHARS
        )

    def test_more_tools_do_not_grow_a_capped_prompt(self) -> None:
        """The non-circular statement of "charged, not added".

        ``_prompt_exceeds_window`` fails closed — an over-window prompt is
        not trimmed, the session is skipped and captured nowhere — so a tool
        line added on top of a full budget would buy density with coverage,
        silently. Comparing a tool-heavy session against a tool-light one
        pins that without re-deriving the budget the way the code does: an
        implementation that appended the summary passes every
        cap-arithmetic assertion and fails this one.
        """
        busy = distill.build_distill_messages(self._oversize(tools=30))
        quiet = distill.build_distill_messages(self._oversize(tools=1))
        busy_chars = sum(len(m.content) for m in busy)
        quiet_chars = sum(len(m.content) for m in quiet)
        assert distill.render_tool_summary(self._oversize(tools=30)) in busy[1].content
        assert busy_chars <= quiet_chars
