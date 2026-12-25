"""Tests for OpenAI provider implementations.

Tests inject a mock async client via the ``client=`` kwarg, so the real
``openai`` SDK is not required to run them.
"""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from trellis.errors import ConfigError
from trellis.llm.protocol import EmbedderClient, LLMClient
from trellis.llm.providers import openai as openai_provider
from trellis.llm.providers.openai import (
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    OpenAIClient,
    OpenAIEmbedder,
    _extract_usage,
)
from trellis.llm.types import STOP_REASON_MAX_TOKENS, Message, TokenUsage

# -- Mock builders ---------------------------------------------------------


def _make_chat_response(
    content: str = "hi",
    model: str = "gpt-4o-mini",
    *,
    usage: tuple[int, int, int] | None = (10, 5, 15),
) -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    choice = SimpleNamespace(message=message)
    usage_obj = (
        SimpleNamespace(
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            total_tokens=usage[2],
        )
        if usage
        else None
    )
    return SimpleNamespace(choices=[choice], model=model, usage=usage_obj)


def _make_embedding_response(
    embeddings: list[list[float]],
    model: str = "text-embedding-3-small",
    *,
    usage: tuple[int, int, int] | None = (3, 0, 3),
) -> SimpleNamespace:
    data = [SimpleNamespace(embedding=emb) for emb in embeddings]
    usage_obj = (
        SimpleNamespace(
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            total_tokens=usage[2],
        )
        if usage
        else None
    )
    return SimpleNamespace(data=data, model=model, usage=usage_obj)


def _chat_mock(response: SimpleNamespace) -> AsyncMock:
    create = AsyncMock(return_value=response)
    completions = SimpleNamespace(create=create)
    chat = SimpleNamespace(completions=completions)
    return SimpleNamespace(chat=chat), create


def _embeddings_mock(response: SimpleNamespace) -> tuple[SimpleNamespace, AsyncMock]:
    create = AsyncMock(return_value=response)
    embeddings = SimpleNamespace(create=create)
    return SimpleNamespace(embeddings=embeddings), create


# -- Tests: OpenAIClient ---------------------------------------------------


class TestOpenAIClient:
    def test_satisfies_llm_client_protocol(self) -> None:
        client_obj, _ = _chat_mock(_make_chat_response())
        c = OpenAIClient(client=client_obj)
        assert isinstance(c, LLMClient)

    async def test_generate_returns_llm_response(self) -> None:
        client_obj, _ = _chat_mock(_make_chat_response(content="hello world"))
        c = OpenAIClient(client=client_obj)
        resp = await c.generate(messages=[Message(role="user", content="hi")])
        assert resp.content == "hello world"
        assert resp.usage is not None
        assert resp.usage.total_tokens == 15

    async def test_generate_forwards_params(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        c = OpenAIClient(client=client_obj)
        await c.generate(
            messages=[
                Message(role="system", content="sys"),
                Message(role="user", content="usr"),
            ],
            temperature=0.7,
            max_tokens=1000,
            model="gpt-4o",
        )
        call_kwargs = create.call_args.kwargs
        assert call_kwargs["model"] == "gpt-4o"
        assert call_kwargs["temperature"] == 0.7
        assert call_kwargs["max_tokens"] == 1000
        assert call_kwargs["messages"] == [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
        ]

    async def test_uses_default_model_when_not_specified(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        c = OpenAIClient(client=client_obj)
        await c.generate(messages=[Message(role="user", content="hi")])
        assert create.call_args.kwargs["model"] == DEFAULT_CHAT_MODEL

    async def test_handles_null_content(self) -> None:
        client_obj, _ = _chat_mock(_make_chat_response(content=None))  # type: ignore[arg-type]
        c = OpenAIClient(client=client_obj)
        resp = await c.generate(messages=[Message(role="user", content="hi")])
        assert resp.content == ""

    async def test_missing_usage_returns_none(self) -> None:
        client_obj, _ = _chat_mock(_make_chat_response(usage=None))
        c = OpenAIClient(client=client_obj)
        resp = await c.generate(messages=[Message(role="user", content="hi")])
        assert resp.usage is None


# -- Tests: OpenAIEmbedder -------------------------------------------------


class TestOpenAIEmbedder:
    def test_satisfies_embedder_client_protocol(self) -> None:
        client_obj, _ = _embeddings_mock(_make_embedding_response([[0.1, 0.2]]))
        e = OpenAIEmbedder(client=client_obj)
        assert isinstance(e, EmbedderClient)

    async def test_embed_returns_response(self) -> None:
        client_obj, _ = _embeddings_mock(_make_embedding_response([[0.1, 0.2, 0.3]]))
        e = OpenAIEmbedder(client=client_obj)
        resp = await e.embed("hello")
        assert resp.embedding == [0.1, 0.2, 0.3]
        assert resp.model == "text-embedding-3-small"
        assert resp.usage is not None

    async def test_embed_uses_default_model(self) -> None:
        client_obj, create = _embeddings_mock(_make_embedding_response([[0.0]]))
        e = OpenAIEmbedder(client=client_obj)
        await e.embed("x")
        assert create.call_args.kwargs["model"] == DEFAULT_EMBEDDING_MODEL

    async def test_embed_custom_model(self) -> None:
        client_obj, create = _embeddings_mock(_make_embedding_response([[0.0]]))
        e = OpenAIEmbedder(client=client_obj)
        await e.embed("x", model="text-embedding-3-large")
        assert create.call_args.kwargs["model"] == "text-embedding-3-large"

    async def test_embed_batch(self) -> None:
        vectors = [[0.1, 0.2], [0.3, 0.4], [0.5, 0.6]]
        client_obj, create = _embeddings_mock(_make_embedding_response(vectors))
        e = OpenAIEmbedder(client=client_obj)
        results = await e.embed_batch(["a", "b", "c"])
        assert len(results) == 3
        assert results[0].embedding == [0.1, 0.2]
        assert results[2].embedding == [0.5, 0.6]
        # One call was made for the whole batch
        assert create.call_count == 1
        assert create.call_args.kwargs["input"] == ["a", "b", "c"]

    async def test_embed_batch_usage_on_first_only(self) -> None:
        vectors = [[0.1], [0.2]]
        client_obj, _ = _embeddings_mock(_make_embedding_response(vectors))
        e = OpenAIEmbedder(client=client_obj)
        results = await e.embed_batch(["a", "b"])
        assert results[0].usage is not None
        assert results[1].usage is None

    async def test_embed_batch_empty_input(self) -> None:
        client_obj, create = _embeddings_mock(_make_embedding_response([]))
        e = OpenAIEmbedder(client=client_obj)
        results = await e.embed_batch([])
        assert results == []
        assert create.call_count == 0


# -- Tests: _extract_usage helper ------------------------------------------


class TestExtractUsage:
    def test_none_returns_none(self) -> None:
        assert _extract_usage(None) is None

    def test_object_with_attrs(self) -> None:
        obj = SimpleNamespace(prompt_tokens=7, completion_tokens=3, total_tokens=10)
        usage = _extract_usage(obj)
        assert usage == TokenUsage(
            prompt_tokens=7, completion_tokens=3, total_tokens=10
        )

    def test_dict_input(self) -> None:
        usage = _extract_usage(
            {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}
        )
        assert usage is not None
        assert usage.total_tokens == 7

    def test_missing_fields_default_to_zero(self) -> None:
        obj = SimpleNamespace()
        usage = _extract_usage(obj)
        assert usage == TokenUsage()

    def test_openai_cached_tokens_are_not_mapped_onto_the_cache_fields(self) -> None:
        # Deliberate, and the reason is a semantic mismatch rather than an
        # oversight: OpenAI's ``prompt_tokens_details.cached_tokens`` is an
        # *inclusive subset* of ``prompt_tokens``, while the ``TokenUsage``
        # cache fields carry Anthropic's semantics, where ``prompt_tokens``
        # EXCLUDES them. Writing one into the other makes
        # ``prompt_tokens + cache_read`` double-count on this provider.
        # ``None`` here means "this adapter reports no cache number", which
        # is true and is not the same as zero.
        obj = SimpleNamespace(
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            prompt_tokens_details=SimpleNamespace(cached_tokens=64),
        )
        usage = _extract_usage(obj)
        assert usage is not None
        assert usage.prompt_tokens == 100
        assert usage.cache_creation_input_tokens is None
        assert usage.cache_read_input_tokens is None


# -- Tests: import error handling ------------------------------------------


def _block_module_import(monkeypatch: pytest.MonkeyPatch, blocked: str) -> None:
    """Make ``import <blocked>`` raise ModuleNotFoundError; pass everything else."""
    import builtins

    real_import = builtins.__import__
    msg = f"No module named '{blocked}'"

    def guarded_import(name: str, *args: object, **kwargs: object) -> object:
        if name == blocked:
            raise ModuleNotFoundError(msg)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)


def _install_fake_openai_module(
    monkeypatch: pytest.MonkeyPatch,
) -> list[dict[str, object]]:
    """Install a stub ``openai`` module whose AsyncOpenAI captures kwargs.

    Returns the captured-kwargs list — each constructor call appends one entry.
    """
    captured: list[dict[str, object]] = []

    class FakeAsyncOpenAI:
        def __init__(self, **kwargs: object) -> None:
            captured.append(kwargs)

    class FakeOpenAIError(Exception):
        """Stand-in for ``openai.OpenAIError``, unused by the capturing stub
        above but present so ``from openai import AsyncOpenAI, OpenAIError``
        resolves against this fake module like it does the real SDK."""

    fake_module = ModuleType("openai")
    fake_module.AsyncOpenAI = FakeAsyncOpenAI  # type: ignore[attr-defined]
    fake_module.OpenAIError = FakeOpenAIError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    return captured


class TestImportGuard:
    def test_module_not_found_when_openai_missing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """If the openai SDK cannot be imported, raise a helpful error."""
        _block_module_import(monkeypatch, "openai")
        with pytest.raises(ModuleNotFoundError, match="llm-openai"):
            OpenAIClient(api_key="sk-test")

    def test_module_not_found_when_openai_missing_for_embedder(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The same guard fires for the embedder constructor path."""
        _block_module_import(monkeypatch, "openai")
        with pytest.raises(ModuleNotFoundError, match="llm-openai"):
            OpenAIEmbedder(api_key="sk-test")


# -- Tests: error propagation ----------------------------------------------


class _FakeAPIError(Exception):
    """Stand-in for an openai SDK exception class."""


class TestErrorPropagation:
    """The adapter does not wrap SDK errors in trellis.errors types — it lets
    them propagate. These tests pin that contract so a future change is a
    deliberate decision, not an accident."""

    async def test_chat_sdk_exception_propagates_unchanged(self) -> None:
        boom = _FakeAPIError("upstream 5xx")
        create = AsyncMock(side_effect=boom)
        client_obj = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        c = OpenAIClient(client=client_obj)
        with pytest.raises(_FakeAPIError, match="upstream 5xx"):
            await c.generate(messages=[Message(role="user", content="hi")])

    async def test_chat_timeout_propagates(self) -> None:
        create = AsyncMock(side_effect=TimeoutError("deadline"))
        client_obj = SimpleNamespace(
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        c = OpenAIClient(client=client_obj)
        with pytest.raises(TimeoutError):
            await c.generate(messages=[Message(role="user", content="hi")])

    async def test_embed_sdk_exception_propagates_unchanged(self) -> None:
        boom = _FakeAPIError("rate limited")
        create = AsyncMock(side_effect=boom)
        client_obj = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        e = OpenAIEmbedder(client=client_obj)
        with pytest.raises(_FakeAPIError, match="rate limited"):
            await e.embed("hello")

    async def test_embed_batch_sdk_exception_propagates_unchanged(self) -> None:
        create = AsyncMock(side_effect=_FakeAPIError("malformed json"))
        client_obj = SimpleNamespace(embeddings=SimpleNamespace(create=create))
        e = OpenAIEmbedder(client=client_obj)
        with pytest.raises(_FakeAPIError, match="malformed json"):
            await e.embed_batch(["a", "b"])


# -- Tests: constructor kwargs ---------------------------------------------


class TestConstructorKwargs:
    async def test_chat_default_model_kwarg_overrides_class_default(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        c = OpenAIClient(default_model="gpt-4o", client=client_obj)
        await c.generate(messages=[Message(role="user", content="hi")])
        assert create.call_args.kwargs["model"] == "gpt-4o"

    async def test_chat_explicit_model_beats_constructor_default(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        c = OpenAIClient(default_model="ctor-default", client=client_obj)
        await c.generate(
            messages=[Message(role="user", content="hi")],
            model="call-override",
        )
        assert create.call_args.kwargs["model"] == "call-override"

    async def test_embedder_default_model_kwarg_overrides_class_default(
        self,
    ) -> None:
        client_obj, create = _embeddings_mock(_make_embedding_response([[0.0]]))
        e = OpenAIEmbedder(
            default_model="text-embedding-3-large",
            client=client_obj,
        )
        await e.embed("x")
        assert create.call_args.kwargs["model"] == "text-embedding-3-large"

    async def test_embedder_explicit_model_beats_constructor_default(self) -> None:
        client_obj, create = _embeddings_mock(_make_embedding_response([[0.0]]))
        e = OpenAIEmbedder(default_model="ctor-default", client=client_obj)
        await e.embed("x", model="call-override")
        assert create.call_args.kwargs["model"] == "call-override"

    def test_build_async_client_passes_api_key_and_base_url(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The adapter forwards ``api_key`` and ``base_url`` to AsyncOpenAI
        only when they are non-empty."""
        captured = _install_fake_openai_module(monkeypatch)
        OpenAIClient(api_key="sk-test", base_url="https://example/api")
        OpenAIEmbedder(api_key="sk-test-2", base_url="https://example/emb")
        assert captured == [
            {"api_key": "sk-test", "base_url": "https://example/api"},
            {"api_key": "sk-test-2", "base_url": "https://example/emb"},
        ]

    def test_build_async_client_omits_unset_kwargs(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured = _install_fake_openai_module(monkeypatch)
        OpenAIClient()
        OpenAIEmbedder()
        assert captured == [{}, {}]


# -- Tests: missing-key ConfigError translation (#786 follow-up 2) ---------
#
# ``_build_openai_embedding_fn`` (src/trellis/stores/registry.py) already
# translates the SDK's own missing-credentials ``openai.OpenAIError`` into a
# ``ConfigError`` naming a setting (#786). ``_build_async_client`` here has
# the identical ``AsyncOpenAI(**kwargs)`` shape and, until this change, did
# not. The constructor is monkeypatched to raise directly rather than
# depending on the SDK's own env-var handling, which differs by SDK major
# version (the #786 gate's T1 had to be adjusted for exactly that reason).


class TestMissingKeyConfigError:
    def test_client_missing_key_raises_configerror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """No key anywhere: the SDK's own error becomes a ``ConfigError``."""
        openai = pytest.importorskip("openai")  # optional extra; skip when unavailable
        sdk_error = openai.OpenAIError("Missing credentials ... OPENAI_API_KEY")

        class _RaisingAsyncOpenAI:
            def __init__(self, **kwargs: object) -> None:
                raise sdk_error

        monkeypatch.setattr(openai, "AsyncOpenAI", _RaisingAsyncOpenAI)
        with pytest.raises(ConfigError) as exc_info:
            OpenAIClient()
        assert exc_info.value.setting == "llm.api_key_env"
        assert exc_info.value.__cause__ is sdk_error
        assert str(sdk_error) not in str(exc_info.value)

    def test_embedder_missing_key_raises_configerror(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The embedder path names its own (different) setting."""
        openai = pytest.importorskip("openai")  # optional extra; skip when unavailable
        sdk_error = openai.OpenAIError("Missing credentials ... OPENAI_API_KEY")

        class _RaisingAsyncOpenAI:
            def __init__(self, **kwargs: object) -> None:
                raise sdk_error

        monkeypatch.setattr(openai, "AsyncOpenAI", _RaisingAsyncOpenAI)
        with pytest.raises(ConfigError) as exc_info:
            OpenAIEmbedder()
        assert exc_info.value.setting == "llm.embedding.api_key_env"
        assert exc_info.value.__cause__ is sdk_error
        assert str(sdk_error) not in str(exc_info.value)

    def test_non_openai_error_propagates_unwrapped(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A non-``OpenAIError`` from the constructor is not a config error.

        Mirrors #794's idiom for the registry's sync embedding-fn path: the
        constructor is replaced wholesale, so the result does not depend on
        which SDK version is installed.
        """
        openai = pytest.importorskip("openai")  # optional extra; skip when unavailable
        synthetic_error = RuntimeError("synthetic")

        class _RaisingAsyncOpenAI:
            def __init__(self, **kwargs: object) -> None:
                raise synthetic_error

        monkeypatch.setattr(openai, "AsyncOpenAI", _RaisingAsyncOpenAI)
        with pytest.raises(RuntimeError) as exc_info:
            OpenAIClient()
        assert exc_info.value is synthetic_error

    def test_explicit_client_never_touches_constructor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """``client=`` short-circuits ``_build_async_client`` entirely."""
        openai = pytest.importorskip("openai")  # optional extra; skip when unavailable

        class _RaisingAsyncOpenAI:
            def __init__(self, **kwargs: object) -> None:
                msg = "constructor must not be called"
                raise AssertionError(msg)

        monkeypatch.setattr(openai, "AsyncOpenAI", _RaisingAsyncOpenAI)
        sentinel = SimpleNamespace()
        client = OpenAIClient(client=sentinel)  # type: ignore[arg-type]
        assert client._client is sentinel
        embedder = OpenAIEmbedder(client=sentinel)  # type: ignore[arg-type]
        assert embedder._client is sentinel


# -- Tests: embedder request shape -----------------------------------------


class TestEmbedderRequestShape:
    async def test_single_embed_wraps_text_in_list(self) -> None:
        """``embed(text)`` calls ``embeddings.create(input=[text])`` — a one-
        element list, not a bare string. This guards against an accidental
        change that would silently change the SDK request shape."""
        client_obj, create = _embeddings_mock(_make_embedding_response([[0.1]]))
        e = OpenAIEmbedder(client=client_obj)
        await e.embed("hello")
        assert create.call_args.kwargs["input"] == ["hello"]


# -- Sanity: module exposes the documented surface -------------------------


def test_module_exports_default_model_constants() -> None:
    assert isinstance(openai_provider.DEFAULT_CHAT_MODEL, str)
    assert isinstance(openai_provider.DEFAULT_EMBEDDING_MODEL, str)
    assert openai_provider.DEFAULT_CHAT_MODEL.startswith("gpt-")
    assert "embedding" in openai_provider.DEFAULT_EMBEDDING_MODEL


# -- Tests: the asymmetry with the Anthropic adapter is deliberate ---------


class TestTemperatureStillReachesTheOpenAiApi:
    """#500 dropped ``temperature`` at the *Anthropic* adapter only.

    The OpenAI-compatible path — which the reference deployment runs against a
    local Ollama — accepts and honours it, and callers depend on it
    (``distill`` and ``reconcile`` ask for ``0.0``). This is the live consumer
    that kept the parameter on ``LLMClient`` instead of removing it from the
    shared protocol, so a future "strip temperature everywhere" change has to
    fail here first.
    """

    @pytest.mark.parametrize("temperature", [0.0, 0.2, 0.3, 0.9])
    async def test_explicit_temperature_is_forwarded(self, temperature: float) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")],
            temperature=temperature,
        )
        assert create.call_args.kwargs["temperature"] == temperature

    async def test_protocol_default_temperature_is_forwarded(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")],
        )
        assert create.call_args.kwargs["temperature"] == 0.3


# -- Tests: reasoning effort is a constructor setting ----------------------


class TestReasoningEffort:
    async def test_unset_request_is_exactly_the_pre_setting_request(self) -> None:
        """The full kwargs, not a membership check: unset adds nothing."""
        client_obj, create = _chat_mock(_make_chat_response())
        await OpenAIClient(default_model="m", client=client_obj).generate(
            messages=[Message(role="user", content="hi")],
            temperature=0.0,
            max_tokens=77,
        )
        assert create.call_args.args == ()
        assert create.call_args.kwargs == {
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "temperature": 0.0,
            "max_tokens": 77,
        }

    async def test_set_effort_is_sent_verbatim(self) -> None:
        client_obj, create = _chat_mock(_make_chat_response())
        await OpenAIClient(
            default_model="m", reasoning_effort="high", client=client_obj
        ).generate(messages=[Message(role="user", content="hi")], max_tokens=77)
        kwargs = create.call_args.kwargs
        assert kwargs["reasoning_effort"] == "high"
        assert set(kwargs) == {
            "model",
            "messages",
            "temperature",
            "max_tokens",
            "reasoning_effort",
        }

    def test_real_sdk_accepts_reasoning_effort(self) -> None:
        import inspect

        openai = pytest.importorskip("openai", reason="[llm-openai] not installed")
        sig = inspect.signature(
            openai.resources.chat.completions.AsyncCompletions.create
        )
        assert "reasoning_effort" in sig.parameters


class TestReasoningTokens:
    def test_reported_reasoning_tokens_are_read(self) -> None:
        usage = SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=50,
            total_tokens=60,
            completion_tokens_details=SimpleNamespace(reasoning_tokens=40),
        )
        result = _extract_usage(usage)
        assert result is not None
        assert result.reasoning_tokens == 40
        assert result.completion_tokens == 50
        assert result.total_tokens == 60

    def test_dict_usage_reasoning_tokens_are_read(self) -> None:
        usage = {
            "prompt_tokens": 1,
            "completion_tokens": 9,
            "total_tokens": 10,
            "completion_tokens_details": {"reasoning_tokens": 0},
        }
        result = _extract_usage(usage)
        assert result is not None
        assert result.reasoning_tokens == 0

    @pytest.mark.parametrize(
        "details", [None, SimpleNamespace(reasoning_tokens=None), SimpleNamespace()]
    )
    def test_unreported_is_none_not_zero(self, details: object) -> None:
        usage = SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=2,
            total_tokens=3,
            completion_tokens_details=details,
        )
        result = _extract_usage(usage)
        assert result is not None
        assert result.reasoning_tokens is None

    def test_real_sdk_names_the_field(self) -> None:
        openai = pytest.importorskip("openai", reason="[llm-openai] not installed")
        types = openai.types
        assert "completion_tokens_details" in types.CompletionUsage.model_fields
        details = types.completion_usage.CompletionTokensDetails
        assert "reasoning_tokens" in details.model_fields


class TestStopReason:
    """``finish_reason`` reaches ``LLMResponse.stop_reason``, a cut-off normalised."""

    @staticmethod
    def _response(finish_reason: object) -> SimpleNamespace:
        resp = _make_chat_response()
        resp.choices[0].finish_reason = finish_reason
        return resp

    async def test_length_is_normalised_to_max_tokens(self) -> None:
        client_obj, _ = _chat_mock(self._response("length"))
        resp = await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")]
        )
        assert resp.stop_reason == STOP_REASON_MAX_TOKENS

    async def test_other_reasons_pass_through(self) -> None:
        client_obj, _ = _chat_mock(self._response("stop"))
        resp = await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")]
        )
        assert resp.stop_reason == "stop"

    @pytest.mark.parametrize("finish_reason", [None, 7])
    async def test_absent_or_non_string_is_none(self, finish_reason: object) -> None:
        client_obj, _ = _chat_mock(self._response(finish_reason))
        resp = await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")]
        )
        assert resp.stop_reason is None

    async def test_choice_without_the_attribute_is_none(self) -> None:
        client_obj, _ = _chat_mock(_make_chat_response())
        resp = await OpenAIClient(client=client_obj).generate(
            messages=[Message(role="user", content="hi")]
        )
        assert resp.stop_reason is None
