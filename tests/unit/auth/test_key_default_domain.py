"""Validating a key's default domain, and filling it into a trace.

``build_key_defaults`` is the one build every surface calls;
``apply_key_default_domain`` is the one fill every trace-write surface calls
(decision-ledger D-6). The caller's own ``context.domain`` always wins.
"""

from __future__ import annotations

import pytest

from trellis.auth import (
    KEY_DEFAULT_MAX_CHARS,
    build_key_defaults,
    key_default_refusal,
    public_listing_row,
)
from trellis.auth.api_keys import generate_api_key
from trellis.auth.trace_defaults import (
    DOMAIN_SOURCE_API_KEY_DEFAULT,
    DOMAIN_SOURCE_KEY,
    DOMAIN_SOURCE_UNVERIFIED_KEY,
    apply_key_default_domain,
)
from trellis.schemas.trace import Trace
from trellis.stores.base.api_key import ApiKeyDefaults


class TestBuildKeyDefaults:
    def test_no_field_is_no_block(self) -> None:
        assert build_key_defaults() is None

    def test_value_is_stripped_not_case_folded(self) -> None:
        assert build_key_defaults(domain="  Platform ") == ApiKeyDefaults(
            domain="Platform"
        )

    @pytest.mark.parametrize(
        "bad",
        [
            "",
            "   ",
            "x" * (KEY_DEFAULT_MAX_CHARS + 1),
            "plat\nform",
            "plat\x1bform",
            "plat\u2028form",  # line separator (Zl)
            "plat\u2029form",  # paragraph separator (Zp)
            "plat\u200bform",  # zero-width space (Cf)
        ],
    )
    def test_refused_values_raise(self, bad: str) -> None:
        assert key_default_refusal("domain", bad) is not None
        with pytest.raises(ValueError, match="default domain"):
            build_key_defaults(domain=bad)

    def test_the_limit_itself_is_accepted(self) -> None:
        value = "x" * KEY_DEFAULT_MAX_CHARS
        assert key_default_refusal("domain", value) is None
        assert build_key_defaults(domain=value) == ApiKeyDefaults(domain=value)


class TestListingRow:
    def test_a_key_without_defaults_lists_as_before(self) -> None:
        _, record = generate_api_key("k", ["read"])
        assert "defaults" not in public_listing_row(record)

    def test_a_key_with_a_default_lists_it(self) -> None:
        _, record = generate_api_key("k", ["read"])
        record = record.model_copy(update={"defaults": ApiKeyDefaults(domain="data")})
        assert public_listing_row(record)["defaults"] == {"domain": "data"}


def _trace(domain: str | None = None, metadata: dict | None = None) -> Trace:
    context = {"agent_id": "a"}
    if domain is not None:
        context["domain"] = domain
    return Trace.model_validate(
        {
            "source": "agent",
            "intent": "fill test",
            "context": context,
            "metadata": metadata or {},
        }
    )


_DEFAULTS = ApiKeyDefaults(domain="platform")


class TestApplyKeyDefaultDomain:
    @pytest.mark.parametrize("defaults", [None, ApiKeyDefaults()])
    def test_no_default_returns_the_same_object(
        self, defaults: ApiKeyDefaults | None
    ) -> None:
        trace = _trace(metadata={DOMAIN_SOURCE_KEY: "whatever"})
        assert apply_key_default_domain(trace, defaults) is trace

    def test_a_caller_domain_wins_and_the_trace_is_untouched(self) -> None:
        trace = _trace(domain="data")
        out = apply_key_default_domain(trace, _DEFAULTS)
        assert out is trace
        assert out.context.domain == "data"
        assert DOMAIN_SOURCE_KEY not in out.metadata

    @pytest.mark.parametrize("declared", [None, "", "   "])
    def test_an_omitted_or_blank_domain_is_filled_and_recorded(
        self, declared: str | None
    ) -> None:
        trace = _trace(domain=declared, metadata={"k": "v"})
        out = apply_key_default_domain(trace, _DEFAULTS)
        assert out.context.domain == "platform"
        assert out.metadata == {
            "k": "v",
            DOMAIN_SOURCE_KEY: DOMAIN_SOURCE_API_KEY_DEFAULT,
        }
        assert out.trace_id == trace.trace_id
        assert out.context.agent_id == "a"
        # The input is not mutated.
        assert trace.context.domain != "platform"
        assert DOMAIN_SOURCE_KEY not in trace.metadata

    def test_a_callers_differing_domain_source_is_kept_as_unverified(self) -> None:
        trace = _trace(metadata={DOMAIN_SOURCE_KEY: "declared"})
        out = apply_key_default_domain(trace, _DEFAULTS)
        assert out.metadata[DOMAIN_SOURCE_KEY] == DOMAIN_SOURCE_API_KEY_DEFAULT
        assert out.metadata[DOMAIN_SOURCE_UNVERIFIED_KEY] == "declared"

    def test_a_callers_own_unverified_keys_are_left_alone(self) -> None:
        """Nothing the caller sent is overwritten: its ``domain_source`` goes to
        the first free ``domain_source_unverified[_n]`` key."""
        trace = _trace(
            metadata={
                DOMAIN_SOURCE_KEY: "declared",
                DOMAIN_SOURCE_UNVERIFIED_KEY: "first",
                f"{DOMAIN_SOURCE_UNVERIFIED_KEY}_2": "second",
            }
        )
        out = apply_key_default_domain(trace, _DEFAULTS)
        assert out.metadata == {
            DOMAIN_SOURCE_KEY: DOMAIN_SOURCE_API_KEY_DEFAULT,
            DOMAIN_SOURCE_UNVERIFIED_KEY: "first",
            f"{DOMAIN_SOURCE_UNVERIFIED_KEY}_2": "second",
            f"{DOMAIN_SOURCE_UNVERIFIED_KEY}_3": "declared",
        }
