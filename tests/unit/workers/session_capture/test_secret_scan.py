"""Each secret-scan class catches its synthetic example; clean text passes.

Every secret example is synthetic and assembled from parts so no literal
credential (or repo-scanner trigger substring) is committed.
"""

from __future__ import annotations

import random
import string
import time
import uuid

import pytest

from trellis_workers.session_capture import secret_scan


def test_key_value_secret_class() -> None:
    text = "config uses api_key=" + "sk_live_ABC123def456GHI789"
    assert "key_value_secret" in secret_scan.scan(text)
    assert secret_scan.contains_secret(text)


def test_bearer_token_class() -> None:
    text = "sent header Authorization: Bearer " + "aB3dE5fG7hJ9kL1mN3pQ"
    assert "bearer_token" in secret_scan.scan(text)


def test_op_ref_class() -> None:
    # Assemble the scheme from parts so the literal never lands in the file.
    ref = "op:" + "//FakeVault/fake-item/password"
    text = f"the runbook read {ref} at deploy time"
    assert "op_ref" in secret_scan.scan(text)


def test_pem_private_key_class() -> None:
    text = "-----BEGIN RSA PRIVATE KEY-----\nMIIfake...\n-----END RSA PRIVATE KEY-----"
    assert "pem_private_key" in secret_scan.scan(text)


def test_connection_string_class() -> None:
    # Verified miss for the entropy heuristic: the :/@ delimiters split the
    # DSN below the token-length gate. Synthetic credentials throughout.
    text = "connect via postgres" + "://admin:hunter2@db.fake.internal:5432/prod"
    assert "connection_string" in secret_scan.scan(text)


def test_connection_string_requires_password_segment() -> None:
    # A plain URL and a passwordless userinfo must NOT match.
    assert "connection_string" not in secret_scan.scan(
        "see https://docs.example.test:8080/guide for details"
    )
    assert "connection_string" not in secret_scan.scan(
        "clone from ssh://git@code.example.test/repo.git"
    )


def test_aws_access_key_id_class() -> None:
    # The AWS docs' canonical fake key — entropy ~3.7 sits under the 4.0
    # threshold, hence the named class.
    text = "found key AKIA" + "IOSFODNN7EXAMPLE in the old config"
    assert "aws_access_key_id" in secret_scan.scan(text)


def test_aws_temporary_key_id_class() -> None:
    text = "session used ASIA" + "IOSFODNN7EXAMPLE briefly"
    assert "aws_access_key_id" in secret_scan.scan(text)


def test_high_entropy_string_class() -> None:
    blob = "kJ8xQ2vB9nM4wZ7pR1sT6yU3aC5dF0gH2jL4kN6mP8"
    text = f"the response returned {blob} as an access token"
    assert secret_scan.HIGH_ENTROPY_CLASS in secret_scan.scan(text)


def test_clean_memory_passes() -> None:
    text = (
        "The frobnicator service must run its schema migration before the web "
        "tier boots, or the boot probe fails. Run the migrate step first."
    )
    assert secret_scan.scan(text) == []
    assert not secret_scan.contains_secret(text)


def test_scan_returns_only_class_names_never_content() -> None:
    secret = "password=" + "hunter2SuperSecretValue"
    hits = secret_scan.scan(secret)
    # The report carries labels only — the secret substring is never returned.
    assert hits
    assert all("hunter2" not in label for label in hits)


def test_prose_numbers_are_not_high_entropy() -> None:
    # A long run of digits (an id, a timestamp) is low entropy — not a secret.
    text = "processed 12345678901234567890 rows in the batch"
    assert secret_scan.HIGH_ENTROPY_CLASS not in secret_scan.scan(text)


# -- the word-shaped exemption ---------------------------------------------
#
# The heuristic's alphabet includes ``/``, ``_`` and ``-``, so a path or an
# identifier is one token. Every example below scored >= 4.0 bits/char and was
# blocked before the exemption; a memory that names its file or function is
# the one worth keeping.

_ULID = "01" + "HZX4K9M2QW7RT5VB8NDCG3YJ6P"[:24]

NAMES_NOT_SECRETS = [
    "src/trellis_workers/session_capture/judge_eval.py",
    "tests/unit/workers/session_capture/test_judge_eval_golden.py",
    "docs/agent-guide/pack-quality-evaluation.md",
    "TRELLIS_GRAPH_RECENCY_FALLBACK_WINDOW_DAYS",
    "TRELLIS_CAPTURE_JUDGE_CONTEXT_WINDOW_BUDGET",
    "GraphNeighborClassifierWeightPolicy",
    "feat/capture-judge-prompt-knobs-v2",
    f"pack_id={_ULID}",
    f"capture/claude-code/{_ULID}",
]


def _old_rule(text: str) -> bool:
    """The heuristic before the exemption: any long token over the threshold."""
    return any(
        secret_scan._shannon_entropy(match.group(0)) >= secret_scan._ENTROPY_THRESHOLD
        for match in secret_scan._TOKEN_RE.finditer(text)
    )


def test_names_were_blocked_before_the_exemption() -> None:
    # Guards the examples themselves: one that never tripped the old rule
    # would prove nothing about the exemption.
    for name in NAMES_NOT_SECRETS:
        assert _old_rule(name), name


def test_paths_identifiers_and_trellis_ids_are_not_high_entropy() -> None:
    for name in NAMES_NOT_SECRETS:
        text = f"The fix lives in {name} and nowhere else."
        assert secret_scan.scan(text) == [], name


SECRET_SHAPES = [
    # A random segment keeps a path in scope: one part is not word-shaped.
    "src/config/" + "kJ8xQ2vB9nM4wZ7pR1sT6yU3aC5dF0gH",
    # A vendor prefix in front of random text does not make it a name.
    "sk-" + "kJ8xQ2vB9nM4wZ7pR1sT6yU3aC5dF0gH2jL4kN6mP8",
    "session_token_" + "kJ8xQ2vB9nM4wZ7pR1sT6yU3",
    # Unbroken single-case letters are not a word once past sixteen.
    "qzjxkvwpbmfgyhducltnroseaiqzjxkv",
    "QZJXKVWPBMFGYHDUCLTNROSEAIQZJXKV",
    # Base32 (a TOTP seed): upper-case letters and 2-7, never a leading zero.
    "JBSWY3DPEHPK3PXPMFZG64TFON2HK4TQ",
    # Short parts that are word-shaped only by chance, with no real word.
    "Xq-k3-Zt-b7-Wm-p2-Rj-n9-Vc-d4-Hs-g6-Ly-f8",
]


def test_secret_shapes_stay_high_entropy() -> None:
    for shape in SECRET_SHAPES:
        assert _old_rule(shape), shape
        assert secret_scan.HIGH_ENTROPY_CLASS in secret_scan.scan(
            f"the call returned {shape} in its body"
        ), shape


def test_exemption_never_releases_random_url_safe_tokens() -> None:
    # Seeded, so the population is fixed. The exemption must agree with the
    # old rule on every random token: it exists for names, not for these.
    rng = random.Random(1327)  # noqa: S311 - a fixed test population
    alphabet = string.ascii_letters + string.digits + "-_"
    tokens = ["".join(rng.choice(alphabet) for _ in range(32)) for _ in range(5000)]
    blocked_before = [token for token in tokens if _old_rule(token)]
    assert len(blocked_before) > 4900
    released = [t for t in blocked_before if not secret_scan.contains_secret(t)]
    assert released == []


def test_stated_limits_of_the_exemption() -> None:
    # Pinned so a change to either is a decision, not an accident.
    # 1. Separated lower-case groups read as words even when random.
    assert secret_scan.scan("qzjxkvwp-bmfgyhdu-cltnrose-aiqzjxkv") == []
    # 2. An opaque mixed-case id that is not a credential is still blocked.
    opaque_id = "session_01" + "kJ8xQ2vB9nM4wZ7pR1sT6yU3"
    assert secret_scan.HIGH_ENTROPY_CLASS in secret_scan.scan(opaque_id)
    # 3. A ULID is exempt, so a ULID used as a bearer token passes.
    assert secret_scan.scan(f"token-id/{_ULID}") == []


@pytest.mark.parametrize(
    "line",
    [
        "DB_PASSWORD=Winter2024",
        "POSTGRES_PASSWORD=qwertyuiop",
        "WEBHOOK_SECRET=CorrectHorseBatteryStaple",
        "SLACK_BOT_TOKEN=monkey-dragon-letmein",
        "ENCRYPTION_KEY=Welcome2024",
        "PGPASSWORD=sunshine-princess",
        "DB_PASSWD=CorrectHorseBatteryStaple",
        "DB_CREDS=CorrectHorseBatteryStaple",
        "JWT_SIGNING=CorrectHorseBatteryStaple",
        "--from-literal=DB_PASSWORD=Winter2024",
        "--build-arg=NPM_TOKEN=monkey-dragon-letmein",
    ],
)
def test_credential_named_assignment_is_never_exempt(line: str) -> None:
    # Every value here is built of words, so ``key_value_secret`` exempts the
    # prefixed names (#1329) and the entropy heuristic is the only check these
    # lines get.
    assert secret_scan.scan(line) == [secret_scan.HIGH_ENTROPY_CLASS], line


def _still_blocked(tokens: list[str]) -> tuple[int, int]:
    was = [token for token in tokens if _old_rule(token)]
    now = [token for token in was if secret_scan.scan(token)]
    return len(was), len(now)


def test_separated_lowercase_and_digit_groups_stay_blocked() -> None:
    rng = random.Random(1328)  # noqa: S311 - a fixed test population
    alphabet = string.ascii_lowercase + string.digits
    tokens = [
        "-".join("".join(rng.choice(alphabet) for _ in range(8)) for _ in range(4))
        for _ in range(2000)
    ]
    was, now = _still_blocked(tokens)
    assert was > 1500
    assert now >= was * 0.97


def test_only_a_ulid_shape_is_exempt_among_26_char_ids() -> None:
    rng = random.Random(1329)  # noqa: S311 - a fixed test population
    base32 = string.ascii_uppercase + "234567"
    crockford = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"
    for prefix, alphabet, length in (
        ("", base32, 26),
        ("09", crockford, 24),
        ("05", crockford, 24),
        ("01U", string.ascii_uppercase, 23),  # U is not a ULID letter
    ):
        tokens = [
            prefix + "".join(rng.choice(alphabet) for _ in range(length))
            for _ in range(2000)
        ]
        was, now = _still_blocked(tokens)
        assert was > 500
        assert now == was


def test_short_groups_and_plus_joined_groups_stay_blocked() -> None:
    # No part is a real word of five letters or more.
    assert secret_scan.scan("qzxv-bnmk-wrtp-ghjl-dfsc") == [
        secret_scan.HIGH_ENTROPY_CLASS
    ]
    # ``+`` is not a separator: this is one run, not five words.
    assert secret_scan.scan("qzxvb+nmkwr+tpghj+ldfsc+yeiua") == [
        secret_scan.HIGH_ENTROPY_CLASS
    ]


# -- key_value_secret: the prefixed and quoted shapes (#1329) ---------------
#
# The value is assembled from parts and reads as fake: mixed case and digits,
# so it is not built of words, and short enough that the entropy heuristic
# never sees it after a ``:``.

_FAKE_VALUE = "FAKE" + "x9Qz" + "7Lw2"
_KV = "key_value_secret"


@pytest.mark.parametrize(
    "line",
    [
        f"MY_SERVICE_API_KEY={_FAKE_VALUE}",
        f"MY_SERVICE_API_KEY: {_FAKE_VALUE}",
        f"export MY_SERVICE_API_KEY='{_FAKE_VALUE}'",
        f"GITHUB_TOKEN: {_FAKE_VALUE}",
        f"db_password: {_FAKE_VALUE}.",
        f"STRIPE_CLIENT_SECRET = {_FAKE_VALUE}",
        f'"api_key": "{_FAKE_VALUE}"',
        f"{{'MY_SERVICE_API_KEY': '{_FAKE_VALUE}'}}",
        f'password: "{_FAKE_VALUE}"',
    ],
)
def test_key_value_matches_prefixed_and_quoted_names(line: str) -> None:
    assert _KV in secret_scan.scan(f"the config held {line} at the time")


@pytest.mark.parametrize(
    "line",
    [f"api_key: {_FAKE_VALUE}", f"api_key:{_FAKE_VALUE}", f"api_key = {_FAKE_VALUE}"],
)
def test_key_value_colon_form_was_already_matched(line: str) -> None:
    # The original pattern took ``[:=]``; pinned, since #1329 listed it as missed.
    assert secret_scan._PATTERNS[_KV].search(line)
    assert _KV in secret_scan.scan(line)


@pytest.mark.parametrize(
    "line",
    [
        "MY_SERVICE_API_KEY: required.",
        '"password": "placeholder"',
        "GITHUB_TOKEN: provided by the workflow",
        "the DB_PASSWORD: rotated weekly by the operator",
        "MY_SERVICE_API_KEY=${MY_SERVICE_API_KEY}",
        "MY_SERVICE_API_KEY: $MY_SERVICE_API_KEY",
        "set SIGNING_TOKEN=%SIGNING_TOKEN% in the shell",
        "api_key: the key you were given",
    ],
)
def test_word_built_values_are_exempt_in_the_added_shapes(line: str) -> None:
    assert secret_scan.scan(line) == [], line


@pytest.mark.parametrize(
    "line",
    [
        f"api_keys: {_FAKE_VALUE}",
        f"api_key_id: {_FAKE_VALUE}",
        f"TOKEN_TYPE: {_FAKE_VALUE}",
        f"max_tokens: {_FAKE_VALUE}",
        f"turnkey: {_FAKE_VALUE}",
        f"mytoken: {_FAKE_VALUE}",
        f"passwords: {_FAKE_VALUE}",
        f"MY_SERVICE_API_KEY {_FAKE_VALUE}",
    ],
)
def test_widened_key_value_does_not_over_match(line: str) -> None:
    # The keyword must end the name, after ``_`` or ``-`` or nothing, and an
    # assignment must follow.
    assert _KV not in secret_scan.scan(line), line


def test_monkey_is_not_a_key_name() -> None:
    # ``key`` inside another word is not a credential name; the long token
    # still reaches the entropy heuristic as before.
    line = "monkey=" + "kJ8xQ2vB9nM4wZ7pR1sT6yU3"
    assert secret_scan.scan(line) == [secret_scan.HIGH_ENTROPY_CLASS]


def test_original_shapes_keep_no_exemption() -> None:
    # The exemption narrows only what #1329 added: a bare keyword assigned a
    # word-built value is still a hit, as it was before.
    assert _KV in secret_scan.scan("password: placeholder")
    assert _KV in secret_scan.scan("api_key=Winter2024")


def test_widening_leaves_the_entropy_class_alone() -> None:
    # A prefixed line the entropy class blocked before is still blocked by it,
    # and one it let through is still let through by it.
    assert secret_scan._has_high_entropy_token("DB_PASSWORD=Winter2024")
    assert not secret_scan._has_high_entropy_token(f"GITHUB_TOKEN: {_FAKE_VALUE}")


# -- key_value_secret: scan time and false positives (#1351 review) ---------

#: A seeded random value, so it is fixed across runs and never a real secret.
_RNG = random.Random(1351)  # noqa: S311 - a fixed test value
_ALNUM = string.ascii_letters + string.digits
_RANDOM_32 = "".join(_RNG.choice(_ALNUM) for _ in range(32))
_RANDOM_14 = "".join(_RNG.choice(_ALNUM) for _ in range(14))


@pytest.mark.parametrize(
    "text",
    [
        ("snake_case_identifier_" * 10_000)[:200_000],
        "a_" * 16_000,
        "a-" * 16_000,
        "API_" * 50_000,
        # An unbounded ``connection_string`` scheme was retried from every
        # start position of a scheme-alphabet run (#1357).
        "a" * 200_000,
        "aA9-" * 50_000,
        "a." * 100_000,
        "fooBarBaz9" * 20_000,
        "api_key: !" + "a" * 200_000,
        # An unbounded password was retried from every ``://`` (#1357).
        "x://u:p" * 30_000,
    ],
    ids=[
        "snake_case_200k",
        "a_underscore_32k",
        "a_hyphen_32k",
        "API_200k",
        "a_200k",
        "aA9-_200k",
        "a._200k",
        "camel_200k",
        "bang_value_200k",
        "dsn_repeat_210k",
    ],
)
def test_scan_time_is_linear_on_long_unspaced_lines(text: str) -> None:
    # A repeated group in front of the keyword backtracked quadratically: the
    # 200k line took minutes. ``propose_correction`` scans its input uncapped.
    started = time.perf_counter()
    secret_scan.scan(text)
    assert time.perf_counter() - started < 2.0


@pytest.mark.parametrize(
    "line",
    [
        # Markdown code spans.
        "Set `MY_SERVICE_API_KEY=${MY_SERVICE_API_KEY}` in compose.",
        "use `GITHUB_TOKEN: provided` here",
        "(`DB_PASSWORD=${DB_PASSWORD}`)",
        # Python code.
        'db_password = os.environ["DB_PASSWORD"]',
        "github_token = settings.GITHUB_TOKEN",
        "self.github_token = config.github_token",
        "tokenizer.pad_token = tokenizer.eos_token",
        'access_token = response.json()["access_token"]',
        "bearer_token = request.headers.get('Authorization')",
        'UNKNOWN_TOKEN = re.compile(r"...")',
        # Type annotations.
        "def f(self, refresh_token: Optional[str]):",
        "access_token: typing.Optional[str]",
        # CI and shell.
        "GITHUB_TOKEN: ${{secrets.GITHUB_TOKEN}}",
        'MY_TOKEN="${MY_TOKEN:-default}"',
        'SERVICE_TOKEN="${SERVICE_TOKEN:-$(cat /path/to/file)}"',
        "DB_PASSWORD=$DB_PASSWORD_FROM_VAULT",
        "DB_PASSWORD=$db_password_from_vault",
        # Config numbers.
        "input_cost_per_token: 1.3e-7",
        "output_cost_per_token: 0.000015",
        # Placeholders.
        '"api_key": "[REDACTED]"',
        '"api_key": "<redacted>"',
        '"password": "********"',
        "OPENAI_API_KEY=<your-key>",
        "OPENAI_API_KEY=sk-...",
        '"api_key": "test-api-key"',
        # Tokenizer and pagination.
        '"eos_token": "<|endoftext|>"',
        '"mask_token": "<mask>"',
        "next_token: 1733812345",
        "sync_token: 2026-12-10",
        "continuation_token: 1a2b3c4d",
        # A number or date under a name with no cursor prefix.
        '"session_token": 1733812345',
        "rotated_token: 2026-12-10",
        # A camelCase name with an uppercase letter before the keyword is not
        # matched (stated limit; ``githubToken`` is matched since #1370).
        f"githubAPIToken: {_FAKE_VALUE}",
    ],
)
def test_code_templates_placeholders_and_numbers_are_not_values(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f"api_key: {_RANDOM_32}",
        f'"api_key": "{_RANDOM_32}"',
        f"{{'api_key': '{_RANDOM_32}'}}",
        f"DB_PASSWORD={_RANDOM_14}",
        f'DB_PASSWORD="{_RANDOM_14}"',
        f"DB_PASSWORD: {_RANDOM_14}",
        f"GITHUB_TOKEN: {_RANDOM_14}",
        # A code span still yields its value once the backtick is trimmed.
        f"set `GITHUB_TOKEN={_RANDOM_14}` first",
        f"set `GITHUB_TOKEN: {_RANDOM_14}`",
        # A value that starts with ``$`` but is not a one-case name.
        "DB_PASSWORD=$" + "Xk9" + "pQ2" + "mLw",
        # Password symbols are part of a value.
        "DB_PASSWORD=" + "Xk9!" + "pQ2@" + "mLw",
        # ``token`` under a prefix that is not a cursor name.
        f"refresh_token: {_RANDOM_14}",
        f"access_token: {_RANDOM_14}",
    ],
)
def test_random_values_are_still_caught(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


# -- key_value_secret: names, tags and placeholders as values (#1351 review 2)

_RANDOM_8 = "".join(_RNG.choice(_ALNUM) for _ in range(8))
_RANDOM_HEX32 = "".join(_RNG.choice("0123456789abcdef") for _ in range(32))
_UUID = str(uuid.UUID(int=_RNG.getrandbits(128)))


@pytest.mark.parametrize(
    "line",
    [
        'headers = {"X-API-Key": api_key}',
        '{"X-Api-Key": API_KEY}',
        "fetch('/x', { headers: { 'X-API-Key': readyKey } })",
        "Client(github_token=gh_tok)",
        "REDIS_PASSWORD = env_str",
        "vault_db_password: !vault |",
        "mqtt_password: !secret mqtt_pw",
        "db_password: !GetAtt DbSecret.Arn",
        "jwt_secret: /etc/jwt/k1",
        "OPENAI_API_KEY=" + "sk-" + "abc123",
        "GITHUB_TOKEN=" + "ghp" + "_xxx",
        f'"client_token": "{_UUID}"',
        '"input_token": "nextToken"',
    ],
)
def test_variables_tags_and_placeholders_are_not_values(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f"next_token: {_RANDOM_14}",
        f"prev_token: {_RANDOM_14}",
        f"previous_token: {_RANDOM_14}",
        f"page_token: {_RANDOM_14}",
        f"continuation_token: {_RANDOM_14}",
        f"cursor_token: {_RANDOM_14}",
        f"sync_token: {_RANDOM_14}",
        f"resume_token: {_RANDOM_14}",
        f'"eos_token": "{_RANDOM_14}"',
        f'"bos_token": "{_RANDOM_14}"',
        f'"pad_token": "{_RANDOM_14}"',
        f'"mask_token": "{_RANDOM_14}"',
        f'"unk_token": "{_RANDOM_14}"',
        f'"sep_token": "{_RANDOM_14}"',
        f'"cls_token": "{_RANDOM_14}"',
        f"cost_per_token: {_RANDOM_14}",
    ],
)
def test_cursor_and_tokenizer_names_exempt_a_credential_shaped_value(
    line: str,
) -> None:
    # Each value is one no other rule exempts, so only the name rule clears it.
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f"export MY_API_KEY={_RANDOM_14}",
        f'export MY_API_KEY="{_RANDOM_14}"',
        f"export MY_API_KEY='{_RANDOM_14}'",
        f'{{"api_key": "{_RANDOM_32}"}}',
        f'{{"client_secret": "{_RANDOM_14}"}}',
        f'{{"db_password":"{_RANDOM_14}"}}',
        f'api_token: "{_RANDOM_14}"',
        f"api_token: '{_RANDOM_14}'",
        f"api_token: {_RANDOM_14}",
        "DB_PASSWORD=" + "Xk9%2B" + "pQ2%3D" + "mLw",
        "MY_SECRET=" + "Ab3+dE5/" + "fG7hJ9==",
        # Base64 may start with ``/``; a lowercase path is the only exempt one.
        "MY_SECRET=" + "/Ab3+dE5/" + "fG7hJ9==",
        "DB_PASSWORD=" + "Xk9!pQ2@" + "mLw#",
        f"--password={_RANDOM_14}",
        f"X-Auth-Token: {_RANDOM_14}",
        f"SERVICE_TOKEN={_RANDOM_8}",
        f"MY_API_KEY={_RANDOM_HEX32}",
        f"MY_API_KEY={_RANDOM_HEX32.upper()}",
        "DB_PASSWORD=$" + "Xk9" + "pQ2" + "mLw",
        f'"apiKey": "{_RANDOM_14}"',
        f"authToken: {_RANDOM_14}",
        f"clientSecret={_RANDOM_14}",
        f"secretKey: {_RANDOM_14}",
        "DB_PASSWORD=" + "k3x9" + "q2m7v8",
        "db_password=" + "xk9q-" + "pz4m",
        # ``page_`` must end the name: a page access token is a credential.
        f"page_access_token: {_RANDOM_14}",
        f"next_refresh_token: {_RANDOM_14}",
    ],
)
def test_credential_values_in_every_quote_style_are_caught(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


def test_a_camel_keyword_needs_its_capitalised_form_after_a_lowercase() -> None:
    # Since #1370 ``githubToken`` and ``myApiKey`` are matched. Stated limit:
    # the hump must be the Capitalised keyword after a lowercase letter or a
    # digit, so an uppercase run or another case still hides it.
    assert _KV in secret_scan.scan(f"githubToken: {_RANDOM_14}")
    assert _KV in secret_scan.scan(f"myApiKey: {_RANDOM_14}")
    assert _KV not in secret_scan.scan(f"GITHUBTOKEN: {_RANDOM_14}")
    assert _KV not in secret_scan.scan(f"myAPIKey: {_RANDOM_14}")
    assert _KV not in secret_scan.scan(f"githubtoken: {_RANDOM_14}")
    assert _KV not in secret_scan.scan(f"githubTOKEN: {_RANDOM_14}")


def test_connection_string_bounds_keep_real_dsns() -> None:
    # A scheme longer than the 32-character bound is still caught by its tail,
    # and a password up to 256 characters still reaches its ``@``.
    long_scheme = "x" * 40 + "+postgresql"
    assert "connection_string" in secret_scan.scan(
        f"{long_scheme}" + "://admin:hunter2@db.fake.internal/prod"
    )
    assert "connection_string" in secret_scan.scan(
        "redis" + "://user:" + "p" * 256 + "@cache.fake.internal"
    )


# -- key_value_secret: the UUID exemption and shape boundaries (#1359) ------

_RNG_1359 = random.Random(1359)  # noqa: S311 - a fixed test value
_UUID_VALUE = str(uuid.UUID(int=_RNG_1359.getrandbits(128)))
#: 36 random characters with no hyphen: the length of a UUID, not its shape.
_RANDOM_36 = "".join(_RNG_1359.choice(_ALNUM) for _ in range(36))
#: Mixed-case groups joined by ``_``: outside the upper-identifier shape.
_MIXED_GROUPS = "aBc1_" + "DeF2_" + "gHi3"
#: lowerCamel with a digit inside a hump: outside the lowerCamel shape.
_CAMEL_DIGITS = "xkq" + "Zt9w" + "Rm4p"


@pytest.mark.parametrize(
    "line",
    [
        f'"stripe_api_key": "{_UUID_VALUE}"',
        f"STRIPE_API_KEY: {_UUID_VALUE}",
        f"  stripe_api_key: '{_UUID_VALUE}'",
        f'"client_secret": "{_UUID_VALUE}"',
        f"OAUTH_CLIENT_SECRET: {_UUID_VALUE}",
        f'  oauth_client_secret: "{_UUID_VALUE.upper()}"',
        f'"password": "{_UUID_VALUE}"',
        f"DB_PASSWORD: {_UUID_VALUE}",
        f"  db_password: '{_UUID_VALUE}'",
    ],
)
def test_a_uuid_credential_is_caught(line: str) -> None:
    # A UUID names a resource only under ``token``; vendors issue UUID keys.
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f'"client_token": "{_UUID_VALUE}"',
        f"client_token: {_UUID_VALUE}",
        f"  idempotency_token: '{_UUID_VALUE.upper()}'",
        f'"token": "{_UUID_VALUE}"',
    ],
)
def test_a_uuid_under_token_is_not_a_value(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        # Kills a UUID shape loosened to any 36 alphanumerics or hyphens.
        f'"client_token": "{_RANDOM_36}"',
        # Kills an upper-identifier shape that accepts mixed case.
        f'"stripe_api_key": "{_MIXED_GROUPS}"',
        # Kills lowerCamel humps that allow digits.
        f'"stripe_api_key": "{_CAMEL_DIGITS}"',
    ],
    ids=["random_36_not_uuid", "mixed_case_groups", "camel_digit_in_hump"],
)
def test_values_just_outside_each_exempt_shape_are_caught(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


# -- review of #1361: pins for the scheme bound and the token-only UUID rule -

_DSN_TAIL = "://" + "u" + ":" + "p" + "@h"


@pytest.mark.parametrize(
    "scheme",
    [
        # A digit before ``://``: a scheme bound of zero misses these.
        "s3",
        "h2",
        # Eight digits after the last letter: a bound under eight misses it.
        "svc" + "20261210",
    ],
)
def test_short_and_digit_ending_schemes_are_caught(scheme: str) -> None:
    assert "connection_string" in secret_scan.scan(scheme + _DSN_TAIL)


#: A UUID with a short suffix: it holds a UUID but is not one.
_UUID_WITH_SUFFIX = _UUID_VALUE + "-" + "q7"
#: 32 hex characters with no hyphen: a UUID's digits, not its shape.
_HEX_32_1359 = "".join(_RNG_1359.choice("0123456789abcdef") for _ in range(32))


def test_the_token_keyword_matches_in_any_case_for_a_uuid() -> None:
    assert _KV not in secret_scan.scan(f"CLIENT_TOKEN: {_UUID_VALUE}")


@pytest.mark.parametrize(
    "line",
    [
        # The UUID must be the whole value, not a part of it.
        f"client_token: {_UUID_WITH_SUFFIX}",
        # The keyword must be ``token`` itself, not one that contains it. The
        # name is quoted or prefixed: the original pattern, which exempts
        # nothing, already matches a bare ``auth_token:``.
        f'"auth_token": "{_UUID_VALUE}"',
        f"MY_AUTH_TOKEN: {_UUID_VALUE}",
        # A UUID's hex digits without its hyphens are not a UUID.
        f"client_token: {_HEX_32_1359}",
    ],
    ids=[
        "uuid_with_suffix",
        "auth_token_quoted",
        "auth_token_prefixed",
        "hex_32_no_hyphens",
    ],
)
def test_only_a_whole_uuid_under_token_is_exempt(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


# -- #1363: UUID access/refresh tokens and braced UUIDs ----------------------

_RNG_1363 = random.Random(1363)  # noqa: S311 - a fixed test value
_UUID_1363 = str(uuid.UUID(int=_RNG_1363.getrandbits(128)))
_BRACED_UUID = "{" + _UUID_1363 + "}"


@pytest.mark.parametrize(
    "line",
    [
        f'"access_token": "{_UUID_1363}"',
        f"ACCESS_TOKEN={_UUID_1363}",
        f"oauth_refresh_token: {_UUID_1363}",
        f'"refresh_token": "{_UUID_1363.upper()}"',
        f'"Refresh-Token": "{_UUID_1363}"',
        f'{{"oauth_access_token":"{_UUID_1363}"}}',
        # A braced UUID is a UUID: still in scope under these names.
        f'"access_token": "{_BRACED_UUID}"',
        # An unclosed brace still unwraps: the trim may have taken the close.
        f'"refresh_token": "{{{_UUID_1363}"',
    ],
)
def test_a_uuid_access_or_refresh_token_is_caught(line: str) -> None:
    # Some OAuth providers issue UUID access and refresh tokens (#1363).
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f'"client_token": "{_UUID_1363}"',
        f"next_token: {_UUID_1363}",
        f'"csrf_token": "{_UUID_1363}"',
        f"GITHUB_TOKEN={_UUID_1363}",
        f'"token": "{_UUID_1363}"',
        # ``access`` must end the prefix: ``access_level_token`` is a plain token.
        f'"access_level_token": "{_UUID_1363}"',
        f'"client_token": "{_BRACED_UUID}"',
        f"x_request_token: {_BRACED_UUID}",
    ],
)
def test_a_uuid_under_a_plain_token_name_stays_exempt(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f'"api_key": "{_BRACED_UUID}"',
        f"DB_PASSWORD={_BRACED_UUID}",
        f'"client_secret": "{_BRACED_UUID.upper()}"',
        f"  stripe_api_key: '{_BRACED_UUID}'",
    ],
)
def test_a_braced_uuid_credential_is_caught(line: str) -> None:
    # The braces fell outside the value shape, so the value was skipped.
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        # Stated limit: only a UUID is unwrapped; other braced values read as
        # code or a template.
        '"password": "{' + "Xk9pQ2" + "mLw" + '}"',
        # The UUID must be the whole braced value.
        f'"api_key": "{{{_UUID_1363}-q7}}"',
    ],
    ids=["braced_non_uuid", "braced_uuid_with_suffix"],
)
def test_only_a_braced_whole_uuid_is_unwrapped(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "text",
    [
        "access_token: {" * 20_000,
        ("refresh_token: {" + _UUID_1363) * 5_000,
        '"access_token": "' * 20_000,
        # Every match reaches the look back before ``token`` and is exempt, so
        # the scan visits all of them: the look back must stay bounded.
        ("client_token: {" + _UUID_1363 + "} ") * 20_000,
    ],
    ids=[
        "open_brace_80k",
        "braced_uuid_repeat_210k",
        "quoted_access_340k",
        "exempt_uuid_repeat_1m",
    ],
)
def test_scan_time_is_linear_on_repeated_token_shapes(text: str) -> None:
    started = time.perf_counter()
    secret_scan.scan(text)
    assert time.perf_counter() - started < 2.0


# -- #1370: escaped JSON, camelCase names, separators and wrapped UUIDs ------

_RNG_1370 = random.Random(1370)  # noqa: S311 - a fixed test value
_UUID_1370 = str(uuid.UUID(int=_RNG_1370.getrandbits(128)))
_RANDOM_1370 = "".join(_RNG_1370.choice(_ALNUM) for _ in range(14))
#: One and two levels of escaping of a double quote: ``\"`` and ``\\\"``.
_ESC = "\\" + '"'
_ESC2 = "\\" * 3 + '"'


def _escaped_pair(name: str, value: str, quote: str = _ESC) -> str:
    return "{" + f"{quote}{name}{quote}:{quote}{value}{quote}" + "}"


@pytest.mark.parametrize(
    "name",
    [
        "api_key",
        "apiKey",
        "password",
        "passwd",
        "pwd",
        "secret",
        "secret_key",
        "access_key",
        "auth_token",
        "client_secret",
        "access_token",
        "refresh_token",
        "db_password",
        "token",
    ],
)
def test_an_escaped_json_pair_is_caught_for_every_keyword(name: str) -> None:
    # A serialized payload in a log line or a transcript escapes its quotes;
    # the backslash before each quote hid every keyword (#1370).
    assert _KV in secret_scan.scan(_escaped_pair(name, _RANDOM_1370))
    assert _KV in secret_scan.scan(_escaped_pair(name, _RANDOM_1370, _ESC2))
    spaced = f"{_ESC}{name}{_ESC}: {_ESC}{_RANDOM_1370}{_ESC}"
    assert _KV in secret_scan.scan(spaced)


@pytest.mark.parametrize(
    "line",
    [
        _escaped_pair("access_token", _UUID_1370),
        _escaped_pair("refresh_token", "{" + _UUID_1370 + "}"),
        _escaped_pair("api_key", _UUID_1370, _ESC2),
    ],
)
def test_an_escaped_json_uuid_credential_is_caught(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        # The exemptions still apply once the escapes are read through.
        _escaped_pair("client_token", _UUID_1370),
        _escaped_pair("next_token", _RANDOM_1370),
        _escaped_pair("password", "placeholder"),
        _escaped_pair("api_key", "${MY_API_KEY}"),
        _escaped_pair("api_key", "test-api-key", _ESC2),
    ],
)
def test_an_escaped_json_pair_keeps_the_value_exemptions(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f"accessToken: {_UUID_1370}",
        f'"refreshToken": "{_UUID_1370}"',
        f'"AccessToken": "{_UUID_1370}"',
        f'"oauthRefreshToken": "{_UUID_1370}"',
        f"githubToken: {_RANDOM_1370}",
        f'"sessionToken": "{_RANDOM_1370}"',
        f"jwtSecret={_RANDOM_1370}",
        f'"dbPassword": "{_RANDOM_1370}"',
        f"myApiKey: {_RANDOM_1370}",
        f'"stripeClientSecret": "{_UUID_1370}"',
        f"oauth2Token: {_RANDOM_1370}",
        _escaped_pair("accessToken", _UUID_1370),
    ],
)
def test_a_camel_case_credential_name_is_caught(line: str) -> None:
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        # A UUID stays exempt under a ``...Token`` name that is not an access
        # or refresh token, as under its snake form.
        f'"nextToken": "{_UUID_1370}"',
        f'"clientToken": "{_UUID_1370}"',
        f"ClientRequestToken: {_UUID_1370}",
        # A cursor name is judged by its last hump.
        f'"nextToken": "{_RANDOM_1370}"',
        f'"NextToken": "{_RANDOM_1370}"',
        f'"nextPageToken": "{_RANDOM_1370}"',
        f"continuationToken: {_RANDOM_1370}",
        f'"eosToken": "{_RANDOM_1370}"',
        # The value rules still apply.
        "githubToken: settings.githubToken",
        '"dbPassword": "placeholder"',
        "maxToken: 4096",
    ],
)
def test_a_camel_case_name_keeps_the_token_and_value_exemptions(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f'"access.token": "{_UUID_1370}"',
        f'"refresh token": "{_UUID_1370}"',
        f"access__token: {_UUID_1370}",
        f'"OAUTH_ACCESS__TOKEN": "{_UUID_1370}"',
        f'"Access Token": "{_UUID_1370}"',
    ],
)
def test_a_uuid_access_token_with_a_dot_space_or_double_underscore_is_caught(
    line: str,
) -> None:
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        # The separators widen only the access/refresh rule.
        f'"client.token": "{_UUID_1370}"',
        f'"request token": "{_UUID_1370}"',
        f"client__token: {_UUID_1370}",
    ],
)
def test_other_dotted_or_spaced_token_names_keep_a_uuid_exempt(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


def test_the_access_prefix_has_no_left_boundary() -> None:
    # Decided in #1370: no boundary, so a UUID stays in scope under a name that
    # merely ends in ``access_token``; the safe direction for a write gate.
    assert _KV in secret_scan.scan(f'"preaccess_token": "{_UUID_1370}"')
    assert _KV in secret_scan.scan(f'"has_access_token": "{_UUID_1370}"')


@pytest.mark.parametrize(
    "line",
    [
        f'"api_key": "{{{{{_UUID_1370}}}}}"',
        f"DB_PASSWORD=({{{_UUID_1370}}})",
        f'"client_secret": "({_UUID_1370})"',
        f'"access_token": "{{{{{_UUID_1370}}}}}"',
        _escaped_pair("password", "({" + _UUID_1370 + "})"),
    ],
)
def test_a_double_braced_or_parenthesised_uuid_credential_is_caught(
    line: str,
) -> None:
    assert _KV in secret_scan.scan(line), line


@pytest.mark.parametrize(
    "line",
    [
        f'"client_token": "({{{_UUID_1370}}})"',
        f'"next_token": "{{{{{_UUID_1370}}}}}"',
        # Only a whole UUID is unwrapped.
        '"password": "({' + _RANDOM_1370 + '})"',
        f'"api_key": "(({_UUID_1370}-q7))"',
    ],
    ids=[
        "client_token_paren_brace",
        "next_token_double_brace",
        "wrapped_non_uuid",
        "wrapped_uuid_with_suffix",
    ],
)
def test_wrapped_values_keep_the_uuid_and_shape_rules(line: str) -> None:
    assert _KV not in secret_scan.scan(line), line


_N_1370 = 400_000


def _fill(unit: str) -> str:
    return (unit * (_N_1370 // len(unit) + 1))[:_N_1370]


@pytest.mark.parametrize(
    "text",
    [
        _fill(_ESC + "password" + _ESC),
        _fill(_ESC + "api_key" + _ESC + ":" + _ESC),
        '"password": "' + "\\" * _N_1370,
        "x_password" + "\\" * _N_1370,
        "a" * _N_1370,
        _fill("aToken"),
        "aToken" + " " * _N_1370,
        _fill("nextPageToken: " + _UUID_1370 + " "),
        _fill("clientToken: " + _UUID_1370 + " "),
        _fill("access__token: {" + _UUID_1370 + "} x_"),
        '"api_key": "' + "{" * _N_1370,
        _fill('"client_token": "({' + _UUID_1370 + '})" '),
    ],
    ids=[
        "escaped_names",
        "escaped_open_pairs",
        "quoted_backslash_value",
        "prefixed_name_backslashes",
        "lowercase_run",
        "camel_token_no_assignment",
        "camel_token_spaces",
        "camel_cursor_uuid_repeat",
        "camel_client_uuid_repeat",
        "double_underscore_repeat",
        "open_braces",
        "wrapped_uuid_repeat",
    ],
)
def test_scan_time_is_linear_on_the_1370_shapes(text: str) -> None:
    started = time.perf_counter()
    secret_scan.scan(text)
    assert time.perf_counter() - started < 2.0


# -- #1370 round 2: a pair inside an earlier pair's value ---------------------


def _mixed_1370(length: int) -> str:
    """A random value with a lowercase letter, an uppercase letter and a digit."""
    while True:
        value = "".join(_RNG_1370.choice(_ALNUM) for _ in range(length))
        if (
            any(c.islower() for c in value)
            and any(c.isupper() for c in value)
            and any(c.isdigit() for c in value)
        ):
            return value


_HEX40_1370 = "".join(_RNG_1370.choice("0123456789abcdef") for _ in range(40))


@pytest.mark.parametrize(
    "line",
    [
        "?pageToken=" + "window" + "&access_token=" + _mixed_1370(8),
        "?pageToken=" + "window" + "&db_password=" + _mixed_1370(10),
        "userToken=" + "window" + ',db_password="' + _mixed_1370(12) + '"',
        "nextToken=" + "window" + ",github_token='" + _HEX40_1370 + "'",
        # The snake form was masked the same way before #1370.
        "?page_token=" + "window" + "&db_password=" + _mixed_1370(10),
        "?next_token=" + "window" + "&x_api_key=" + _mixed_1370(10),
    ],
    ids=[
        "camel_cursor_then_access_token",
        "camel_cursor_then_db_password",
        "camel_word_then_db_password",
        "camel_cursor_then_github_token",
        "snake_cursor_then_db_password",
        "snake_cursor_then_api_key",
    ],
)
def test_a_pair_inside_an_earlier_values_run_is_still_judged(line: str) -> None:
    # The first name's value runs over ``&`` or ``,`` into the second pair
    # and is exempt (a cursor, or not credential-shaped); the search resumes
    # after the first name, so the second pair is judged on its own.
    assert _KV in secret_scan.scan(line)


@pytest.mark.parametrize("pairs", [15, 17, 40, 100])
@pytest.mark.parametrize("cursor", ["pageToken=window&", "page_token=window&"])
def test_an_exempt_first_pair_still_hides_nothing_after_many_nested_names(
    cursor: str, pairs: int
) -> None:
    # Every name inside the run is judged, however many exempt pairs come
    # first; a cap of 16 nested matches once skipped the pair from 17 on.
    line = "?" + cursor * pairs + "db_password=" + _mixed_1370(10)
    assert _KV in secret_scan.scan(line)


def test_a_dense_run_of_non_hits_hides_nothing() -> None:
    # Twenty short non-hits (a dot fails the value shape) inside one
    # 256-character window, then a credential: every name is judged, with no
    # count of matches after which the rest of a value is skipped.
    line = "aToken=x." * 20 + "db_password=" + _mixed_1370(10)
    assert _KV in secret_scan.scan(line)


@pytest.mark.parametrize("name", ["db_password", "dbPassword"])
def test_a_value_over_256_characters_is_judged_on_its_first_256(name: str) -> None:
    # The value is read up to 256 characters; a 400-character random
    # credential is a hit on that prefix.
    value = _mixed_1370(400)
    assert _KV in secret_scan.scan(f"{name}={value}")
    assert _KV in secret_scan.scan(f'"{name}": "{value}"')


_WORDS_1370 = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")


def _word_slug_1370(length: int, sep: str = "-") -> str:
    """Lowercase words joined by *sep*, cut to *length* characters."""
    words = (_WORDS_1370[i % len(_WORDS_1370)] for i in range(length))
    return sep.join(words)[:length].rstrip(sep)


@pytest.mark.parametrize(
    "prefix",
    [
        _word_slug_1370(260),
        _word_slug_1370(260, "_"),
        _word_slug_1370(260, "_").upper(),
        "/usr/local" * 26,
        "1" * 260,
        "$" + "A" * 260,
    ],
    ids=["words", "snake_ident", "upper_ident", "path", "digits", "reference"],
)
@pytest.mark.parametrize("name", ["db_password", "dbPassword"])
def test_a_cut_value_is_not_exempted_by_its_prefix(name: str, prefix: str) -> None:
    # The first 256 characters have an exempt shape, the rest is random: the
    # whole value is a credential, and a cut value is judged by shape alone.
    value = prefix + _mixed_1370(8)
    assert _KV in secret_scan.scan(f"{name}={value}")


@pytest.mark.parametrize("name", ["db_password", "dbPassword"])
def test_a_cut_value_still_needs_the_credential_shape(name: str) -> None:
    # Code punctuation in the first 256 characters is not a value.
    assert _KV not in secret_scan.scan(f"{name}=" + "settings.value" * 30)


@pytest.mark.parametrize("name", ["next_token", "pageToken"])
def test_a_cut_value_still_obeys_the_token_name_rules(name: str) -> None:
    # Cutting skips the value rules, never the name rules: a cursor stays a
    # cursor however long its value.
    assert _KV not in secret_scan.scan(f"{name}=" + _mixed_1370(300))


def test_a_trimmed_tail_across_the_bound_is_judged_trimmed() -> None:
    # 255 random characters then ``),``: the read stops at 256 inside the
    # trailing punctuation, and the shape check runs on the trimmed value.
    line = "db_password=" + _mixed_1370(255) + "),"
    assert _KV in secret_scan.scan(line)


@pytest.mark.parametrize("name", ["db_password", "dbPassword"])
def test_an_exempt_value_of_exactly_256_characters_is_not_cut(name: str) -> None:
    # A value that ends at the bound is whole, so its exemptions still apply.
    value = "/usr/local" * 25 + "/usr/l"
    assert len(value) == 256
    assert _KV not in secret_scan.scan(f"{name}={value} next")
    assert _KV not in secret_scan.scan(f'"{name}": "{value}"')


@pytest.mark.parametrize(
    "unit",
    [
        "aToken=",
        "pageToken=",
        "page_token=x&",
        "next_token=",
        "dbPassword=.",
        "pageToken=abcdefg&",
        "aToken=" + "b" * 300 + " ",
    ],
    ids=[
        "camel_token_assign",
        "camel_cursor_assign",
        "snake_cursor_pairs",
        "snake_cursor_assign",
        "camel_password_dot",
        "camel_cursor_pairs",
        "camel_token_300_run",
    ],
)
def test_resuming_after_the_name_stays_linear(unit: str) -> None:
    # Every match here starts inside an earlier one's value; without the
    # 256-character bound on a value each would rescan the rest of the line.
    def timed(length: int) -> float:
        text = (unit * (length // len(unit) + 1))[:length]
        started = time.perf_counter()
        secret_scan.scan(text)
        return time.perf_counter() - started

    small, large = timed(100_000), timed(400_000)
    assert large < 2.0
    assert large < 10 * small + 0.2
