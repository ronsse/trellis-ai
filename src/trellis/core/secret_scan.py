"""Deterministic secret-scan gate — runs before any memory is written.

The transcript threat model is real: Claude Code session JSONL embeds
secrets-manager read outputs, bearer tokens, env dumps, and private keys. The
distiller is instructed never to quote raw tool output, but distillation is
model-judged and therefore fallible — so a *deterministic* gate runs on
every candidate memory's rendered text before it reaches
:func:`~trellis.ingest_corpus.sync.sync_records`. A positive hit drops the
candidate and increments a per-class counter; the offending content is
**never** logged (only the class name), because a leaked token that reaches
a memory doc would be served back to every future session.

It lives in core (#1318) because it is a pure, dependency-free text check, like
:mod:`trellis.core.text_safety`, with callers in more than one package: session
capture (``trellis_workers``) and the correction checks
(:mod:`trellis.feedback.corrections`), which every correction surface shares.
``trellis_workers.session_capture.secret_scan`` re-exports it.

The regex classes are the ones named in the #255 implementation guide:

* ``key_value_secret`` — ``api_key=...`` / ``password: ...`` style pairs,
  and (#1329) a prefixed name (``MY_SERVICE_API_KEY=...``) or a quoted one
  (``"api_key": "..."``). The two added shapes take only a credential-shaped
  value: not code, a template, a placeholder, a reference, a number or words
  (see :func:`_has_widened_key_value`), except that a value cut at 256
  characters is judged by its credential shape alone; the original shapes
  exempt nothing.
  The keyword matches in any case, so ``apiKey: ...`` or ``authToken: ...``
  is a hit, and (#1370) so is a camelCase name ending in the Capitalised
  keyword (``accessToken: ...``, ``githubToken: ...``) and an escaped-JSON
  pair (``{\"access_token\":\"...\"}``).
* ``bearer_token`` — ``Authorization: Bearer <token>`` headers.
* ``op_ref`` — secrets-manager URI references (the ``op`` URI scheme).
* ``pem_private_key`` — ``-----BEGIN ... PRIVATE KEY-----`` blocks.
* ``connection_string`` — DSNs with a userinfo password segment
  (``scheme://user:pass@host``). Named class because the ``:``/``@``
  delimiters split such strings below the entropy heuristic's length gate.
* ``aws_access_key_id`` — ``AKIA``/``ASIA`` access-key ids. Named class
  because their entropy (~3.7 bits/char) sits below the entropy threshold.
* ``high_entropy_string`` — long base64/hex tokens with high Shannon entropy
  (catches raw API responses and access keys the named patterns miss).

**Honest bounds of the entropy heuristic:** it only considers runs of 20+
``[A-Za-z0-9+/=_-]`` characters and requires >= 4.0 bits/char of Shannon
entropy. Short secrets, secrets broken up by delimiters, and structured
low-entropy credentials fall below one gate or the other — that is what the
named classes are for. A newly verified miss gets a new named class; the
heuristic's length/threshold bounds are not re-tuned per incident.

**What the heuristic deliberately lets through.** Its token alphabet includes
``/``, ``_`` and ``-``, so a long file path, a snake_case identifier or a URL
path is one token, and enough distinct letters put it over the threshold. A
memory that names the file or function it is about is the memory worth
keeping, so a token built only of *word-shaped* parts is not a credential
(:func:`_is_built_of_words`): every part between separators is lowercase,
uppercase, Capitalised or CamelCase letters with optional trailing digits, a
number, or a ULID, and at least one part holds a real word. One part that
mixes case and digits the way random text does keeps the whole token in
scope. A ``NAME=value`` token is never exempt when the text before its last
``=`` contains ``pass``, ``pwd``, ``secret``, ``token``, ``key``, ``cred``,
``salt`` or ``signing``, because this heuristic is the only check a line such
as ``PGPASSWORD=...``, ``JWT_SIGNING=...`` or a word-built
``DB_PASSWORD=Winter2024`` gets: ``key_value_secret`` matches a prefixed name
only when the keyword ends it and the value is credential-shaped and not built
of words. The match
is a substring, so an ordinary setting whose name contains one of those words
stays blocked when it is long enough.

Limits, stated rather than fixed. A hex string never reaches 4.0 bits/char,
so a bare hex key passes, as it did before. Letters of one case shape in
separated groups of sixteen or fewer read as words and pass even when random,
and so does a passphrase of joined dictionary words or CamelCase words outside
a credential-named assignment. A ULID is exempt, so a ULID used as a bearer
token passes. An opaque mixed-case id that is not a secret is still blocked.
"""

from __future__ import annotations

import math
import re

#: The secrets-manager URI scheme, assembled from parts so the literal scheme
#: string never appears verbatim in source (keeps repo secret-scanners quiet).
_OP_SCHEME = "op:" + "//"

#: Minimum token length considered for the entropy heuristic. Shorter
#: strings rarely carry enough bits to distinguish a secret from prose.
_ENTROPY_MIN_LEN = 20

#: Shannon-entropy threshold (bits per character) above which a long
#: secret-shaped token is treated as a credential. English prose sits near
#: ~3.0-4.0 over its alphabet; random base64/hex tokens exceed ~4.0.
_ENTROPY_THRESHOLD = 4.0

#: The credential names ``key_value_secret`` looks for.
_KEY_VALUE_KEYWORDS = (
    r"api[_-]?key|secret(?:[_-]?key)?|access[_-]?key|"
    r"auth[_-]?token|token|password|passwd|pwd|client[_-]?secret"
)

#: The same names as a camelCase hump (#1370): each keyword Capitalised, so
#: the widened shapes can match it after a lowercase letter or a digit
#: (``accessToken``, ``githubToken``, ``myApiKey``, ``jwtSecret``).
_KEY_VALUE_CAMEL_KEYWORDS = (
    r"Api[_-]?Key|Secret(?:[_-]?Key)?|Access[_-]?Key|"
    r"Auth[_-]?Token|Token|Password|Passwd|Pwd|Client[_-]?Secret"
)

#: The class name of the ``name = value`` pattern, kept as a constant because
#: :func:`scan` also reports it for the widened shapes below.
KEY_VALUE_CLASS = "key_value_secret"

#: Named, ordered regex classes. The values are compiled once at import.
_PATTERNS: dict[str, re.Pattern[str]] = {
    # The original shape: the keyword as a whole name, then ``:`` or ``=``.
    # A match is a hit whatever the value is.
    KEY_VALUE_CLASS: re.compile(
        rf"(?i)\b(?:{_KEY_VALUE_KEYWORDS})\b\s*[:=]\s*['\"]?[^\s'\"]{{6,}}"
    ),
    "bearer_token": re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/\-]{10,}=*"),
    "op_ref": re.compile(re.escape(_OP_SCHEME) + r"[^\s'\"]+"),
    "pem_private_key": re.compile(r"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
    # Any URI whose userinfo carries a password segment (user:pass@host).
    # Plain URLs (no "@") and passwordless userinfo (git@host) don't match.
    # The scheme and the password are bounded (#1357): unbounded, a long run
    # of scheme characters, or a line of repeated ``x://u:p``, was retried
    # from every start position and scanned in quadratic time. A match may
    # start inside a longer run, so a longer scheme is still caught when a
    # letter falls within its last 32 characters; one whose last 32 are all
    # digits, ``+``, ``.`` or ``-`` (``a`` then 32 digits) is not caught, and
    # neither is a password longer than 256 characters. Known gap (#1363): a
    # random password that long is still caught by ``high_entropy_string``,
    # but a long ``%``-encoded one (``%`` is outside that check's alphabet,
    # which splits it into short runs) is caught by nothing. It is left open:
    # no second check is added for it.
    "connection_string": re.compile(
        r"[A-Za-z][A-Za-z0-9+.\-]{0,31}://[^\s/:@'\"]+:[^\s@'\"]{1,256}@"
    ),
    # AWS long-lived (AKIA) / temporary (ASIA) access-key ids — structured,
    # low-entropy by construction, so the entropy heuristic never sees them.
    "aws_access_key_id": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
}

#: The most characters of a value :data:`_KEY_VALUE_WIDENED_RE` reads.
_MAX_VALUE_CHARS = 256

#: The shapes ``key_value_secret`` gained in #1329: a name that ends in the
#: keyword after a ``_`` prefix (``MY_SERVICE_API_KEY=``, ``db_password:``;
#: a ``-`` prefix such as ``db-password`` already matched the original
#: pattern, since ``-`` ends a word) and a quoted name (``"api_key": "..."``,
#: the JSON and dict form). A plain ``api_key: value`` already matched. The
#: keyword must end the name, so ``api_keys``, ``api_key_id`` and ``monkey``
#: do not match. The lookbehind alone admits a prefix: ``_`` and ``-`` are not
#: in ``[A-Za-z0-9]``, so the keyword may start right after either. The match
#: ignores case, so ``apiKey``, ``authToken``, ``clientSecret`` and
#: ``secretKey`` match. A keyword after a camelCase prefix matches as a
#: Capitalised hump after a lowercase letter or a digit (#1370,
#: :data:`_KEY_VALUE_CAMEL_KEYWORDS`): ``accessToken``, ``AccessToken``,
#: ``githubToken``, ``myApiKey``. One after an uppercase letter
#: (``GITHUBTOKEN``, ``myAPIKey``) or in another case (``githubtoken``,
#: ``githubTOKEN``) still does not. This pattern also matches every
#: original shape; :func:`scan` only consults it when the original pattern did
#: not match, so those keep their unexempted verdict.
#:
#: A quote around the name or the value may be escaped with up to three
#: backslashes (#1370), so a serialized payload in a log line or a transcript
#: (``{\"access_token\":\"...\"}``, and once more escaped) is matched like
#: the plain JSON form. A third level of serialization (a quote after seven
#: backslashes) is still not matched.
#:
#: A value is read up to :data:`_MAX_VALUE_CHARS` characters (#1370), which
#: keeps the search linear when a non-hit resumes after its name
#: (:func:`_has_widened_key_value`): each match reads at most that far past
#: its name. A longer value is judged on its first 256 characters, by their
#: shape alone (:func:`_is_widened_hit`).
#:
#: No repeated group may sit in front of the keyword: an earlier
#: ``(?:[A-Za-z0-9]+[_-])*`` prefix backtracked quadratically, so one long
#: line of ``snake_case_`` text took minutes to scan. Every repeat here is
#: bounded or is followed by a character it cannot take.
_KEY_VALUE_WIDENED_RE = re.compile(
    r"(?i)(?:(?<![A-Za-z0-9])"
    rf"(?P<keyword>{_KEY_VALUE_KEYWORDS})"
    rf"|(?-i:(?<=[a-z0-9])(?P<camel>{_KEY_VALUE_CAMEL_KEYWORDS})))"
    r"\b\\{0,3}['\"]?\s*[:=]\s*\\{0,3}['\"]?"
    rf"(?P<value>[^\s'\"]{{6,{_MAX_VALUE_CHARS}}})"
)

#: A character that would have extended a value past :data:`_MAX_VALUE_CHARS`.
_VALUE_CHAR_RE = re.compile(r"[^\s'\"]")

#: Punctuation a value picks up from the sentence or structure around it,
#: including the backtick that closes a Markdown code span and the backslash
#: that escapes a closing quote (``\"``).
_VALUE_TRIM = ".,;:)]}>`\\"

#: Characters a UUID value may be wrapped in: ``{uuid}`` (the registry and
#: .NET form), ``{{uuid}}`` and ``({uuid})`` (#1363, #1370). The trim above
#: already took the closing ones.
_UUID_WRAPPERS = "{("

#: The shape a credential value has: the entropy heuristic's token alphabet,
#: plus ``$`` and the symbols a password adds (``!@#%^&~``). Code and template
#: punctuation is left out (``.`` ``(`` ``[`` ``{`` ``<`` ``*`` ``|`` ``:``
#: and the backtick), so an attribute access (``settings.GITHUB_TOKEN``), a
#: call, a subscript, a type annotation, a ``${{ ... }}`` or ``${NAME:-x}``
#: template, a ``<placeholder>`` or ``[REDACTED]`` and a ``****`` mask are not
#: values. A secret that holds one of those characters (a JWT) is left to the
#: entropy heuristic and ``bearer_token``.
_VALUE_SHAPE_RE = re.compile(r"[A-Za-z0-9+/=_\-$!@#%^&~]{6,}")

#: A value with no letter: a number, a timestamp, a date, a version. Digits
#: never reach the entropy threshold (log2(10) < 4.0 bits/char), so the
#: entropy heuristic treats them as not credentials too.
_NO_LETTER_RE = re.compile(r"[^A-Za-z]+")

#: A reference to a value held elsewhere, not the value itself: ``${NAME}``
#: with its braces paired, ``$NAME`` in one case (``$DB_PASSWORD``,
#: ``$db_password``), ``%NAME%``. A mixed-case ``$Xk9pQ2mLw`` is a value that
#: starts with ``$``, not a reference.
_VALUE_REFERENCE_RE = re.compile(
    r"\$\{[A-Za-z_][A-Za-z0-9_]*\}"
    r"|\$(?:[A-Z_][A-Z0-9_]*|[a-z_][a-z0-9_]*)"
    r"|%[A-Za-z_][A-Za-z0-9_]*%"
)

#: Name prefixes under which ``token`` is a text token or a page cursor, not
#: a credential: ``next_token``, ``continuation_token``, ``eos_token``,
#: ``pad_token``, ``cost_per_token``. Checked only for the keyword ``token``.
#: A camelCase name (``nextToken``, ``nextPageToken``, ``NextToken``) is
#: judged by its last hump (:data:`_LAST_CAMEL_HUMP_RE`) against the same
#: words.
_NON_CREDENTIAL_TOKEN_PREFIXES: frozenset[str] = frozenset(
    (
        "next",
        "prev",
        "previous",
        "page",
        "continuation",
        "cursor",
        "sync",
        "resume",
        "eos",
        "bos",
        "pad",
        "mask",
        "unk",
        "sep",
        "cls",
        "per",
    )
)
_NON_CREDENTIAL_TOKEN_PREFIX_RE = re.compile(
    r"(?i)(?<![A-Za-z0-9])(?:"
    + "|".join(sorted(_NON_CREDENTIAL_TOKEN_PREFIXES))
    + r")[_-]$"
)

#: The last hump of a camelCase name, read in the bounded look back before a
#: camelCase ``Token``: ``Page`` in ``nextPage``, ``next`` in ``next``.
_LAST_CAMEL_HUMP_RE = re.compile(r"(?:[A-Z]|(?<![A-Za-z0-9]))[a-z0-9]+$")

#: Values that name something rather than hold a secret. A generated secret
#: mixes case or interleaves digits, so none of these shapes admits one:
#:
#: * a one-case identifier of two or more ``_``/``-`` parts, digits only at a
#:   part's end: a variable (``api_key``, ``API_KEY``, ``gh_tok``,
#:   ``env_str``) or a placeholder (``sk-abc123``, ``ghp_xxx``);
#: * a lowerCamel identifier with no digit (``apiKey``, ``nextToken``), each
#:   hump three or more letters;
#: * a YAML tag (``!vault``, ``!secret``, ``!GetAtt``);
#: * a lowercase absolute or relative path of two or more segments
#:   (``/etc/jwt/k1``, ``~/keys/dev``).
#:
#: A UUID is exempt only under the keyword ``token``, and not when the name
#: ends in ``access_token`` or ``refresh_token``
#: (:data:`_NON_CREDENTIAL_TOKEN_UUID_RE`).
_NON_SECRET_VALUE_SHAPES: tuple[re.Pattern[str], ...] = (
    re.compile(r"[a-z]+[0-9]*(?:[_-][a-z]+[0-9]*)+"),
    re.compile(r"[A-Z]+[0-9]*(?:[_-][A-Z]+[0-9]*)+"),
    re.compile(r"[a-z]+(?:[A-Z][a-z]{2,})+"),
    re.compile(r"![A-Za-z_]+"),
    re.compile(r"(?:~|\.{1,2})?(?:/[a-z0-9_\-]+){2,}/?"),
)

#: A UUID, which under the keyword ``token`` names a request or a resource
#: (``client_token``, an idempotency key), as a ULID does for the entropy
#: heuristic. Checked only for the keyword ``token``, like
#: :data:`_NON_CREDENTIAL_TOKEN_PREFIX_RE`: many vendors issue UUID API keys
#: and passwords, so a UUID under ``api_key``, ``client_secret`` or
#: ``password`` is a hit (#1359). Some OAuth providers issue UUID access and
#: refresh tokens, so a name ending in ``access_token`` or ``refresh_token``
#: (:data:`_OAUTH_TOKEN_PREFIX_RE`) keeps a UUID in scope too (#1363).
_NON_CREDENTIAL_TOKEN_UUID_RE = re.compile(
    r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

#: The text just before ``token`` when the name ends in ``access_token`` or
#: ``refresh_token`` (``oauth_refresh_token``, ``ACCESS-TOKEN``). Searched in
#: the same bounded look back as :data:`_NON_CREDENTIAL_TOKEN_PREFIX_RE`. The
#: separator may also be ``.``, a space or ``__`` (``access.token``,
#: ``"access token"``, ``ACCESS__TOKEN``), or nothing, for a camelCase name
#: (``accessToken``, ``oauthRefreshToken``) (#1370); nothing is possible only
#: there, since the snake form's keyword follows a non-alphanumeric
#: character.
#:
#: There is no left boundary on ``access`` or ``refresh``, by choice (#1370):
#: ``preaccess_token`` and ``has_access_token`` count as access tokens too.
#: The only effect is to keep a UUID value in scope, the safe direction for a
#: gate that drops content, and it matches "a name ending in
#: ``access_token``".
_OAUTH_TOKEN_PREFIX_RE = re.compile(r"(?i)(?:access|refresh)(?:[_\-. ]|__)?$")

#: A run of letters long enough to be a word, for a value: four letters, one
#: fewer than :data:`_REAL_WORD_RE`, so ``test-api-key`` reads as words.
_VALUE_WORD_RE = re.compile(r"[a-z]{4,}|[A-Z][a-z]{3,}|[A-Z]{4,}")

#: Token shape fed to the entropy heuristic (base64 / hex / url-safe).
_TOKEN_RE = re.compile(rf"[A-Za-z0-9+/=_\-]{{{_ENTROPY_MIN_LEN},}}")

#: Separators inside a token that paths, identifiers and ``key=value`` text
#: are built with. ``+`` is left out: it occurs in base64, not in names.
_PART_SEPARATORS_RE = re.compile(r"[/_\-=]+")

#: A part that reads as a word or a counter, not as random text: ``capture``,
#: ``HTTP``, ``Session``, ``v2``, ``1327``. Mixed case inside one part
#: (``aB3xY``) is what random base64 looks like and does not match. A run of
#: one case is capped at 16 letters, so an unbroken 20-letter random string is
#: not mistaken for a word.
_WORD_PART_RE = re.compile(
    r"(?:[a-z]{1,16}|[A-Z]{1,16}|[A-Z][a-z]{1,15}|(?:[A-Z][a-z]{2,15}){2,})"
    r"[0-9]*|[0-9]+"
)

#: A run of letters long enough to be a word. Random text split at separators
#: yields short parts that are word-shaped by chance (``Xq``, ``k3``); it does
#: not yield five same-case letters in a row, so one such part is required.
_REAL_WORD_RE = re.compile(r"[a-z]{5,}|[A-Z][a-z]{4,}|[A-Z]{5,}")

#: A ULID: 26 Crockford base32 characters, the first at most ``7``. Trellis
#: ids are ULIDs. Base32 secrets (TOTP seeds) use ``A-Z2-7`` and cannot start
#: with ``0``, so the leading-zero requirement keeps them in scope.
# A ULID minted between 2004 and 2039 starts ``01``; RFC 4648 base32 has no
# ``0`` or ``1``, so a base32 secret cannot match.
_ULID_RE = re.compile(r"01[0-9A-HJKMNP-TV-Z]{24}")
_CREDENTIAL_NAME_RE = re.compile(
    r"pass|pwd|secret|token|key|cred|salt|signing", re.IGNORECASE
)


def _is_built_of_words(token: str, real_word: re.Pattern[str] = _REAL_WORD_RE) -> bool:
    """``True`` iff every separator-delimited part of *token* is word-shaped."""
    # The last ``=``: ``--from-literal=DB_PASSWORD=value`` names a credential.
    name, assigned, _value = token.rpartition("=")
    if assigned and _CREDENTIAL_NAME_RE.search(name):
        return False
    parts = [part for part in _PART_SEPARATORS_RE.split(token) if part]
    if not parts or not all(
        _WORD_PART_RE.fullmatch(part) or _ULID_RE.fullmatch(part) for part in parts
    ):
        return False
    return any(_ULID_RE.fullmatch(part) or real_word.search(part) for part in parts)


def _has_widened_key_value(text: str) -> bool:
    """``True`` iff a #1329 shape assigns a value that looks like a credential.

    A value (trailing punctuation and a closing backtick trimmed) is a hit only
    when all of these hold:

    * it is credential-shaped (:data:`_VALUE_SHAPE_RE`, six or more
      characters), so code, templates, placeholders and masks are not values;
    * it is not a ``${NAME}`` / ``$NAME`` / ``%NAME%`` reference;
    * it holds a letter, so a number, a date or a timestamp is not a value;
    * it is not built of words (:func:`_is_built_of_words`, with a four-letter
      word, :data:`_VALUE_WORD_RE`), so ``MY_SERVICE_API_KEY: required`` or
      ``"api_key": "test-api-key"`` in prose is not a hit;
    * it is not a variable name, a YAML tag or a lowercase path
      (:data:`_NON_SECRET_VALUE_SHAPES`), so ``{"X-API-Key": api_key}``,
      ``db_password: !vault`` or ``jwt_secret: /etc/jwt/k1`` is not a hit;
    * the keyword is not ``token`` with a UUID value
      (:data:`_NON_CREDENTIAL_TOKEN_UUID_RE`) under a name that does not end
      in ``access_token`` or ``refresh_token``, nor ``token`` under a cursor
      or tokenizer prefix (:data:`_NON_CREDENTIAL_TOKEN_PREFIX_RE`).

    A value cut at :data:`_MAX_VALUE_CHARS` characters (the next character
    would have extended it) skips every value rule above except the shape
    check: its first 256 characters are judged by :data:`_VALUE_SHAPE_RE`
    alone, since the reference, no-letter, word and identifier, tag and path
    rules describe a whole value. The ``token`` name rules still apply.

    A UUID after opening braces or parentheses (``{uuid}``, the registry and
    .NET form, ``{{uuid}}``, ``({uuid})``) is judged as the bare UUID (#1363,
    #1370): the wrapper is outside the credential shape, so these shapes
    skipped it under every keyword. Other wrapped values are still code or
    templates, not values.

    These only narrow what these shapes add: before #1329 such a line reached
    the entropy heuristic alone, and that heuristic still sees it and still
    refuses its exemption to a credential-named ``NAME=value`` token. A
    keyword alone in any case (``apiKey``, ``authToken``, ``clientSecret``)
    is matched, and so is a Capitalised keyword after a camelCase prefix
    (``accessToken``, ``githubToken``, ``myApiKey``, #1370); a camelCase
    ``...Token`` name gets cursor and UUID rules like its snake form's,
    judged by its last hump (``nextPageToken`` is a cursor, ``clientToken``
    keeps a UUID exempt, ``accessToken`` does not). The hump must be a whole
    cursor word read within the 16-character look back, so a lowercase run
    before it (``xxxcontinuationToken``) or a hump the look back cuts off is
    not a cursor: the camel form exempts less, never more.
    """
    # A value runs to the next space or quote, so it can swallow a later pair
    # on the same line (``?pageToken=x&access_token=...``). When a match is
    # not a hit, the search resumes just after its name, not after its value,
    # so a pair inside that value is still judged (#1370). Resuming there
    # skips no match: a name that starts inside another name must end where
    # it does, since only escapes, a quote and spaces come before the ``:``
    # or ``=``, so the two assign the same value. The value is bounded to
    # _MAX_VALUE_CHARS, so each match reads at most that far past its name,
    # and the scan stays linear with no cap on how many matches share a run.
    pos = 0
    while (match := _KEY_VALUE_WIDENED_RE.search(text, pos)) is not None:
        if _is_widened_hit(text, match):
            return True
        name = "camel" if match.group("camel") is not None else "keyword"
        pos = match.end(name)
    return False


def _is_widened_hit(text: str, match: re.Match[str]) -> bool:
    """``True`` iff one :data:`_KEY_VALUE_WIDENED_RE` *match* is a hit.

    A value cut at :data:`_MAX_VALUE_CHARS` is judged on that prefix by its
    shape alone. The value exemptions (a reference, no letter, built of
    words, an identifier, a tag or a path) each describe the whole value, and
    a prefix can have the shape when the rest does not (a path of 260
    characters, then a random tail), so a cut value is not exempted by them.
    The name rules still apply.
    """
    raw = match.group("value")
    value = _unwrap_uuid(raw.rstrip(_VALUE_TRIM))
    cut = len(raw) == _MAX_VALUE_CHARS and bool(_VALUE_CHAR_RE.match(text, match.end()))
    if cut:
        if not _VALUE_SHAPE_RE.fullmatch(value):
            return False
    elif not _is_credential_value(value):
        return False
    camel = match.group("camel")
    keyword = camel if camel is not None else match.group("keyword")
    if keyword.lower() == "token":
        # A bounded look back, so a long line costs no more than a short one.
        before = text[max(0, match.start() - 16) : match.start()]
        if _NON_CREDENTIAL_TOKEN_UUID_RE.fullmatch(
            value
        ) and not _OAUTH_TOKEN_PREFIX_RE.search(before):
            return False
        if _is_cursor_token_name(before, camel=camel is not None):
            return False
    return True


def _is_credential_value(value: str) -> bool:
    """``True`` iff *value* passes every value rule of the widened shapes."""
    if not _VALUE_SHAPE_RE.fullmatch(value):
        return False
    if _VALUE_REFERENCE_RE.fullmatch(value) or _NO_LETTER_RE.fullmatch(value):
        return False
    if _is_built_of_words(value, _VALUE_WORD_RE):
        return False
    return not any(shape.fullmatch(value) for shape in _NON_SECRET_VALUE_SHAPES)


def _unwrap_uuid(value: str) -> str:
    """Return the UUID inside *value*'s opening wrappers, else *value* as is."""
    inner = value.lstrip(_UUID_WRAPPERS)
    if inner != value and _NON_CREDENTIAL_TOKEN_UUID_RE.fullmatch(inner):
        return inner
    return value


def _is_cursor_token_name(before: str, *, camel: bool) -> bool:
    """``True`` iff the name ending at *before* + ``token`` is a cursor name."""
    if not camel:
        return bool(_NON_CREDENTIAL_TOKEN_PREFIX_RE.search(before))
    hump = _LAST_CAMEL_HUMP_RE.search(before)
    return hump is not None and hump.group(0).lower() in _NON_CREDENTIAL_TOKEN_PREFIXES


#: The high-entropy class name, kept as a constant so callers can special-case.
HIGH_ENTROPY_CLASS = "high_entropy_string"

#: The full set of class names this module can report (stable public list).
SECRET_CLASSES: tuple[str, ...] = (*_PATTERNS.keys(), HIGH_ENTROPY_CLASS)


def _shannon_entropy(token: str) -> float:
    """Return the Shannon entropy (bits/char) of *token*."""
    if not token:
        return 0.0
    counts: dict[str, int] = {}
    for char in token:
        counts[char] = counts.get(char, 0) + 1
    length = len(token)
    return -sum(
        (count / length) * math.log2(count / length) for count in counts.values()
    )


def _has_high_entropy_token(text: str) -> bool:
    """``True`` iff *text* holds a long, high-entropy secret-shaped token."""
    for match in _TOKEN_RE.finditer(text):
        token = match.group(0)
        # A run of digits (a big number, a hash id) or a single repeated
        # character is not a credential; entropy separates them cleanly.
        if _shannon_entropy(token) < _ENTROPY_THRESHOLD:
            continue
        if not _is_built_of_words(token):
            return True
    return False


def scan(text: str) -> list[str]:
    """Return the sorted names of every secret class matched in *text*.

    Never returns or logs the matched substring — only the class labels, so
    a caller can increment counters and drop content without re-leaking it.
    """
    hits: set[str] = set()
    for name, pattern in _PATTERNS.items():
        if pattern.search(text):
            hits.add(name)
    if KEY_VALUE_CLASS not in hits and _has_widened_key_value(text):
        hits.add(KEY_VALUE_CLASS)
    if _has_high_entropy_token(text):
        hits.add(HIGH_ENTROPY_CLASS)
    return sorted(hits)


def contains_secret(text: str) -> bool:
    """``True`` iff any secret class matches — the hard write gate."""
    return bool(scan(text))
