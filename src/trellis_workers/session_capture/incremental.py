"""Judge only what a session added since the judge last read it.

A long-lived session is appended to across several nights. The watermark's
``(mtime, size)`` cursor sees that the file changed and the sweep used to
re-parse it and hand the judge the whole conversation again, capped at
:func:`~trellis_workers.session_capture.distill.max_salient_chars` by keeping
the **head**. So every night after the first the judge read the same opening
of the session it had already distilled, re-wrote those facts in new words
(which exact-hash deduplication cannot catch), and the material actually added
since sat past the cap, unread.

:func:`plan_judge` decides, from the session's recorded
:class:`~trellis_workers.session_capture.watermark.JudgeProgress`, which turns
the judge reads this time:

* **full** — never judged (or no usable progress): exactly as before.
* **reset** — the recorded turns no longer match the transcript's opening
  turns (it shrank, or was rewritten): a full judge, counted apart.
* **incremental** — the session grew: the judge reads the turns after the
  recorded ones, with a bounded tail of the earlier text as read-only context.
* **too_little_new** — the session grew by less than ``min_new_chars`` of
  conversation and its file is still active (written to within
  :data:`IDLE_JUDGE_AFTER_SECONDS`), or it added no turn at all: nothing is
  judged now and the progress stays where it was. A short remainder of a
  session that has gone idle is judged anyway (**incremental**), so the last
  turns of a finished session are never left unread.
"""

from __future__ import annotations

import copy
import hashlib
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING

from trellis_workers.session_capture.watermark import JudgeProgress

if TYPE_CHECKING:
    from collections.abc import Sequence

    from trellis_workers.session_capture.models import SessionDigest, Turn

#: Least new conversation, in characters of salient text, that is worth a
#: judge call on a session judged before. Below it the session is skipped and
#: counted (``sessions_skipped_little_new``); its progress does not move, so
#: the material is judged once the session grows further.
DEFAULT_MIN_NEW_CHARS = 500

#: Most characters of already-judged text shown to the judge, as read-only
#: context, ahead of the new turns. Charged against the same salient cap as the
#: new turns, so the prompt never grows past what a full judge could send.
DEFAULT_PRIOR_CONTEXT_CHARS = 1500

#: A session whose file has not been written to for this long is treated as
#: finished: a remainder shorter than ``min_new_chars`` is judged rather than
#: held for growth that will not come. Measured from the file's mtime against
#: the sweep's clock.
IDLE_JUDGE_AFTER_SECONDS = 12 * 60 * 60

#: Consecutive sweeps a session judged before may answer with a reply that does
#: not parse before its cursor moves anyway. Its progress still does not, so the
#: unread turns are judged when the file next changes; without the limit a
#: reply that never parses would cost one judge call a night for good.
MAX_MALFORMED_RETRIES = 3

#: ``reason`` of the marker that opens a prior-context tail cut from its head.
PRIOR_CONTEXT_ELISION_REASON = "prior_context"


class JudgeMode(StrEnum):
    """What the judge reads of one session this sweep."""

    FULL = "full"
    RESET = "reset"
    INCREMENTAL = "incremental"
    TOO_LITTLE_NEW = "too_little_new"


@dataclass(frozen=True)
class JudgePlan:
    """The judge input for one session: which turns, and what context."""

    mode: JudgeMode
    #: Index of the first turn the judge reads (``0`` for a full judge).
    start: int = 0
    #: Read-only text from before :attr:`start`, or ``None`` for a full judge.
    prior_context: str | None = None


def turns_fingerprint(turns: Sequence[Turn]) -> str:
    """A stable digest of *turns*' roles and texts, in order."""
    hasher = hashlib.sha256()
    for turn in turns:
        for part in (turn.role, turn.text):
            encoded = part.encode("utf-8", errors="surrogatepass")
            hasher.update(len(encoded).to_bytes(8, "big"))
            hasher.update(encoded)
    return hasher.hexdigest()


def _tail(text: str, max_chars: int) -> str:
    """The last *max_chars* of *text*, the cut marked at the front."""
    if len(text) <= max_chars:
        return text
    dropped = len(text) - max_chars
    return (
        f'<elided chars="{dropped}" original_size_chars="{len(text)}" '
        f'reason="{PRIOR_CONTEXT_ELISION_REASON}" />\n' + text[-max_chars:]
    )


def slice_digest(digest: SessionDigest, start: int) -> SessionDigest:
    """A copy of *digest* whose conversation starts at turn *start*.

    Everything else (signals, tool rollup, pack ids, outcome) is the whole
    session's, as the full judge sees it. ``start == 0`` returns *digest*
    itself, so a full judge reads exactly the object it always did.
    """
    if start == 0:
        return digest
    sliced = copy.copy(digest)
    sliced.turns = list(digest.turns[start:])
    return sliced


def _salient_before(digest: SessionDigest, end: int) -> str:
    """The salient text of the turns before *end*."""
    head = copy.copy(digest)
    head.turns = list(digest.turns[:end])
    return head.salient_text


def plan_judge(
    digest: SessionDigest,
    progress: JudgeProgress | None,
    *,
    min_new_chars: int = DEFAULT_MIN_NEW_CHARS,
    prior_context_chars: int = DEFAULT_PRIOR_CONTEXT_CHARS,
    idle: bool = False,
) -> JudgePlan:
    """Decide what the judge reads of *digest*, given its recorded progress.

    *idle* says the session's file has not changed for
    :data:`IDLE_JUDGE_AFTER_SECONDS`; a short remainder is then judged. A
    session with no turn past the recorded ones is never judged.
    """
    if progress is None:
        return JudgePlan(JudgeMode.FULL)
    judged = progress.turns
    if judged > len(digest.turns) or (
        turns_fingerprint(digest.turns[:judged]) != progress.fingerprint
    ):
        return JudgePlan(JudgeMode.RESET)
    new_text = slice_digest(digest, judged).salient_text
    no_new_turn = judged == len(digest.turns)
    if no_new_turn or (len(new_text) < min_new_chars and not idle):
        return JudgePlan(JudgeMode.TOO_LITTLE_NEW, start=judged)
    prior = _tail(_salient_before(digest, judged), prior_context_chars)
    return JudgePlan(JudgeMode.INCREMENTAL, start=judged, prior_context=prior)


def progress_after(
    digest: SessionDigest, plan: JudgePlan, turns_read: int
) -> JudgeProgress | None:
    """The progress to record once the judge has read *turns_read* new turns.

    ``None`` when the judge read nothing at all, so nothing is claimed.
    """
    judged = plan.start + turns_read
    if judged < 1:
        return None
    return JudgeProgress(
        turns=judged, fingerprint=turns_fingerprint(digest.turns[:judged])
    )
