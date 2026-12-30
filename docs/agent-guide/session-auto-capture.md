# Claude Code session auto-capture — install runbook

Auto-capture reads local Claude Code transcripts, distils durable operator
memories with a local model, hard-gates them against secret leakage, and
writes survivors into Trellis through the sanctioned
[`sync_records`](../../src/trellis/ingest_corpus/sync.py) seam.

**Client-side by design (ADR #257).** No transcript parser lives in `trellis`
core: transcript formats churn per harness (Claude Code, and later others),
so the reader + distiller live in `trellis_workers.session_capture` and the
core surface ends at the existing document-ingest APIs. Trellis ingests
normalized documents; format conversion is the client's pre-step.

This runbook is the **machine-side install** — it is executed by the operator
(or the orchestrator under supervision), not by the capture code itself. The
repo ships the code and its tests; the timer unit, config, and live Trellis
instance are set up here.

---

## How it works (one sweep)

1. **Discover** `~/.claude/projects/**/*.jsonl`; a per-file `(mtime, size)`
   watermark skips unchanged sessions before they are opened.
2. **Parse** each new/changed file into a *secret-free* digest — natural-language
   turns (in transcript order, user and assistant interleaved), tool
   *names*, and the pack id each Trellis retrieval result prints in its
   header, kept only when it matches the pack-id alphabet. Raw
   `tool_result` / `toolUseResult` content
   (where `op`-style secret reads and env dumps live) never enters the digest.
   Malformed lines are skipped and counted; unknown record types, sidechains,
   and compaction summaries are tolerated. Each parsed session with a turn or
   a tool call has its pack ids recorded as one `capture.session_packs` event,
   an empty list for a session that never retrieved. The same payload carries
   the session's `outcome`, read from the transcript and from no pack: tool
   calls and errors, calls to Trellis's own tools, assistant and user turns, token totals where usage was
   recorded (`null`, not 0, where it was not), the wall-clock span, commits
   and pull requests made, and whether it ended on an error or an interrupt.
   It holds counts, one duration and two flags, never command, path, URL or
   message text. A record a resumed session writes into its file again
   counts once; one copied into the new session's file counts in both, so a
   resumed session's outcome includes the history it resumed. A sub-agent
   transcript has its own outcome; its parent's holds none of it. A re-parse
   writes a new event only when its payload, retrieval counts and outcome
   included, differs from the session's latest one. A session the watermark
   skips keeps the join it has, so a join written before the outcome existed
   gains one only when its transcript next changes.
3. **Trigger** deterministically: sessions with errors or user corrections are
   capture-mandatory (failure-bias); clean sessions are sampled ~1-in-N.
4. **Distil** triggered sessions with the judge model (the `session_capture`
   route: the parent `llm:` block, or a tier such as `capture_judge` — see
   below). The judge prompt carries
   skip discipline: routine operational steps (a clean install, a bare
   listing, a status check that found nothing) are refused at the source, a
   skip is the empty array rather than prose, and the judge records what the
   session did — never what the capture process itself is doing.
   **Fail-closed**: if the model is unavailable the sweep captures *nothing*
   for that session and leaves it un-watermarked so a later run retries it.
5. **Gate** each candidate: the deterministic secret-scan gate (hard drop on a
   hit; the content is never logged; its `key_value_secret` class matches a
   credential name that ends in the keyword, such as `api_key`,
   `MY_SERVICE_API_KEY`, `"api_key"` or, in any case, `apiKey`, but not
   one after a lowerCamel prefix such as `githubToken`), the capture-instruction injection guard
   (drops candidates whose text addresses the memory system — "remember
   this…" shapes or worthiness-rubric stuffing), then the worthiness gate
   (durable / actionable / attributed, plus a minimum memory length).
   `non_derivable` is **recorded but not gated on** — see below.
6. **Reconcile** (optional, flag-gated) survivors against already-stored
   captures, reusing the #263 reconcile-on-write machinery.
7. **Write** through `sync_records` — content-hash idempotent, per-source
   id-prefix scoped (`capture:claude-code:`), embed-on-ingest, emits
   `MEMORY_STORED`. Each written memory emits a leak-safe
   `MEMORY_OP_JUDGED` (`distillation`) training-pair event.

**What a written memory's metadata carries.** `session_id` (the transcript's
id), `signal`, `memory_type`, `capture_title`, `distilled: true` and
`subagent`, plus the reconciliation markers. `source_path` is set too, because
`sync_records` stores every record's source key there, but for a captured
memory it is a logical label, `session/<session_id>#<n>` (`n` is the
candidate's position among that session's survivors in the sweep that wrote
it), not a file path: it resolves to no file, and a `get_file_context` query
for a file path never matches this label. To find a memory's transcript, read `metadata.session_id` and
look for `<session_id>.jsonl` under the transcript root. The key is not
renamed because rows already written carry it.

**A continued session is judged only for what it added.** The watermark's
cursor also records how many turns the judge has read of each session and a
fingerprint of them. When a session judged before has grown, the judge reads
only the turns after that point, behind a bounded tail (1,500 characters) of
the earlier conversation shown as read-only context it must not extract from
(`sessions_judged_incremental`). Before this, a grown file was re-judged from
its first turn: the salient-text cap keeps the head, so the judge re-read the
opening it had already distilled, re-wrote the same facts in new words (which
content-hash deduplication cannot catch) and never reached the new material.
The rules:

- A session never judged, or one whose cursor predates this progress record,
  is judged in full exactly as before.
- A transcript that shrank, or whose judged turns no longer match (compaction
  rewrote it), is judged in full and counted as `sessions_judge_reset`; it is
  never skipped.
- Growth of less than 500 characters of conversation is not judged while the
  file is still active; the session is counted as
  `sessions_skipped_little_new`, its progress stays and its cursor does not
  move, so the next sweep plans it again at no judge cost. Once the file has
  not been written to for 12 hours (its mtime against the sweep's clock) the
  short remainder is judged, so a finished session's last turns are read. A
  change that adds no turn at all is never judged; its cursor moves.
- Progress counts only the turns shown to the judge in full; a turn cut by the
  cap is offered again the next time the session is judged, which is the next
  time its file changes. A session that never changes again keeps its unread
  turns unread: one sweep reads at most one cap's worth, as it did before
  progress was tracked. The one exception keeps progress moving:
  when not even the first unread turn fits, it is counted read, its tail past
  the cap is lost, and the sweep counts it in `turns_truncated`.
- A reply that does not parse (`sessions_judge_malformed`) never records
  progress. For a session judged before (also counted in
  `sessions_judge_malformed_on_rejudge`, and not in `sessions_triggered`),
  its cursor does not move either, so
  the next sweep asks again, at most three sweeps running; then the cursor
  moves, the progress stays, and the sweep counts it in
  `sessions_judge_malformed_gave_up`. A full judgement's (no recorded
  progress) is judged empty and watermarked as before, unless the sweep
  errors the session. Capture health's funnel note splits
  `sessions_judge_malformed` along these lines.
- Progress is saved with the cursor after the session's memories are
  written, so a crash re-judges the new material rather than losing it.
- Transcript text that contains an `already_captured` tag has its `<`
  replaced by `‹`, so it cannot close the read-only block. The incremental
  prompt's longer conversation label and its signals line, which says the
  signals describe the whole session, are charged against the cap.

No migration is needed: the progress keys are added to the existing version-1
watermark file and older readers ignore them. On the first sweep after an
upgrade an unchanged session is still skipped; a changed one is judged in full
once more, as before, and gains a progress record.

**Run cost.** The sweep summary and the `capture.sweep_completed` event carry
`judge_input_tokens`, `judge_output_tokens`, `judge_reasoning_tokens` (`null`
when no call reported reasoning) and `judge_calls_with_usage` (calls whose
client reported usage; a local route may report none). They also carry
`judge_cost_estimate_usd`, `judge_cost_basis` and `judge_cost_note`. No price
is built in: set `TRELLIS_CAPTURE_JUDGE_INPUT_USD_PER_MTOK` and
`TRELLIS_CAPTURE_JUDGE_OUTPUT_USD_PER_MTOK` (USD per million tokens; `0` is a
valid price for a local route) and the estimate is
`(input × input price + output × output price) / 1e6` with basis
`configured_prices`. With either unset, or set to something that is not a
non-negative number, the estimate is `null`, the basis is `unpriced` and the
note names the knob (a negative price, `-0` included, is not a usable
number). Reasoning tokens are already inside the output tokens, so they are
not priced again. The estimate is neither a floor nor a ceiling: calls that
reported no usage add nothing, and on OpenAI- and litellm-routed providers the
input tokens include cached tokens, which the provider bills at a discount but
the estimate prices at the full input rate. The optional reconcile judge's
calls are not included.

Two idempotency layers make re-runs safe: the watermark skips unchanged files,
and the content-derived `doc_id` makes `sync_records` skip an identical memory
even if a file is re-parsed after a watermark reset.

**Residual risk (be honest with yourself as operator):** unattended capture
of adversarial text is inherently gameable at the v1 deterministic tier — a
model can launder an injected instruction into clean-looking prose the guard
patterns won't match. The mitigations are layered, not absolute: every
capture is provenance-marked (`capture:claude-code:` doc-id prefix,
`distilled: true` metadata) so evidence-driven retention (#261) can prune
captures that never prove useful, and the secret-scan gate bounds a
successful injection's damage to junk, not leakage.

---

## Prerequisites

- Trellis installed on the operator host and initialized
  (`trellis admin init`); `~/.trellis/config.yaml` present and pointed at the
  live stores.
- A local, OpenAI-compatible model endpoint configured in that `config.yaml`
  under the `llm:` block (the sweep builds the distillation client via
  `StoreRegistry.build_llm_client()`). **The judge is not optional.**
  Distillation fail-closes, so a sweep without a client captures nothing — it
  therefore refuses to run and exits non-zero rather than reporting a clean
  no-op. A sweep whose judge disappears part-way finishes, reports
  `sessions_judge_unavailable` (those sessions stay un-watermarked for the
  next run), and also exits non-zero.
- **Labelled content stays off a hosted judge.** While the `session_capture`
  route is not declared local (`local: true` in the `llm:` block), a session
  whose served packs named a document labelled above `internal` is not
  distilled: it is counted as `sessions_skipped_egress_withheld`, not treated
  as a judge outage, and stays un-watermarked so a sweep over a local route
  distils it. A retrieval result whose pack line did not parse counts as served
  content that cannot be judged: the session is withheld, and on a local route
  its memories are stamped `restricted`. A store that could not answer is `sessions_skipped_egress_unreadable`
  instead: a warning, a failed run under `TRELLIS_CAPTURE_STRICT`. See
  [Keeping labelled content off a hosted model](operations.md#keeping-labelled-content-off-a-hosted-model).
- **A memory carries the label of what its session was served.** Whatever the
  route, a memory distilled from a session served a document labelled above
  `internal` is written under the strictest such label
  (`classified_by: ["session-inherit"]`), so a caller below it is not served it.
  Counted as `memories_label_inherited` in the report, and summed by level in
  `trellis analyze health`. See
  [the same section](operations.md#keeping-labelled-content-off-a-hosted-model).

## Three ways to run it

All three are the same code path (`run_sweep` in
`trellis_workers/session_capture/sweep.py`) and read the same environment:

```bash
trellis worker capture-sessions [--dry-run] [--format text|json]
trellis-session-capture [--dry-run]            # console script
python -m trellis_workers.session_capture [--dry-run]
```

Only `trellis worker capture-sessions` takes `--format`; the other two
always emit the JSON `CaptureReport` on stdout.

## Configuration (environment)

| Variable | Default | Purpose |
|---|---|---|
| `TRELLIS_CONFIG_DIR` | `~/.trellis` | Trellis config/stores directory. |
| `TRELLIS_CAPTURE_TRANSCRIPTS_ROOT` | `~/.claude/projects` | Transcript root to sweep. |
| `TRELLIS_CAPTURE_WATERMARK` | `<config_dir>/capture-watermark.json` | Per-file cursor store. |
| `TRELLIS_CAPTURE_SAMPLE_DENOMINATOR` | `5` | Clean-session sampling (`1` = capture all clean sessions). |
| `TRELLIS_CAPTURE_SOURCE_SYSTEM` | `claude-code` | Corpus namespace / doc-id prefix. |
| `TRELLIS_DISTILL_MODEL` | `hermes3:8b` | Model id label recorded in training events. |
| `TRELLIS_CAPTURE_STRICT` | `1` | When truthy (the default), a sweep that left any session unjudged, in which a session raised, or that kept a session off the route because a store could not be asked whether it may leave the host (`sessions_skipped_egress_unreadable`), exits non-zero. Set `0`/`false`/`no`/`off` to report the counts and exit `0` instead — those sessions stay un-watermarked and are retried next sweep. A sweep with *no* judge at all always fails, strict or not. |
| `TRELLIS_CAPTURE_MAX_SALIENT_CHARS` | `8000` | Cap on conversation text sent to the judge. **Coupled to the judge endpoint's context window — read the warning below before raising it.** |
| `TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS` | `4096` | The judge endpoint's context window, as declared to the pre-flight check. Trellis cannot read it from the server, so raise it only after raising the server's window. |
| `TRELLIS_CAPTURE_PROMPT_VARIANT` | *(unset)* | Judge system prompt, by name (`default`, `verbatim_evidence`). Unset sends the production prompt. An unknown name fails the sweep before any session is judged. |
| `TRELLIS_CAPTURE_COMPLETION_TOKENS` | `1200` | Judge completion budget (`max_tokens`), also reserved out of the declared window by the pre-flight check. A set value that is not a positive integer fails the sweep before any session is judged. |
| `TRELLIS_ENABLE_RECONCILE_ON_WRITE` | *(unset)* | When truthy, near-duplicate captures are adjudicated (ADD/UPDATE/SUPERSEDE/NOOP) instead of piling up. Off by default. |

The reconcile step also honours the #263 knobs (`TRELLIS_RECONCILE_MODEL`,
`TRELLIS_RECONCILE_TIMEOUT_S`) and the judge's completion budget,
`TRELLIS_RECONCILE_COMPLETION_TOKENS` (default `200`). With reconcile on, a set
value that is not a positive integer fails the sweep before any session is
judged.

### Why `non_derivable` is recorded but not enforced

The judge self-reports four booleans; the gate enforces three of them. The
fourth was dropped after being measured against a real corpus: hermes3:8b
returned `non_derivable=False` on **every** candidate distilled from real
sessions (9 of 9 across three transcripts), so the gate rejected 100% of them
and the sweep could not write a memory at all. The candidates it discarded
were good ones — a roadmap-drift finding, a stack pivot, a build-vs-buy call.

The tempting explanation is that two of the tests contradict: "attributed"
asks the judge to cite a path, and "non_derivable" asks whether the memory is
reconstructable from the repo, so a cited path arguably makes it derivable by
construction. That was **tested and refuted** — rewording the prompt to judge
the insight rather than its evidence produced *zero* candidates instead of
more passing ones.

What the evidence supports is narrower: a small local judge does not reliably
self-assess this particular abstraction and defaults it to False. The field
still rides the `MEMORY_OP_JUDGED` training pair (#264), because a
self-report is worth collecting even when it is not worth trusting. Restoring
it as a gate requires a judge demonstrated to *vary* on it — a larger model,
or a prompt carrying the corpus's actual domain vocabulary — not a re-tuned
threshold. Re-measure before re-enabling.

### The salient-text cap is coupled to the judge's context window

Raising `TRELLIS_CAPTURE_MAX_SALIENT_CHARS` **without also raising the judge
endpoint's context window makes the judge fabricate.** The failure is silent
in every layer that would normally catch it:

* Ollama's OpenAI-compatible endpoint **ignores `num_ctx`** in `extra_body`
  (verified — the request is accepted and the window is unchanged), so the
  client cannot raise the window. Only the server can.
* A prompt over the window is truncated **server-side**. The request still
  returns 200 and the JSON still parses.
* hermes3:8b does not decline a truncated prompt — it answers from the
  remnant. Measured on a real session at a 24k cap against a 4096 window, it
  returned memories that appear nowhere in the transcript ("Learning Python",
  "First Git Repository", "Claude's Birthday Party").
* The worthiness gate cannot catch this: a fabricated memory carries
  confident booleans and plausible-looking evidence.

The default `8000` fits under Ollama's default window; that is why it works,
and nothing else was protecting it. To capture more per session:

1. Raise the **server** window first — `OLLAMA_CONTEXT_LENGTH` on the Ollama
   service, or a Modelfile `PARAMETER num_ctx`.
2. Declare it with `TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS`.
3. Then raise `TRELLIS_CAPTURE_MAX_SALIENT_CHARS`.

Before each call, `distill_session` estimates the prompt (about four
characters a token) plus the completion budget against the declared window.
A prompt that does not fit is never sent: the sweep logs
`distill_prompt_exceeds_window` with both counts and the remedy, and treats
the session as a judge outage (`prompt_too_large`) — it is left
un-watermarked and retried rather than written. Under the default strict mode
that also makes the sweep exit non-zero, so the misconfiguration surfaces
instead of quietly filling memory with fiction. The check is made before the
call because the response cannot answer it: Ollama's `usage.prompt_tokens`
counts only newly evaluated tokens. It guards the declared window only, so a
declared value larger than the server's real one defeats it.

### Choosing the judge's prompt and completion budget

`TRELLIS_CAPTURE_PROMPT_VARIANT` selects the judge's system prompt from the
same named set the offline judge eval compares (`default`, and
`verbatim_evidence`, which asks for `evidence` as an exact quote of the
session). It is read once per sweep, before the judge is built, and an
unknown name raises a `ConfigError` naming the variable rather than falling
back, so a sweep never runs one prompt while the operator believes it runs
another.

`TRELLIS_CAPTURE_COMPLETION_TOKENS` sets the `max_tokens` every judge call
carries. A reasoning judge (an `llm.tiers` entry with `reasoning_effort`)
spends its thinking out of that same budget, so it usually needs more than
the default `1200`. The pre-flight window check reserves the configured value,
not the default, so raising it against a small declared window
(`TRELLIS_CAPTURE_JUDGE_CONTEXT_TOKENS`) refuses sessions as `prompt_too_large`
instead of letting the server drop prompt tokens. Unlike the other numeric
capture knobs, a set value that is not a positive integer raises a
`ConfigError` naming the variable before any session is judged, rather than
quietly keeping `1200` under a judge that needs more.

To point only the capture judge at a hosted model, route it to a tier:

```yaml
llm:
  provider: openai
  base_url: http://localhost:11434/v1
  api_key_env: OLLAMA_API_KEY
  model: hermes3:8b
  tiers:
    capture_judge:
      provider: anthropic
      base_url: null
      api_key_env: ANTHROPIC_API_KEY
      workspace_id_env: ANTHROPIC_WORKSPACE_ID   # optional
      model: <model id>
      reasoning_effort: high
  routes:
    session_capture: capture_judge
```

A tier's `reasoning_effort` is its own: it is bound to the model, not the
endpoint, so a tier never inherits the parent's, even one that keeps the
parent's endpoint and changes only `model`. A consumer with no route keeps the
parent's. `workspace_id_env` names the variable holding an
Anthropic workspace id, sent as the `anthropic-workspace-id` header; it travels
with the tier's credential, is refused on a non-`anthropic` route, and a named
variable that is unset or empty fails the build rather than sending no header.

---

## Dry run first (writes nothing)

```bash
trellis-session-capture --dry-run
```

Emits the JSON `CaptureReport` to stdout: how many sessions would be parsed,
triggered, distilled, blocked by the secret gate, and written. No documents
are stored and the watermark is not advanced. Confirm `candidates_blocked_scan`
(drops by the secret-scan gate) behaves as expected and `memories_written` (the
*plan* count on a dry run) is sane before enabling the timer.

> **Precise scope of "writes nothing":** a dry run stores no documents, emits
> no training-pair or reconcile-verdict events, and never advances the
> watermark — but it does emit the seam's `CORPUS_SYNCED` telemetry event
> (flagged `dry_run: true`, run **counts** only, no content), the same
> convention as `ingest corpus --dry-run`, plus the unconditional
> `CAPTURE_SWEEP_COMPLETED` funnel described below (also flagged).
>
> "No documents" now includes the SCD-2 stale-mark a SUPERSEDE verdict
> implies. Until [#408](https://github.com/ronsse/trellis-ai/issues/408) a dry
> run with `TRELLIS_ENABLE_RECONCILE_ON_WRITE=1` stale-marked **pre-existing**
> documents and appended `MEMORY_OP_JUDGED` rows while reporting a plan. The
> judge still runs and its verdicts are still counted
> (`candidates_reconciled_noop`, `candidates_reconciled_supersede`) — a dry
> run that stopped adjudicating would preview a different sweep from the one
> it is previewing — but the stale-mark is applied only after the live write
> seam has run, so the two documents a supersession is a claim about both
> exist before it is made. `supersessions_failed` counts any that could not
> be applied. `supersessions_refused` counts any declined because the target
> was no longer current by then: already superseded by another capture
> (usually an earlier claim in the same sweep, which holds it), archived or
> deprecated. A refused claim is withdrawn under `stale_recheck`. A re-put
> capture's stored claim is decided against its target as it reads when the
> capture is adjudicated: one on a target archived, deprecated, superseded by
> another capture (before the sweep began, or by a run killed before this
> one) or deleted is never stamped, and is counted on `supersessions_refused`
> (`supersede_target_not_current` with `target_state: "deleted"` for a
> deleted one, which is not a failure) or, for a tombstoned target, on
> `supersessions_failed` (`supersede_target_protected`). Such a claim is only
> counted: it stays on the capture's row, as it did before #1457. A landed
> capture whose target was deleted since is counted the same way and also
> keeps its claim. A claim on a target an earlier checkpoint of the same
> sweep stamped for another capture is refused and withdrawn, as in a single
> pass (#1437).
>
> **The count is per sweep, not per claim.** One `(successor, target)` pair
> is counted at most once in a sweep, so twin re-puts of one capture count
> one claim at any `checkpoint_every`. A claim left on its row is declined
> again by every later sweep that re-puts the row, and each of those sweeps
> counts it again; summed across sweeps (as `trellis analyze health` does in
> its capture funnel), the number is refusals per sweep, not distinct
> claims. The counts do not depend on `checkpoint_every`, except where the
> stamp itself does: a target deleted before the sweep and re-created by an
> earlier checkpoint reads as current when a later checkpoint adjudicates the
> claim, so that claim is stamped rather than refused. A dry run counts no
> refusal.

## Nightly sweep — systemd user timer

A nightly sweep beats a `SessionEnd`/`Stop` hook: hooks run under tight
time budgets and distillation is a model call. The off-peak hour matters for
a second reason: **the sweep writes in-process against the same stores the
live MCP server uses** (same `~/.trellis` config → same SQLite files by
default). Schedule it when live sessions are idle and avoid manual runs
during heavy interactive use — the worst case is a transient
`SQLITE_BUSY`-class error on a contended write, which fails that sweep's
write and is retried next sweep (the session stays un-watermarked; nothing
is lost). Install as a **user** timer (replace `<user>` and paths to match
the host):

`~/.config/systemd/user/trellis-session-capture.service`

```ini
[Unit]
Description=Trellis Claude Code session auto-capture sweep
After=network-online.target

[Service]
Type=oneshot
# Point at the venv that has trellis + trellis_workers installed.
ExecStart=/home/<user>/path/to/.venv/bin/trellis-session-capture
Environment=TRELLIS_CONFIG_DIR=/home/<user>/.trellis
# Opt into near-duplicate adjudication once a memory corpus exists:
# Environment=TRELLIS_ENABLE_RECONCILE_ON_WRITE=1
```

`~/.config/systemd/user/trellis-session-capture.timer`

```ini
[Unit]
Description=Nightly Trellis session auto-capture

[Timer]
OnCalendar=*-*-* 03:30:00
Persistent=true

[Install]
WantedBy=timers.target
```

Enable and start:

```bash
systemctl --user daemon-reload
systemctl --user enable --now trellis-session-capture.timer
# (optional) allow user timers to run without an active login session:
#   loginctl enable-linger <user>
```

---

## Verification probes

```bash
# Trigger one sweep now and read its report.
systemctl --user start trellis-session-capture.service
journalctl --user -u trellis-session-capture.service -n 50 --no-pager

# Confirm captured memories exist under the source prefix.
trellis documents list --format json | \
  python -c 'import json,sys; docs=json.load(sys.stdin); \
print(sum(1 for d in docs if d["doc_id"].startswith("capture:claude-code:")))'

# 30-day success check (from the issue): advisories start flowing and the
# nightly curate log stops being all-zeros.
trellis analyze context-effectiveness --format json
```

Health signals in the JSON `CaptureReport`:

- `scan_hits_by_class` (secret-scan gate hits, class label → count) climbing
  while `memories_written` stays reasonable → the gate is doing its job;
  investigate only if *every* candidate is blocked.
- `candidates_rejected_injection` > 0 → a session tried to address the memory
  system directly ("remember this…" / rubric-stuffing). Worth eyeballing the
  session; the candidate was dropped, never stored.
- `sessions_judge_unavailable` > 0 (equivalently, repeated
  `warnings[].kind == "distill_unavailable"`) → the local model endpoint is
  down; those sessions are retried next sweep (not lost), but nothing is
  captured until it recovers. `sessions_judge_unavailable_by_reason` splits
  that count by a closed set of causes, read from the provider's status code:
  `billing` (a 400/402/429 naming credit balance, billing or quota), `auth`
  (401/403), `rate_limited` (429), `overloaded` (503/529), `bad_request`
  (other 4xx), `server_error` (other 5xx), `timeout`, `connection`,
  `prompt_too_large`, `no_client` and `other`. The `distill_model_error` log
  line carries the same `reason` and the `status_code`; the provider's message
  is read only to tell billing from other 400s and is never logged or stored.
  The run exits non-zero, so the systemd unit is
  marked failed instead of logging a clean success. **This is a behaviour
  change** for timers installed before this landed: a single transient model
  timeout in an otherwise-good sweep now fails the unit. Set
  `TRELLIS_CAPTURE_STRICT=0` in the unit to keep the count but restore the
  zero exit.
- `sessions_errored` > 0 (equivalently, `warnings[].kind == "session_error"`,
  which names the exception class) → a session raised part-way through,
  usually on a transcript or a judge reply the pipeline did not anticipate.
  The sweep skipped that session and carried on; none of its memories was
  written and it stays un-watermarked, so each later sweep retries it — a
  transient fault clears on its own, a deterministic one recurs every night
  until the cause is fixed. The traceback is in the run log under
  `capture_session_failed`. Under strict mode the run exits non-zero: `3`
  from `trellis-session-capture` (`1` if the judge also went away) and `1`
  from `trellis worker capture-sessions`.
- No report at all and exit `5` → a typed Trellis error stopped the sweep
  before it could report, such as a refused `config.yaml` (a literal
  `${VAR}`, unparseable YAML) or a store backend the registry does not know.
  `trellis-session-capture` writes the error's message to stderr in place of
  a traceback, and a refused config's message names the file and the fix.
  The watermark does not advance, so the next sweep picks up the same
  sessions. `trellis worker capture-sessions` also exits `5` on a refused
  config or an unknown backend.
- `sessions_skipped_watermark` should dominate on steady-state runs (only new
  work is processed).
- `sessions_skipped_empty` > 0 → transcripts parsed to **zero
  natural-language turns**. This is a *reader* outcome, not a sampling
  decision, and it has its own counter for that reason: #332 emptied 61% of
  the corpus and, folded into `sessions_sampled_out` as it then was, looked
  like a knob setting. A jump here means the transcript parser stopped
  understanding a transcript shape.

## Coverage over time

One sweep's report is a snapshot; the question "what fraction of sessions
produce a memory" is a question about a *window*, and until E2 nothing
persisted the funnel to answer it. Every sweep now emits its whole report as
one `CAPTURE_SWEEP_COMPLETED` event — unconditionally, dry runs included and
flagged, and fail-soft — so:

```bash
trellis analyze health --days 30 --format json | jq .capture
```

reports `capture_rate = sessions_with_memory / sessions_triggered` with its
`n`, or `capture_rate: null` plus a `state` of `unobserved` / `stale` /
`degraded` when the log cannot support a rate. **A missing number is not a
zero**: "capture was never deployed here", "capture stopped three weeks ago"
and "capture runs nightly and keeps nothing" are three different problems, and
only the third is a defect in the pipeline. See
[`capture_coverage.py`](../../src/trellis/ops/capture_coverage.py).

**Judge outage.** When the most recent non-dry-run sweep in the window could
not judge at least one session and judged none (`sessions_judge_unavailable` >
0 with no session triggered or answered malformed), the section reads `state:
degraded` with `judge_outage: true`, `judge_outage_cause` (the largest
`sessions_judge_unavailable_by_reason` count) and a `degraded_reason` naming
the sweep, the count and a hint for the cause; `trellis analyze health` then
reports `status: warn`. The window's `capture_rate` is still computed beside
it, because earlier sweeps' judged sessions are real, but a rate kept up by
them no longer hides a judge that stopped answering. A sweep from before the
per-reason counts says the cause was not recorded. Two refinements follow from
which causes fix themselves. A sweep that could not judge exactly **one**
session and judged none is an outage only when the cause is `billing` or
`auth`: a single timeout clears on the next sweep's retry, and because the
unjudged session stays un-watermarked, a cause that persists meets a second
session as soon as one more arrives. Every other cause counts as transient
here, `bad_request` included even though a retired model id (a 404) never
clears: a single such failure is let pass for one sweep, and it warns once a
sweep loses two or more sessions to it when nothing was judged. A **partial**
outage (some sessions judged, some not) is an outage, reported in that same
sweep, when the dominant cause is `billing` or `auth`, since neither fixes
itself, including when it is the largest cause but not the only one; a tie
between a persistent and another cause goes to the persistent one. The
`degraded_reason` then gives both counts, and for a `billing` or `auth` outage,
total or partial, says the failure does not clear on retry. Sessions answered
are `sessions_triggered` plus `sessions_judge_malformed_on_rejudge`, since a
full judgement's (no recorded progress) malformed reply is already in
`sessions_triggered`; for a sweep from before that count, with both triggered
and malformed sessions, the counts read "at least". The reason says the sweep
could not judge those sessions, not that it sent them: `no_client` and
`prompt_too_large` sessions are counted there but never reached the judge. Any
other partial outage is not degraded: the status stays `ok`, the funnel carries
the summed by-reason counts and a note says how many sessions were left
unjudged, since those sessions are retried on the next sweep. A sweep with no
unjudged session (`sessions_judge_unavailable == 0`) is not an outage either;
one whose unjudged sessions never reached the judge (two `no_client` sessions,
say) can be.

`CORPUS_SYNCED` does not answer this and cannot: it is emitted by the write
seam, so a sweep that judged forty sessions and kept none emits nothing and is
indistinguishable from a sweep that never ran.

## Rollback

Stop and disable the timer; captured documents remain (they are ordinary
Trellis memories under the `capture:claude-code:` prefix and can be pruned with
the standard document tooling if desired).

```bash
systemctl --user disable --now trellis-session-capture.timer
```
