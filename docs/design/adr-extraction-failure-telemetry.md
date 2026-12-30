# ADR: Extraction-failure telemetry

**Status:** Proposed
**Date:** 2026-05-11
**Deciders:** Trellis core
**Related:**
- [`./plan-extraction-failure-analyzer.md`](./plan-extraction-failure-analyzer.md) — implementation plan
- [`./plan-cleanup-silent-fallbacks.md`](./plan-cleanup-silent-fallbacks.md) — the same audit dimension applied broadly
- [`./adr-extraction-validation.md`](./adr-extraction-validation.md) — current extraction validation contract
- [`./plan-self-improvement-program.md`](./plan-self-improvement-program.md) — program this sits inside

---

## 1. Context

Today extractors fail silently in three places, all of which destroy signal a self-improving system needs:

| Site | Today's behavior | What we lose |
|---|---|---|
| `LLMExtractor._parse_candidates()` | catches `json.JSONDecodeError`, logs WARN, returns empty list | No per-prompt failure rate; no signal that a model upgrade broke our extraction prompt; no way to triage "extractor X is now 30% broken on input shape Y." |
| `ExtractionDispatcher` tier fallback | When deterministic tier returns empty, falls through to LLM tier silently | No signal that deterministic rules are degrading; LLM cost rises without explanation. |
| Worker miner `_parse_candidates` (trellis_workers/learning/miner.py) | catches JSONDecodeError, logs WARN, returns [] | Same shape; learning miner drops candidates without surfacing how many. |

All three log at WARN. None emit events. None are aggregated. None feed back to anything. They are the canonical example of the POC directive's "silent fallback" defect ([`plan-self-improvement-program.md`](./plan-self-improvement-program.md) §2.1).

## 2. Decision

Introduce a new operational EventLog event type `EXTRACTION_FAILED` emitted at every failure site. Provide a `src/trellis/extract/telemetry.py` helper. Replace silent except blocks with explicit emit-then-raise (or emit-then-degrade-with-reason, only where the call site is *documented* graceful-degradation).

### 2.1 Event schema

```python
class ExtractionFailedPayload(TypedDict):
    extractor_id: str             # e.g., "LLMExtractor", "JSONRulesExtractor", "DbtManifestExtractor"
    extractor_tier: Literal["deterministic", "hybrid", "llm"]
    failure_kind: Literal[
        "parse_error",            # malformed output from upstream (LLM JSON, manifest schema)
        "max_tokens_reached",     # unparseable LLM reply the provider reports as cut off at max_tokens (§2.5)
        "validation_error",       # structurally valid but Pydantic rejected
        "policy_violation",       # MutationExecutor policy gate denied
        "low_confidence",         # deterministic classifier under threshold; not in this scope but reuses path
        "tier_fallback",          # deterministic returned empty; dispatcher chose to escalate
        "model_error",            # LLM provider error (timeout, 5xx)
        "budget_exhausted",       # LLM budget cap hit; same shape as model_error for analytics
        "entities_not_written",   # drafts reached the governed write and no command reported success, or it raised (#1424); usually, not always, nothing landed
        "entities_partially_written",  # some commands of the governed batch succeeded and others did not (#1438); not a loss
        "extractor_raised",       # the memory-extraction pass raised before any draft reached the write, outside the LLM call (§2.7); lost
    ]
    source_hint: str | None       # e.g., "dbt:manifest.json", "openlineage:RunEvent"
    prompt_hash: str | None       # SHA-256 of the LLM prompt template + injected vars; for LLM failures
    source_excerpt_hash: str | None  # SHA-256 of the input being extracted (first 2KB); for clustering
    model: str | None             # e.g., "anthropic:claude-sonnet-4-6"; for LLM failures
    error_class: str              # exception class name; never the message (PII risk)
    error_excerpt: str            # first 200 chars of str(exc), redacted of any property values
    occurred_at: datetime
    correlation_id: str | None    # trace_id or run_id if available
    document_id: str | None       # stored document whose extraction failed, when the input named one (#1424)
    commands_succeeded: NotRequired[int]  # only on entities_partially_written and a save-path policy_violation (#1438, #1440)
    commands_refused: NotRequired[int]
```

**Privacy:** the payload deliberately stores hashes, not raw content. `error_excerpt` is bounded and redacted; full stack traces stay in structlog. Operators wanting full traces consult logs; the EventLog stays compact and shareable.

### 2.2 Loud failure as default

Every extraction failure path emits an `EXTRACTION_FAILED` event and **re-raises** by default. Graceful degradation is opt-in per call site, documented inline, and emits a `tier_fallback` event explicitly.

Concretely, this `LLMExtractor._parse_candidates()` change:

```python
# Today (defect)
try:
    candidates = json.loads(response_text)
except json.JSONDecodeError:
    log.warning("malformed LLM response", model=self.model)
    return []

# After
try:
    candidates = json.loads(response_text)
except json.JSONDecodeError as exc:
    emit_extraction_failure(
        extractor_id=self.__class__.__name__,
        extractor_tier="llm",
        failure_kind="parse_error",
        prompt_hash=self._current_prompt_hash,
        source_excerpt_hash=self._current_source_hash,
        model=self.model,
        error_class=type(exc).__name__,
        error_excerpt=str(exc)[:200],
        correlation_id=self._current_correlation_id,
    )
    raise  # POC directive: no silent fallback
```

Callers that *want* to degrade (e.g., `ExtractionDispatcher` choosing to skip a row rather than abort a batch) catch the exception explicitly, emit a `tier_fallback` event with the original failure_kind, and continue. The fallback is **explicit and observable**, not silent.

### 2.3 Sampling and rate limiting

Extraction failures can be high-frequency (one model upgrade can fire 10K events in an hour). The emitter applies **sampling at high cardinality**: for any `(extractor_id, prompt_hash, failure_kind)` triple, the first 10 events in a 10-minute window are emitted in full; subsequent events in the window emit aggregate-only updates (count delta) on the most recent event_id. This keeps the EventLog from drowning.

The sampling cap is `EXTRACTION_FAILURE_SAMPLE_CAP` env var (default 10). Operators with tight cost budgets can set it lower.

### 2.4 A salvaged parse is counted, not failed (#514)

Two sites rescue a response that is not the requested JSON object: the enrichment service's brace regex, and `LLMExtractor`'s first-`{`-to-last-`}` slice plus its bare-list lift. Until #514 a rescue recorded nothing, so `extraction.failed` was only a floor on how often a model misses the format. Each rescue that yields a usable value now emits `extraction.parse_salvaged` via `emit_parse_salvaged`, with `salvage_kind` set to `brace_regex`, `brace_span` or `list_lift`. Stripping a single code fence counts as the clean path and emits nothing.

The design choices are deliberate:

- **Not a `failure_kind`.** Failure analyzers group `extraction.failed` by kind, so counting a success there would inflate every failure rate.
- **No excerpt.** The payload carries only digests, `raw_length` and the model name.
- **Unsampled.** A sampler would turn the count back into a floor.
- **Fail-soft.** A broken event log must not fail a parse that succeeded.

The event fires at the parse. A rescued value that later fails draft validation also reports that failure through its own `extraction.failed`.

### 2.5 A reply cut off at the completion budget (#1419)

A reasoning model can spend its whole completion budget before it writes the JSON, and the reply then fails to parse. Under `parse_error` that looks like a prompt or parser defect, and the fix is a larger budget instead. `LLMExtractor` therefore reports `max_tokens_reached` in place of `parse_error` when two things hold: the reply does not parse, and the client's `LLMResponse.stop_reason` is `"max_tokens"`.

- **The stop reason alone decides.** The reply's length never does. A client that reports no stop reason leaves the kind as `parse_error`.
- **The protocol carries it optionally.** `stop_reason: str | None = None` on `LLMResponse` keeps every existing client and test double valid. The reference providers fill it in: the Anthropic adapter passes `stop_reason` through, and the OpenAI adapter maps `finish_reason="length"` to `"max_tokens"` and passes other values through.
- **Parse failures only.** A cut-off reply that still parses, and then fails validation, stays `validation_error`. The cap explains a reply with no JSON, not one with the wrong JSON.
- **The reconcile judge has the same split.** An unparseable verdict whose stop reason is `"max_tokens"` falls back with `ReconcileFallbackReason.MAX_TOKENS_REACHED` instead of `MALFORMED_RESPONSE`. It counts in `JUDGE_FAILURE_REASONS`.

Each budget is an operator knob in `write_config.py`: `TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS` (default 1000) and `TRELLIS_RECONCILE_COMPLETION_TOKENS` (default 200). With neither set, the requests are unchanged.

### 2.6 A memory extraction that wrote something is recorded (#1446)

`run_memory_extraction` writes one `extraction.succeeded` row per pass whose governed batch had at least one command succeed. It is the mirror image of the `entities_not_written` failure row, and `analyze health` clears a document's loss only on such a row, strictly newer than the document's newest loss. An `entity.created` row linked to the document cannot do that job, because `save_knowledge` evidence, a caller `entity.create`, another memory's reply and a carried-forward upsert all link entities to documents they did not extract.

- **Its own type.** Not a `failure_kind`, for the reason in §2.4, and not `extraction.dispatched`, which is the dispatcher's row and the fallback and validation analyzers' denominator.
- **Counts and labels only:** `document_id`, `source_hint`, `requested_by`, `commands_succeeded`, `commands_refused`.
- **Unsampled and fail-soft**, like the failure row it mirrors. It adds one event per successful memory extraction on every save path.

### 2.7 Every memory-extraction pass is accounted once (#1438, #1439, #1440)

Four outcomes of `run_memory_extraction` used to be misreported, and each now has its own row:

- **The LLM call raised** (timeout, 5xx, connection error). `LLMExtractor` writes `model_error` with the prompt and input digests, the input length and the exception class, then re-raises the original exception. The exception's message never reaches the row, because a provider error can quote the request. It counts as lost.
- **The pass raised anywhere else before a draft reached the write** (inside the extractor but outside its LLM call, or in the draft policy). The hook seam in `run_memory_extraction` writes `extractor_raised` with the exception class and a fixed excerpt, never the message. It counts as lost, and `reextract-memories` reports it as `failed_extractor_raised`. A raise that already has its row is not given a second: an `ExtractionFailureError` (raised only after its `parse_error` / `validation_error` row) or an exception `LLMExtractor` marked for this document once its `model_error` row was appended (`mark_failure_recorded`), found anywhere on the `__cause__` / `__context__` chain. The mark names the document, so an exception instance reused across documents does not suppress a later document's row, and it is set only after the append succeeded, so a `model_error` row that did not land leaves the `extractor_raised` row in its place. The step is advisory and wrapped whole, imports included, so telemetry can never fail the save.
- **Some commands landed and some did not.** The batch seam writes `entities_partially_written` with `commands_succeeded`, `commands_refused` and the filtered `rejection_reason` codes. The pass also writes `extraction.succeeded`, so `analyze health` reports it as `partial_extractions`, beside the losses rather than among them.
- **A policy gate refused every command.** The seam writes `policy_violation` in place of `entities_not_written`, also with both counts. A denial is the deployment's decision, so `analyze health` counts it as `policy_denied_extractions` and `reextract-memories --lost` does not select it. A batch that mixes a denial with any other failure stays `entities_not_written`.

For one pass per document, `lost_extractions` plus the `extraction.succeeded` rows plus `policy_denied_extractions` equals the passes that had drafts or raised, wherever the raise happened (`tests/unit/ops/test_extraction_outcome_accounting.py`). A raise is recorded once, with two best-effort exceptions: a pass whose every row emit fails is logged, not retried, and so has no row; and an exception that refuses attribute assignment cannot carry the mark, so a raised LLM call on one gets both its `model_error` row and an `extractor_raised` row. The `entities_not_written` payload keeps exactly its old keys.

## 3. Consequences

### 3.1 What changes for callers

- LLM extractors that previously returned `[]` on parse error now raise. The single caller — `ExtractionDispatcher` — must explicitly opt into "skip this row" behavior. Every other LLM extractor caller in tests and worker code gets an explicit decision.
- Worker miners (`trellis_workers/learning/miner.py`) lose their silent skip. They must explicitly opt into row-skip with an event emission.

This is a behavioral change for any code that depended on extractors returning empty on failure. The migration is mechanical: wrap the call in try/except, emit `tier_fallback`, continue.

### 3.2 What this unblocks

- Item 7 (coding-agent loop) consumes `EXTRACTION_FAILED` clusters as one of its three signal types.
- The `trellis analyze extraction-health` CLI (see plan) lets operators see degradation trends.
- Per-extractor confidence decay (a future tuning loop) has the signal it needs.

### 3.3 What this does *not* do

- Does not change `ContentTags` classification confidence handling — that's a separate axis.
- Does not introduce an extractor-level retry loop. Retry behavior is up to the caller; the event records the failure regardless.
- Does not change MutationExecutor policy gate behavior. Policy violations were already loud (they raise). The new event type is *also* emitted there for unified analytics; the existing `MUTATION_REJECTED` event continues to exist.

## 4. Guardrails

### 4.1 PII

`error_excerpt` is bounded at 200 chars and the helper applies a regex-based redactor for common patterns (email, UUIDs that look like account IDs, SSN-shaped strings). Full content stays in structlog logs at DEBUG level; the EventLog payload is shareable.

### 4.2 Sampling is not silencing

The first 10 events per cluster per window are emitted in full. Sampling kicks in only beyond that. Operators always see the first failure of any new cluster; they only lose detail on already-known clusters that re-fire heavily.

### 4.3 Test surface

The helper has a `EXTRACTION_FAILURE_NO_SAMPLE` env var test-only override that disables sampling. The contract tests verify sampling math; integration tests verify the no-sample mode for deterministic assertions.

## 5. Alternatives considered

- **Reuse existing `MUTATION_REJECTED`.** Different layer of the stack (post-extraction). Rejected — events should match the layer that produced them so analytics can group cleanly.
- **Structured log fields only, no event.** Logs are not queryable and not subject to retention guarantees the EventLog provides. Rejected.
- **Generic `FAILURE_RECORDED` event with category=...** Too generic; the analytics consumer wants per-extractor breakdowns that benefit from a typed payload. Rejected.

## 6. References

- Existing `Operation` registry: `src/trellis/mutate/operations.py`
- Existing EventLog schema: `src/trellis/schemas/event.py`
- Existing `extract_telemetry.py` (deterministic fallback counter): `src/trellis/extract/telemetry.py` if present, else this ADR's helper creates it
