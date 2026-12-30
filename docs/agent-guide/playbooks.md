# Playbooks

Structured operational procedures for common agent tasks. Each playbook has a trigger condition, numbered steps with exact commands, expected output, and error handling.

---

## Playbook 1: After Completing a Task

**When to use:** After finishing any meaningful unit of work (tool call, code change, deployment, review, investigation).

### Steps

1. Construct the trace JSON. Include at minimum: `source`, `intent`, `context`, and one or more `steps`. Add `outcome` if the result is known.

```bash
cat <<'EOF' > /tmp/trace.json
{
  "source": "agent",
  "intent": "Migrated user table to add email_verified column",
  "steps": [
    {
      "step_type": "tool_call",
      "name": "run_migration",
      "args": {"migration": "003_add_email_verified.sql"},
      "result": {"rows_affected": 0, "status": "applied"},
      "duration_ms": 3200
    },
    {
      "step_type": "tool_call",
      "name": "run_tests",
      "args": {"suite": "unit"},
      "result": {"passed": 127, "failed": 0},
      "duration_ms": 8500
    }
  ],
  "outcome": {
    "status": "success",
    "summary": "Migration applied, all tests pass"
  },
  "context": {
    "agent_id": "code-orchestrator",
    "domain": "accounts-api",
    "started_at": "2026-03-10T14:00:00Z",
    "ended_at": "2026-03-10T14:05:00Z"
  }
}
EOF
```

2. Ingest the trace.

```bash
trellis ingest trace /tmp/trace.json --format json
```

3. Verify the output contains `"status": "ingested"` and capture the `trace_id`.

**Expected output:**

```json
{"status": "ingested", "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E", "source": "agent", "intent": "Migrated user table to add email_verified column", "already_ingested": false}
```

4. (Optional) Record feedback if quality is known.

```bash
trellis curate feedback 01JRK5N7QF8GHTM2XVZP3CWD9E 0.95 --comment "Clean migration, zero-downtime" --format json
```

### If It Fails

- **Validation error:** Fix the JSON according to the error message. See [trace-format.md](trace-format.md) for field requirements.
- **Store not initialized:** Run `trellis admin init` first.
- **File not found:** Check the file path. Use `-` for stdin if piping.

---

## Playbook 2: Before Starting Work

**When to use:** Before beginning any non-trivial task. Assemble context from the experience graph to avoid repeating past mistakes and to reuse known patterns.

### Steps

1. Search for prior art related to the task.

```bash
trellis retrieve search "database migration email_verified" --limit 10 --format json
```

2. Check for applicable precedents.

```bash
trellis retrieve precedents --domain accounts-api --format json
```

`--domain` scopes the read: items tagged with another domain are dropped, so leave it off to search across projects.

3. Assemble a context pack if the task is complex.

```bash
trellis retrieve pack --intent "Add email_verified column to user table" --domain accounts-api --max-items 20 --format json
```

4. Review the returned items. Look for:
   - Traces of similar past work (check outcome status)
   - Precedents with applicable patterns
   - Evidence documents with relevant guidelines

5. Incorporate relevant findings into the task plan before starting.

### If It Fails

- **Zero results:** Try broader search terms. Remove the `--domain` filter.
- **Store not initialized:** Run `trellis admin init`.

---

## Playbook 3: Discovering a Reusable Pattern

**When to use:** When a trace contains a pattern worth reusing -- a successful approach to a recurring problem, a non-obvious configuration, or a hard-won debugging technique.

### Steps

1. Identify the source trace ID. If just completed, it was returned by `trellis ingest trace`.

2. Retrieve the trace to confirm it is worth promoting.

```bash
trellis retrieve trace 01JRK5N7QF8GHTM2XVZP3CWD9E --format json
```

3. Promote the trace to a precedent.

```bash
trellis curate promote 01JRK5N7QF8GHTM2XVZP3CWD9E \
  --title "Zero-downtime column addition pattern" \
  --description "When adding a nullable column to a large table: use ALTER TABLE ADD COLUMN with DEFAULT NULL, deploy code that handles both states, then backfill in batches of 1000 rows" \
  --by code-orchestrator \
  --format json
```

4. Verify the output contains `"status": "success"` and note the `created_id`.

**Expected output:**

```json
{
  "status": "success",
  "command_id": "01JRK7A3QF8GHTM2XVZP3CWD9E",
  "operation": "precedent.promote",
  "message": "Precedent promoted",
  "created_id": "01JRK7A4QF8GHTM2XVZP3CWD9E"
}
```

5. (Optional) Link the precedent to related entities.

```bash
trellis curate link 01JRK7A4QF8GHTM2XVZP3CWD9E user_service_entity_id \
  --kind appliesTo \
  --format json
```

### If It Fails

- **Trace not found:** Confirm the trace was ingested. Use `trellis retrieve trace <id>` to check.
- **Policy rejection:** The mutation executor may reject the operation if policies forbid it. Check the `message` field in the response.

---

## Playbook 4: Recording Feedback

**When to use:** After observing the outcome of a traced action -- either your own evaluation or a human review.

### Steps

1. Determine the target ID (trace or precedent) and the quality rating.

2. Record the feedback.

```bash
trellis curate feedback 01JRK5N7QF8GHTM2XVZP3CWD9E 0.4 \
  --comment "Migration succeeded but caused 30s of increased latency during backfill" \
  --format json
```

**Expected output:**

```json
{
  "status": "success",
  "command_id": "01JRKAB1QF8GHTM2XVZP3CWD9E",
  "operation": "feedback.record",
  "message": "Feedback recorded",
  "created_id": null
}
```

### Rating Guidelines

| Rating | Meaning |
|--------|---------|
| 0.0 - 0.2 | Harmful or incorrect -- caused problems |
| 0.2 - 0.4 | Poor -- significant issues |
| 0.4 - 0.6 | Acceptable -- worked but with notable problems |
| 0.6 - 0.8 | Good -- achieved goals with minor issues |
| 0.8 - 1.0 | Excellent -- clean execution, reusable pattern |

### If It Fails

- **Validation error:** `rating` must be a number from 0.0 to 1.0 inclusive. Anything else, NaN included, exits 2 and records nothing.
- **No handler:** The feedback handler may not be registered. This is a system configuration issue.

---

## Playbook 5: Building the Knowledge Graph

**When to use:** When you need to register a new system, service, person, concept, or other entity and connect it to existing knowledge.

### Steps

1. Create the entity (Python API only -- not yet available as CLI command).

```python
from trellis.mutate.commands import Command, Operation
from trellis.mutate.executor import MutationExecutor
from trellis_cli.stores import get_event_log

event_log = get_event_log()
executor = MutationExecutor(event_log=event_log)

cmd = Command(
    operation=Operation.ENTITY_CREATE,
    args={
        "entity_type": "SoftwareApplication",
        "name": "payment-gateway",
        "properties": {"language": "go", "team": "payments", "tier": "critical"},
    },
    requested_by="code-orchestrator",
)
result = executor.execute(cmd)
entity_id = result.created_id
event_log.close()
```

2. Link the entity to related entities.

```bash
trellis curate link <new_entity_id> <related_entity_id> --kind dependsOn --format json
```

3. Add labels for quick filtering.

```bash
trellis curate label <new_entity_id> production --format json
trellis curate label <new_entity_id> tier-1 --format json
```

4. Attach supporting evidence if available.

```bash
# First ingest the evidence
cat <<'EOF' > /tmp/arch-doc.json
{
  "evidence_type": "document",
  "content": "Payment gateway architecture: uses Stripe as primary processor with fallback to Adyen...",
  "source_origin": "manual",
  "uri": "https://wiki.internal/payment-gateway-arch"
}
EOF

trellis ingest evidence /tmp/arch-doc.json --format json
```

5. Link the evidence to the entity.

```python
cmd = Command(
    operation=Operation.EVIDENCE_ATTACH,
    args={
        "evidence_id": "<evidence_id_from_step_4>",
        "target_id": "<entity_id_from_step_1>",
        "target_type": "entity",
    },
    requested_by="code-orchestrator",
)
result = executor.execute(cmd)
```

### If It Fails

- **Missing required args:** `entity.create` requires `entity_type` and `name`. `entity_type` is any string; prefer a canonical type such as `Person`, `Team`, `SoftwareApplication`, `CreativeWork` or `Concept` (each has a one-line description in `trellis.schemas.well_known.ENTITY_TYPE_DESCRIPTIONS`, which the `save_knowledge` tool text lists), while legacy lowercase aliases such as `service` are still accepted. Domain-specific integrations (e.g., `uc_table`, `dbt_model`) pass their own strings and are accepted verbatim.

---

## Playbook 6: Searching for Prior Art

**When to use:** Before starting new work, investigating a problem, or making a design decision. Search the experience graph to find what has been done before.

### Steps

1. Start with a keyword search.

```bash
trellis retrieve search "payment retry logic" --limit 10 --format json
```

2. If results are sparse, try broader terms or remove domain filters.

```bash
trellis retrieve search "retry" --limit 20 --format json
```

3. Check for precedents in the relevant domain.

```bash
trellis retrieve precedents --domain payments --format json
```

4. If you find a relevant trace, retrieve its full details.

```bash
trellis retrieve trace 01JRK5N7QF8GHTM2XVZP3CWD9E --format json
```

5. If you find a relevant entity, look at its connections.

```bash
trellis retrieve entity 01JRK5N7QF --format json
```

6. For complex tasks, assemble a full context pack.

```bash
trellis retrieve pack \
  --intent "Implement payment retry with exponential backoff" \
  --domain payments \
  --max-items 15 \
  --format json
```

7. Review the results. Key signals:
   - **Traces with `outcome.status: success`** -- reusable approaches
   - **Traces with `outcome.status: failure`** -- pitfalls to avoid
   - **Precedents** -- distilled institutional knowledge
   - **Evidence** -- supporting documentation and guidelines

### If It Fails

- **Empty results:** The graph may not have relevant data yet. Proceed with the task and ingest a trace when done (Playbook 1).
- **Too many results:** Add `--domain` filter or more specific search terms. Reduce `--limit`.

---

## Playbook 7: Using MCP Macro Tools

**When to use:** When an AI agent needs context from Trellis through an MCP-compatible IDE (Cursor, Cline, Claude Code).

### Steps

1. Ensure the MCP server is running:

```bash
trellis-mcp
```

2. Use `get_context` to retrieve relevant context before starting work:

```
Tool: get_context
Args: {"intent": "implement payment retry with backoff", "domain": "payments-service", "max_tokens": 1500}
```

`domain` is a project or system name. It scopes the pack: an item tagged with another domain is dropped (one with no domain is kept), so omit it to search across projects.

3. After completing work, save the experience:

```
Tool: save_experience
Args: {"trace_json": "{\"source\": \"agent\", \"intent\": \"...\", ...}"}
```

4. Record whether the task succeeded:

```
Tool: record_feedback
Args: {"trace_id": "01JRK5N7QF", "success": true, "notes": "Clean implementation, all tests pass"}
```

### Key Points

- All tools except `record_observation`, `query_observations` and `execute_mutation` return **markdown**, not JSON — ready for LLM consumption
- Use `max_tokens` to control response size (default 2000; `get_items` defaults to 4000, and the sectioned tools to `retrieval.budgets` in `config.yaml`, or 4000 if it is unset)
- `get_context` searches documents, graph, and traces simultaneously
- `search` is for targeted queries; `get_context` is for broad task context

---

## Playbook 8: Using the Python SDK

**When to use:** When integrating Trellis into an orchestrator (LangGraph, CrewAI) or custom agent code.

### Steps

1. Create a client:

```python
from trellis_sdk import TrellisClient

# The SDK is HTTP-only — point it at a running trellis-api server.
client = TrellisClient(base_url="http://127.0.0.1:8420")

# For tests/examples without a network listener, use the in-process client:
#   from trellis.testing import in_memory_client
#   with in_memory_client(tmp_path / "stores") as client: ...
```

2. Get pre-summarized context for a task:

```python
from trellis_sdk.skills import get_context_for_task

context_md = get_context_for_task(
    client, "implement payment retry", domain="payments-service", max_tokens=1500
)
# context_md is a markdown string — inject directly into the LLM prompt
```

As with `get_context`, `domain=` drops items tagged with another domain.

3. Ingest a trace after completing work:

```python
trace_id = client.ingest_trace({
    "source": "agent",
    "intent": "Implemented payment retry with exponential backoff",
    "steps": [...],
    "outcome": {"status": "success", "summary": "All tests pass"},
    "context": {"agent_id": "orchestrator", "domain": "payments-service"},
})
```

4. Always close the client when done:

```python
client.close()
```

### If It Fails

- **`TrellisTransportError`:** nothing answered at `base_url`; start the API server (`trellis admin serve`) and read its log, since a store misconfiguration stops it before it listens.
- **`TrellisClientError` with a 401 status:** the client sent no credential to a server running `TRELLIS_AUTH_MODE=required`, or sent one the server does not accept; pass a valid key as `api_key=` to `TrellisClient`/`AsyncTrellisClient` rather than injecting `http=httpx.Client(headers=...)` by hand.

---

## Playbook 9: Importing External Data

**When to use:** When you want to populate the knowledge graph from any external source — dbt, OpenLineage, or anything else you build a custom extractor for.

> For the broader cold-start story (what to model, how to extract, how to keep it fresh), read these three first:
> - [modeling-guide.md](modeling-guide.md) — what goes in the graph vs document vs blob, and the cross-database routing convention.
> - [source-modeling-cookbook.md](source-modeling-cookbook.md) — per-source recipes for documentation, Jira, Confluence, SQL query logs, Unity Catalog, and git repos.
> - [extractor-authoring.md](extractor-authoring.md) — the `Extractor` Protocol contract and worked examples.
> Plus [freshness-and-curation.md](freshness-and-curation.md) for the refresh model after the initial ingest succeeds.
>
> This playbook covers the two extractors core ships out of the box; everything else is on you to implement against the protocol.

### dbt Manifest

1. Run dbt to generate the manifest:

```bash
cd my-dbt-project
dbt compile  # or dbt run
```

2. Import the manifest:

```bash
trellis ingest dbt-manifest target/manifest.json --format json
```

3. Verify entities were created:

```bash
trellis retrieve search "my_model_name" --format json
```

### OpenLineage Events

1. Collect OpenLineage events (JSON array or newline-delimited JSON):

```bash
trellis ingest openlineage lineage-events.json --format json
```

2. The worker creates:
   - **Dataset entities** for each input/output dataset
   - **Job entities** for each job
   - **`reads_from`** edges from jobs to input datasets
   - **`writes_to`** edges from jobs to output datasets

### Key Points

- Both commands are **idempotent** — re-running produces the same graph
- dbt descriptions are indexed in the document store for full-text search
- Use `trellis retrieve entity <id>` to explore the imported graph
- For drift detection on re-runs, prefer `trellis extract refresh --source <name>` (with a `sources.yaml` declared) over `trellis ingest`. The refresh CLI emits structured diff events; the ingest CLI is the one-shot path. See [freshness-and-curation.md](freshness-and-curation.md).

---

## Playbook 10: Analyzing Context Quality

**When to use:** Periodically (weekly or after a batch of tasks) to improve retrieval quality.

### Steps

1. Check context effectiveness:

```bash
trellis analyze context-effectiveness --days 30 --format json
```

2. Review the report:
   - **Success rate** — overall ratio of positive feedback
   - **Item scores** — which items correlate with success or failure
   - **Noise candidates** — items that appear frequently but correlate with failure

3. Check token usage:

```bash
trellis analyze token-usage --days 7 --format json
```

4. Review for over-budget responses — tools consistently exceeding their token budget may need lower limits or content trimming.

### If It Fails

- **No feedback recorded:** Use `trellis curate feedback` or `POST /api/v1/packs/{pack_id}/feedback` to record outcomes. The analysis requires feedback events to be meaningful.

---

## Playbook 11: OpenClaw Integration

**When to use:** When setting up Trellis as a structured memory backend for OpenClaw agents.

### Steps

1. Install Trellis and initialize stores.

```bash
pip install trellis-ai
trellis admin init
```

2. Verify the MCP server starts.

```bash
trellis-mcp
```

Press Ctrl+C after confirming it starts without errors.

3. Add Trellis to your `openclaw.json`:

```json
{
  "mcpServers": {
    "trellis-ai": {
      "command": "trellis-mcp",
      "args": []
    }
  }
}
```

4. Restart OpenClaw. The agent now has access to 16 macro tools (10 core + 3 sectioned-context + 3 structured).

5. Verify the agent can use Trellis tools by asking it to run:

```
get_context(intent="test connection", max_tokens=500)
```

### Usage Patterns

**Retrieve before acting:** Before starting non-trivial work, have the agent call `get_context` with the task intent. This returns relevant traces, precedents, and evidence.

**Record after success:** After completing meaningful work, have the agent call `save_experience` with a trace of what it did, then `record_feedback` with the outcome.

**Build the knowledge graph:** When the agent discovers or creates important entities (services, concepts, patterns), use `save_knowledge` to add them to the graph with typed relationships.

### When to Use Trellis vs Built-in Memory

- **Built-in memory:** Daily notes, session context, quick personal reminders.
- **Trellis:** Structured traces of work, reusable precedents, knowledge graph entities with typed relationships, temporal versioning, cross-agent institutional knowledge.

### If It Fails

- **MCP server won't start:** Run `trellis admin health` to check store status. Run `trellis admin init` if stores are missing.
- **Agent doesn't see tools:** Ensure `openclaw.json` has the correct `mcpServers` entry and OpenClaw has been restarted.
- **Tools return empty results:** The graph is likely empty. Ingest some traces first (see Playbook 1) or use `save_memory` to seed documents.

---

## Playbook 12: Configuring LLM extraction

Turn on the feature-flagged tiered-extraction pipeline that the MCP `save_memory` tool uses to grow the knowledge graph from free-text memories.

### What it enables

When both an `LLMClient` is obtainable and `TRELLIS_ENABLE_MEMORY_EXTRACTION` is set, every call to `save_memory` runs the `AliasMatchExtractor + LLMExtractor` pipeline (`build_save_memory_extractor` factory, wrapped in `HybridJSONExtractor`). Extracted drafts are routed through the governed `MutationExecutor` — no direct store writes — and produce:

- a `CreativeWork` entity for the **source document itself**, whose `entity_id` is the document-store id — the `mentions` edge needs a graph node to hang off, and `LinkCreateHandler`'s FK pre-flight rejects an edge whose `source_id` names no entity,
- `mentions` edges from that document node to entities resolved by alias match,
- `EntityDraft` records for new mentions the deterministic resolver could not identify.

**How mentions resolve.** The resolver reads the `entity_aliases` index under the reserved `name` namespace first, and only falls back to a bounded graph scan for a name the index has never seen — minting the binding so the scan is self-eliminating rather than permanent. Matching is exact equality after normalization (trim, collapse whitespace, case-fold, NFC); nothing fuzzy, and an ambiguous name is left unresolved rather than guessed. See [schemas.md → EntityAlias → The reserved `name` namespace](schemas.md#the-reserved-name-namespace) for the full rule and its failure modes. To audit what a memory bound, call `graph_store.get_aliases(entity_id, source_system="name")`.

Extraction is purely additive: `save_memory` itself behaves exactly as before, and an extraction failure never causes `save_memory` to fail.

### Two-step enablement

Both halves are required. Either alone is insufficient.

1. **An `LLMClient` must be obtainable.** One of:
   - (preferred) An `llm:` block in `~/.trellis/config.yaml` (or `$TRELLIS_CONFIG_DIR/config.yaml`) — see below.
   - (fallback) An `OPENAI_API_KEY` or `ANTHROPIC_API_KEY` environment variable visible to the MCP server process.
2. **The feature flag must be set.** `TRELLIS_ENABLE_MEMORY_EXTRACTION=1` (also accepts `true`, `yes`, `on`).

### Configuration via `~/.trellis/config.yaml`

`trellis admin init` emits a commented-out `llm:` block at the bottom of `config.yaml`. Uncomment it and fill in the relevant fields:

```yaml
llm:
  provider: openai              # or "anthropic"
  api_key_env: OPENAI_API_KEY   # env var name (preferred)
  # api_key: sk-...             # OR literal value (discouraged)
  model: gpt-4o-mini            # default model for generate() calls
  # base_url: https://...       # optional, for proxies / self-hosted
  # embedding:                  # optional; inherits provider/key from parent
  #   provider: openai
  #   model: text-embedding-3-small
```

**`api_key_env` vs `api_key`.** Prefer `api_key_env` — it keeps the literal secret out of the config file (and out of shell history, backups, accidentally-committed dotfiles, screen shares). Use `api_key` only for ephemeral test setups.

**Fallback behavior worth knowing.** If both `api_key_env` and `api_key` are set and the referenced env var is **unset**, the literal `api_key` value is used as a fallback. This is deliberate — it lets operators set a safe default in config while allowing per-shell override via env — but it can surprise someone debugging "why is my staging key being used?" Set `api_key_env` alone (no literal) if you want env-only resolution with a hard failure when the env var is missing.

### Routing a consumer to its own tier

One `llm:` block means every LLM caller shares one provider, one model and one
bill. `llm.tiers` names alternative blocks and `llm.routes` assigns a **consumer**
to one of them, so reconciliation can run on a thinking model while session
capture runs on something cheap:

```yaml
llm:
  provider: openai
  api_key_env: OPENAI_API_KEY
  base_url: http://localhost:4000/v1   # a router in front of several models
  model: bulk

  tiers:
    deep:
      model: deep                      # inherits provider/base_url/key above
    local:
      provider: openai                 # OpenAI-compatible, different endpoint
      base_url: http://localhost:11434/v1
      api_key: ollama                  # its own credential unit (see below)
      model: hermes3:8b

  routes:
    reconcile: deep
    precedent_mining: deep
    session_capture: local
    classify_shadow: local
```

The consumers are `memory_extraction`, `session_capture`, `classify_shadow`,
`enrichment`, `precedent_mining`, `reconcile`, `pack_judge`, `precedent_distill` and
`precedent_merge` (the last two refuse any route not declared `local: true`) — `LLMConsumer` in
[`llm/routing.py`](../../src/trellis/llm/routing.py). A consumer with no route
builds from the parent block exactly as it did before tiers existed, so adding
`tiers:`/`routes:` to a working config changes nothing until a route names a
consumer.

Four rules decide what a routed consumer actually gets, and each of them exists
because the alternative fails silently:

- **`provider`, `base_url` and `model` are taken from the tier when it sets them,
  and from the parent when it does not.** That is what makes a one-line tier
  (`deep: {model: deep}`) useful against a router.
- **Credentials move as a unit.** If the tier body carries *any* credential key
  (`api_key_env`, `api_key`), the tier supplies **all** of them and the parent's
  are not consulted; if it carries none, the parent's are used whole. A tier
  cannot inherit `api_key_env` from the parent and override `api_key` itself —
  that mixture resolves to whichever the parent's fallback chain picks, which is
  the "why is my staging key being used?" surprise one layer deeper.
- **A tier that changes `provider` must set its own `base_url`.** Inheriting the
  parent's endpoint under a different provider is a validation error rather than
  a request posted to the wrong API.
- **A routed consumer never falls back to the parent.** If its tier cannot build
  a client, the caller gets `None` and a `llm_client_routed_tier_unbuildable`
  warning naming the tier. Falling back would run the expensive consumer on the
  cheap block and report success.

`validate_llm_routing` checks the **whole** block on every resolve, not just the
route being asked for, so a typo in a route nobody has exercised yet surfaces on
the first build rather than the first use. A malformed block raises
`LLMRoutingError`, which is a `ConfigError`: every CLI command exits
`EXIT_STORE` (5) on it, on both `--format` arms.

**`TRELLIS_RECONCILE_MODEL` does not select the reconcile model.** It is a label
written into the `MEMORY_OP_JUDGED` payload and nothing else — `configured_model_id()`
feeds the event, not the client. The model the reconcile judge actually calls
comes from `llm.routes.reconcile` (or the parent block when unrouted). The two
can disagree, and until a route exists the label is the only thing that ever
looked like a model selector, which is why this reads as a correction rather than
a note.

### Verification via `trellis admin llm-routes`

`trellis admin llm-routes` resolves every consumer **without building a
client** — no key is read, no network call is made — and says where each one's
credential would come from:

```
$ trellis admin llm-routes

                                  LLM routes
 Consumer          Tier       Provider  Model        Base URL                  Key
 memory_extraction (parent)   openai    bulk         http://localhost:4000/v1  env (OPENAI_API_KEY)
 session_capture   local      openai    hermes3:8b   http://localhost:11434/v1 literal
 reconcile         deep       openai    deep         http://localhost:4000/v1  env (OPENAI_API_KEY)
```

`credential_source` is `env`, `literal` or `none`; the key itself is never
printed, and any `user:password@` part of a `base_url` is masked — a URL is the
one other field a credential can hide in. Exit code is `EXIT_OK` when the block
resolves and `EXIT_STORE` when it does not, on either format.

### Verification via `trellis admin check-extractors`

The CLI ships a readiness probe that reports whether the extractor pipeline will actually run:

```
$ trellis admin check-extractors

Tiered Extraction — Readiness Report

LLM client:
  OK configurable from /home/user/.trellis/config.yaml (provider=openai, model=gpt-4o-mini)
  OK OPENAI_API_KEY/ANTHROPIC_API_KEY env var is set (env fallback available)

Memory-extraction feature flag:
  OK TRELLIS_ENABLE_MEMORY_EXTRACTION=1

Dependencies for save_memory extractor:
  OK alias resolver (graph_store — always available)
  OK LLM client (via registry config or env)
  OK memory prompt template

Status: READY
```

Exit codes are CI-friendly:

| Code | Status   | Meaning |
|------|----------|---------|
| `0`  | READY    | LLM client configured AND feature flag set. Pipeline will run. |
| `1`  | WARN     | Non-fatal. Flag unset (pipeline inert) OR flag set with only env fallback available (works, but operators should move config into `llm:` block). |
| `1`  | BLOCKED  | Feature flag is on but no `LLMClient` is obtainable anywhere. Extraction would silently skip in production — this is the configuration bug you most want the probe to catch. |

Use `--format json` for machine-readable output (same schema, plus a `warnings` array with severity/signal/message); its `status` field (`warn` or `blocked`) tells the two exit-`1` rows apart.

The probe resolves `memory_extraction`'s **route**, not the parent block, so the
`provider=` / `model=` it reports are the ones the extractor will really call and
a routed consumer names its tier. Two consequences follow from the routing rules
above and are worth reading off the report rather than rediscovering:

- The `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` env fallback is reported as usable
  **only when `memory_extraction` is unrouted**. A route is an operator choosing
  a model; falling back to whatever `OPENAI_API_KEY` points at would run a
  different one and call it ready.
- A malformed `llm.tiers` / `llm.routes` block is reported as the finding, naming
  the setting, instead of raising a traceback — a readiness probe that dies on
  the configuration it exists to check is the least useful failure available.

### Graceful degradation

Without the feature flag, `save_memory` behaves identically to the pre-8A version: the document is stored, `MEMORY_STORED` is emitted, and control returns to the caller. No extractor is built, no LLM call is made, no entities or mentions are produced. The only way to accidentally incur LLM cost from `save_memory` is to explicitly opt in via the env var.

### Testing the pipeline

When writing tests that exercise the extraction path, **inject a fake LLM by monkeypatching `registry.build_llm_client` at the instance level**, not the class:

```python
def test_save_memory_runs_extractor(registry, monkeypatch):
    fake = FakeLLMClient(canned_response=...)
    monkeypatch.setattr(registry, "build_llm_client", lambda *, consumer=None: fake)
    monkeypatch.setenv("TRELLIS_ENABLE_MEMORY_EXTRACTION", "1")
    # ... invoke save_memory, assert on resulting graph state
```

Instance-level patching is the pattern Step 8B's new MCP tests use. It keeps the substitution scoped to the single `StoreRegistry` under test and does not leak into other tests sharing the class.

**The fake must accept `consumer=`.** Every call site passes it — keyword-only,
so `lambda: fake` raises `TypeError` rather than returning the fake, and a caller
that swallows build failures turns that into a silent skip. Accepting and
ignoring it is fine for a test that does not care which tier it is standing in
for; assert on it when the test is about routing. `tests/unit/test_llm_consumer_rule.py`
pins the other half by AST over `src/` — every `build_llm_client(...)` there names
an `LLMConsumer` member, because the `None` default means a forgotten `consumer=`
builds from the parent block and is indistinguishable from a pre-tier deployment:
nothing raises, nothing logs, and `trellis admin llm-routes` keeps printing a
route that reaches no code.

---

### Repairing a lost extraction

When `trellis analyze health --format json` lists ids under `memory_extraction.lost_document_ids`, those memories are stored with no entity extracted. To repair them:

1. Fix the cause first (the failure kinds are in `memory_extraction.lost_by_kind`; `max_tokens_reached` means the completion budget, `TRELLIS_MEMORY_EXTRACTION_COMPLETION_TOKENS`, is too low).
2. Dry run: `trellis admin reextract-memories --lost --format json`. Check each document's `status` and `totals.eligible_documents` / `totals.eligible_characters`, the basis of the LLM spend.
3. Apply: `trellis admin reextract-memories --lost --apply --format json`. A `failed_<kind>` status is the pass's own failure; the run continues past it and exits `5`.
4. Re-run `trellis analyze health --format json`: a repaired document is gone from `lost_document_ids` and counted in `repaired_documents`. A second `--apply` reports `skipped_not_lost` for each repaired document (with `--lost` it no longer selects them) and sends nothing. Run one `--apply` at a time; concurrent runs are not locked.

---

## Playbook 13: Building a client extractor package

**When to use:** You need to feed metadata from a custom source system (Unity Catalog, dbt, OpenLineage, internal asset catalog, …) into Trellis, and the source has domain-specific types that don't fit the agent-centric core enums.

**Core principle:** Client-side extraction + HTTP submission beats server-side plugins for the 80% case. Your reader lives in *your* package, with *your* dependencies, and submits drafts via `POST /api/v1/extract/drafts`. Server stays generic.

### 1. Fork the skeleton

```bash
cp -r examples/trellis_example_extractor trellis_your_system
```

Files:

- **`reader.py`** — the extractor. Pure function: reads your source → emits `EntityDraft` / `EdgeDraft`. No store access, no HTTP.
- **`types.py`** — optional typed Pydantic models for your `properties` payloads. Validated client-side.
- **`sync.py`** — the submission script. Instantiates `TrellisClient`, calls `extract()`, submits.

### 2. Choose a type namespace

Use `<your_system>.<resource>` for `entity_type` and `edge_kind`:

```python
ENTITY_TYPE_TABLE = "unity_catalog.table"
ENTITY_TYPE_SCHEMA = "unity_catalog.schema"
EDGE_KIND_CONTAINS = "unity_catalog.contains"
EDGE_KIND_DERIVED_FROM = "unity_catalog.derived_from"
```

Core accepts any string at the storage and API layers ([AGENTS.md](../../AGENTS.md#store-abstraction-srctrellisstores)). Namespacing keeps domains from colliding and makes effectiveness analysis legible.

### 3. Implement the extractor

Conform to the `DraftExtractor` Protocol (structural — no inheritance needed):

```python
from trellis_sdk.extract import (
    EdgeDraft,
    EntityDraft,
    ExtractionBatch,
    ExtractorTier,
)

class UnityCatalogExtractor:
    name = "trellis_unity_catalog.reader"   # used in audit trail
    version = "0.3.1"                        # semver recommended
    tier = ExtractorTier.DETERMINISTIC       # or HYBRID / LLM

    def extract(self, uc_metadata) -> ExtractionBatch:
        entities = [
            EntityDraft(
                entity_type="unity_catalog.table",
                name=t.full_name,
                entity_id=f"uc://{t.full_name}",  # stable ID = resolvable edges
                properties={"columns": t.columns, "owner": t.owner},
            )
            for t in uc_metadata.tables
        ]
        edges = [...]
        return ExtractionBatch(
            source="unity_catalog",
            extractor_name=self.name,
            extractor_version=self.version,
            tier=self.tier,
            entities=entities,
            edges=edges,
            idempotency_key=f"uc-sync-{uc_metadata.snapshot_id}",
        )
```

### 4. Submit

```python
from trellis_sdk import TrellisClient

client = TrellisClient(base_url="https://trellis.prod")
batch = UnityCatalogExtractor().extract(fetch_uc())
result = client.submit_drafts(batch)
print(f"{result.succeeded}/{result.entities_submitted + result.edges_submitted} succeeded")
```

### 5. Idempotency

Pass a stable key so reruns dedupe:

```python
client.submit_drafts(batch, idempotency_key=f"uc-sync-{snapshot_id}")
```

Or embed it in the batch (`ExtractionBatch.idempotency_key`). The `Idempotency-Key` header wins when both are set — useful for a CI wrapper to inject a run ID without modifying the extractor.

The server stamps `{key}:{i}` on each command, so per-entity deduplication survives repeated submissions at the `MutationExecutor` layer.

### 6. Operational shape

- **Run it as a CronJob / scheduled Action.** One sync script per source, per schedule, per environment.
- **One idempotency key per snapshot.** Use a source-system snapshot ID (git SHA, DB timestamp, warehouse version) — not `datetime.now()`, which would dedupe nothing.
- **Chunk large syncs.** For >10k entities, split into batches and submit sequentially. The response includes `executed` / `succeeded` counts per batch.
- **Typed exceptions.** Catch `TrellisHttpError` for any HTTP-boundary failure, or branch on the subclasses: `TrellisRateLimitError` (429, exposes `retry_after_seconds`), `TrellisClientError` (other 4xx, don't retry), `TrellisServerError` (5xx, transient), `TrellisTransportError` (no response — connection refused, timeout, DNS). Wrap `submit_drafts()` with your retry policy.

### 7. Testing

Use `trellis.testing.in_memory_client` to test your extractor end-to-end without running a server:

```python
from pathlib import Path
from trellis.testing import in_memory_client

def test_extractor_roundtrip(tmp_path):
    with in_memory_client(tmp_path / "stores") as client:
        batch = UnityCatalogExtractor().extract(fixture_metadata())
        result = client.submit_drafts(batch)
        assert result.succeeded == result.entities_submitted + result.edges_submitted
```

### 8. When to upgrade to a server plugin instead

Stay client-side unless you need:

- A custom store backend (your entities need a different storage model than SQLite/Postgres).
- A custom classifier that reads stored state to decide tags.
- A policy gate that evaluates cross-entity rules.

Those run in the API process — they're the plugin-loader path from Step 5 (tracked in [TODO.md](../archive/TODO.md)), not this playbook.

See [examples/trellis_example_extractor/](../../examples/trellis_example_extractor/) for a complete working skeleton.

## Playbook 14: Wiring workflow hooks (context in, trace + feedback out)

**When to use:** When a workflow engine (or any custom agent loop) should
inject prior art before each step and record a trace + feedback after,
without crashing the host task if Trellis is down.

### Steps

1. Construct the three hooks once per run, sharing one HTTP client:

```python
from trellis_sdk import ContextInjector, TraceRecorder, ResultFeedback, TrellisClient

client = TrellisClient(base_url="http://127.0.0.1:8420")
injector = ContextInjector(client)
recorder = TraceRecorder(client, workflow_id=run_id, agent_id="planner", domain="orders-api")
feedback = ResultFeedback(client)
```

2. **Pre-step** — inject context into the agent's prompt:

```python
brief = injector.for_intent(step_intent, domain="orders-api")  # "" if unavailable
prompt = f"{step_intent}\n\n{brief}" if brief else step_intent
```

`domain=` on the read drops items tagged with another domain; omit it to inject context from every project.

3. Run the step (your agent / tool / LLM call), timing it.

4. **Post-step** — record the trace (success *and* failure) and the result:

```python
trace_id = recorder.record(
    step_name="plan", status="success" if ok else "failure",
    duration_ms=elapsed_ms, summary=summary, error=None if ok else err,
)
if ok:
    feedback.record_success(
        target_entity_id=entity_id, result_name="plan output",
        summary=summary, pack_id=pack_id, helpful_item_ids=helpful,
    )
else:
    feedback.record_failure(
        target_entity_id=entity_id, error_summary=err,
        trace_id=trace_id, pack_id=pack_id, unhelpful_item_ids=noise,
    )
```

### Key Points

- **No exception ever escapes a hook** by default. Failures log a warning and
  return a sentinel (`""`, `None`, or `HookResult(ok=False)`). Pass
  `raise_errors=True` to any hook constructor to opt into exceptions.
- Pass `pack_id` to `record_success` / `record_failure` to grade the
  supporting pack in the same call — it routes through the authoritative
  `record_feedback` EventLog path.
- Record failures, not just successes — failure traces are how the graph
  learns from mistakes.

### If It Fails

If the server is unreachable the step still completes — context comes back
empty and the post-step writes are no-ops. Reconcile later once the server is
back; nothing is lost on the host side. See
[examples/hooks_generic_workflow.py](../../examples/hooks_generic_workflow.py)
for a runnable end-to-end demo.

## Playbook 15: Recovering from a broken embedder config

**When to use:** `embed_on_ingest_resolve_failed` with `component=embedding_fn`
(ingest-time, from `run_embed_on_ingest`), `mcp_prewarm_optional_unavailable`
with `component=embedding_fn` (http startup), or a pack whose `axes.semantic`
reads `"embedder_failed"` (retrieval-time, any surface) shows up. All three
mean `registry.embedding_fn` is raising — a config error (bad
`TRELLIS_EMBEDDING_FN` / `embeddings.provider` path, missing provider extra,
missing API key), not a transient outage. The cause fails every ingest and
every semantic-axis resolve identically until the setting is fixed, but
nothing raises on it: the hook logs the resolve failure **once per distinct
`(component, error_type, setting)` per process** rather than once per
document — see each event's `error_type` and `setting` fields for what to
fix; `reason` in a `run_embed_on_ingest` summary carries the same two fields
and never the exception's own message text — and retrieval degrades instead
of failing: keyword and graph still run, the pack carries `axes.semantic ==
"embedder_failed"` plus `axes.embedder_error_type` / `axes.embedder_setting`
(the same two fields, never the message), and
`PACK_ASSEMBLED.strategy_failures` records one semantic entry per build
without counting toward, or blocking, a required-strategy or
all-axes-failed refusal.

A broken `vector_store` resolve logs the same `embed_on_ingest_resolve_failed`
(or `mcp_prewarm_optional_unavailable`) event with `component=vector_store`,
and no-ops the same way; at retrieval time it is the pre-existing
`axes.semantic == "misconfigured"` state (a *resolved* embedder whose vector
backend failed), not `embedder_failed`. Its `setting` names a
`stores.vector.*` key, or `backend.NAME` for a missing extra, rather than one
of the embedder keys in step 1. A `ConfigError` can also mean the backend was
unreachable when the store was first opened (pgvector reports a failed
connection as `stores.vector.dsn`), so check reachability before editing
anything. A failed store instantiation is not cached: once the backend is
reachable, the next write resolves it again without a restart. An edited
config still needs the restart step 2 describes. Step 2's "see the full
cause" trick works unchanged here too — `reindex-vectors` resolves
`vector_store` before its dry-run branch, so a `ConfigError` surfaces with
its message at exit `5`. Either way, documents stored while the vector store
was failing were never embedded, so step 3's backfill applies unchanged.

### Steps

1. **Read the fields, not a traceback.** `setting` names what to fix, and
   it is not always an editable key:
   - `TRELLIS_EMBEDDING_FN` or `embeddings.provider` — a bad dotted import
     path, or (config only) a non-string value such as a YAML boolean
     (`provider: off` parses to `False`); delete the key or set it to
     `null` to mean "not configured" instead.
   - `embeddings.api_key_env` — an OpenAI provider configured but no API
     key resolved (set that key to the name of an env var holding it, set
     `embeddings.api_key` to a literal, or export `OPENAI_API_KEY`).
   - `backend.openai-embeddings` — the `llm-openai` extra is not
     installed. This one names the backend, not a config key: there is
     nothing to edit, only `uv pip install -e ".[llm-openai]"` to run.

   `error_type` narrows the cause further: `BackendNotInstalledError` →
   missing extra (see above), `ConfigError` → bad path or missing key,
   anything else → the target module's own import-time bug.
2. **Fix the setting** (install the extra, set the API key, correct the
   dotted path) and **restart**. This is not because the resolve is
   memoized — a raise caches nothing, so every later access re-resolves
   and fails the same way — but because the `embeddings:` block is read
   once, when the `StoreRegistry` is constructed; a running process
   cannot see an edited `config.yaml` or environment afterward. Under MCP
   **http** or the REST API, "restart" means restarting that server
   process. Under MCP **stdio** there is one process per client session,
   so it means relaunching the client (the session that owns the config),
   not a server-side command. The CLI resolves a fresh `StoreRegistry` on
   every invocation, so it needs no restart at all.
   - **To see the full cause before fixing anything** — the dotted-path
     sub-reason (module missing, attribute missing, not callable), or
     `BackendNotInstalledError`'s install hint — `error_type`/`setting`
     don't carry it, but the CLI boundary's rendered message does. Run
     `trellis admin reindex-vectors --dry-run --format json`: it resolves
     `registry.embedding_fn` before its dry-run branch, so the same
     failure surfaces there with the original message, at exit code `5`.
3. **Backfill what arrived while it was broken.** With
   `TRELLIS_ENABLE_EMBED_ON_INGEST` on, documents written during the outage
   were stored (ingest never fails on this) but never embedded. Run:

   ```bash
   trellis admin reindex-vectors --format json
   ```

   It walks every document missing a vector and embeds it through the now-fixed
   `embedding_fn`, via the same `build_vector_row` core the live hook uses. See
   [operations.md → `trellis admin reindex-vectors`](operations.md#trellis-admin-reindex-vectors-backfill)
   for flags (`--batch-size`, `--limit`, `--force`, `--dry-run`).

### If It Fails

A fix that doesn't stick (the warning keeps recurring with the same
`(component, error_type, setting)` after a restart) means the edited setting isn't the
one actually read in this environment — check for an env var shadowing
`config.yaml`, or a `TRELLIS_CONFIG_DIR` pointed somewhere other than
expected. `trellis admin reindex-vectors` itself exits loudly (not silently
indexing nothing) when the embedder or vector store is still unconfigured.

---

## Playbook 16: Backfilling the project record on older session captures

Session captures written before the sweep recorded which project a session ran in
carry no `domain_resolution` record, and the sweep never revisits them. Backfill it
from the transcripts that are still on disk.

### Steps

1. **Check the gap.** `trellis analyze domains --format json` counts captures by their
   record; `capture_domain_resolution.by_how.unrecorded` is the number without one.
2. **Dry run.** The default writes nothing:

   ```bash
   trellis worker backfill-project-records --format json
   ```

   Read `outcomes`: `would_write` is what `--apply` will write; `not_a_capture` is a
   row under the prefix that lacks the sweep's marks (a caller wrote it; it gets no
   record); `transcript_missing`
   is captures whose transcript is gone (they stay unrecorded; nothing is guessed);
   `ambiguous` is a session id whose transcripts disagree (or mix a temp directory
   with another); `ephemeral` is a capture
   whose session ran in a temp directory (the sweep would not have captured it, and
   it gets no record). Expect many records with `project_from: cwd_absent` where
   launch directories have since been removed; such a record is unverified (a removed
   worktree resolves to its own directory name).
3. **Apply in a quiet period.** There is no compare-and-swap: a write to the same row
   between the backfill's re-read and its write (a few milliseconds per row) is lost.
   The API and MCP processes write capture rows at any time (supersession stamps,
   noise tags, labels, retention, redaction, corrections), so pick a quiet period and
   never run it alongside a bulk writer: a capture sweep, `analyze apply-noise-tags`,
   a retention prune, `admin resync-vector-metadata` or a classify refresh.

   ```bash
   trellis worker backfill-project-records --apply --format json
   ```

   Add `--limit N` to go in steps, and `--stale-versions` to also rewrite records made
   under an older rule version (a capture-time record is never replaced by a
   `cwd_absent` one: `stale_kept`).
4. **Confirm.** A second `--apply` reports `written: 0`, and `trellis analyze domains`
   shows the `unrecorded` bucket shrunk by `written`.

### If It Fails

A non-zero exit means some captures are `error`: their record could not be computed
(see `capture_record_backfill_failed` in the log). They are left without a record and
the rest are written; rerun after fixing the cause. Nothing served changes either way.
See [operations.md → `trellis worker backfill-project-records`](operations.md#trellis-worker-backfill-project-records).
