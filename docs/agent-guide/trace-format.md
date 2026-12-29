# Trace Format Reference

Complete reference for constructing valid trace JSON for ingestion into the Trellis.

## Trace Schema

A `Trace` is the primary record of an agent or workflow execution. Every trace is immutable after ingestion.

### Top-Level Fields

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `trace_id` | `string` | No | Auto-generated ULID | Unique identifier. Omit to let the system generate one. |
| `source` | `TraceSource` | **Yes** | -- | Who produced this trace. One of: `agent`, `human`, `workflow`, `system`. |
| `intent` | `string` | **Yes** | -- | What this trace was trying to accomplish. |
| `steps` | `list[TraceStep]` | No | `[]` | Ordered list of steps executed. |
| `evidence_used` | `list[EvidenceRef]` | No | `[]` | References to evidence consumed as input. |
| `artifacts_produced` | `list[ArtifactRef]` | No | `[]` | References to artifacts created as output. |
| `outcome` | `Outcome` | No | `null` | Final outcome of the trace. |
| `feedback` | `list[Feedback]` | No | `[]` | Quality feedback recorded against this trace. |
| `context` | `TraceContext` | **Yes** | -- | Execution context (agent, team, domain, timing). |
| `metadata` | `dict` | No | `{}` | Arbitrary key-value pairs. MCP `save_experience` and `execute_mutation` set `project` themselves; see [Project stamp](#project-stamp). |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. Do not set manually. |
| `created_at` | `datetime` | No | Current UTC time | When the trace was created. |
| `updated_at` | `datetime` | No | Current UTC time | When the trace was last updated. |

### TraceSource Enum

| Value | Use When |
|-------|----------|
| `agent` | An AI agent performed the work |
| `human` | A human performed the work |
| `workflow` | An automated workflow or pipeline ran |
| `system` | A system-level operation (maintenance, migration) |

### TraceStep

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `step_type` | `string` | **Yes** | -- | Category of step (e.g., `tool_call`, `llm_call`, `decision`, `observation`). |
| `name` | `string` | **Yes** | -- | Human-readable step name (e.g., `search_codebase`, `create_pr`). |
| `args` | `dict` | No | `{}` | Input arguments passed to the step. |
| `result` | `dict` | No | `{}` | Output from the step. |
| `error` | `string` | No | `null` | Error message if the step failed. |
| `duration_ms` | `int` | No | `null` | Execution time in milliseconds. |
| `started_at` | `datetime` | No | Current UTC time | When the step started. |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### Outcome

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `status` | `OutcomeStatus` | No | `"unknown"` | Final status of the trace. |
| `metrics` | `dict` | No | `{}` | Quantitative metrics (e.g., `{"files_changed": 3}`). |
| `summary` | `string` | No | `null` | Brief human-readable summary of what happened. |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### OutcomeStatus Enum

| Value | Meaning |
|-------|---------|
| `success` | All goals achieved |
| `failure` | Goals not achieved |
| `partial` | Some goals achieved, others not |
| `unknown` | Outcome not yet determined |

### Feedback

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `feedback_id` | `string` | No | Auto-generated ULID | Unique identifier. |
| `rating` | `float` | No | `null` | Quality score, typically 0.0 to 1.0. |
| `label` | `string` | No | `null` | Categorical label (e.g., `good`, `needs_improvement`). |
| `comment` | `string` | No | `null` | Free-text comment. |
| `given_by` | `string` | No | `"unknown"` | Who provided the feedback. |
| `given_at` | `datetime` | No | Current UTC time | When feedback was given. |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### TraceContext

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `agent_id` | `string` | No | `null` | ID of the agent that executed this trace. |
| `team` | `string` | No | `null` | Team or group context. |
| `domain` | `string` | No | `null` | The project or system the work belongs to (e.g., `orders-api`, `storefront-web`), never a kind of work. A read scoped to another domain drops the trace. |
| `workflow_id` | `string` | No | `null` | Workflow ID if triggered by a workflow. |
| `parent_trace_id` | `string` | No | `null` | Parent trace ID for nested executions. |
| `started_at` | `datetime` | No | Current UTC time | When execution started. |
| `ended_at` | `datetime` | No | `null` | When execution ended. |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### EvidenceRef

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `evidence_id` | `string` | **Yes** | -- | ID of the evidence item. |
| `role` | `string` | No | `"input"` | Role of this evidence (e.g., `input`, `reference`, `context`). |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### ArtifactRef

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `artifact_id` | `string` | **Yes** | -- | ID of the artifact. |
| `artifact_type` | `string` | **Yes** | -- | Type of artifact (e.g., `file`, `pr`, `note`, `entity`). |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version. |

### Project stamp

A trace saved through the MCP `save_experience` tool, or ingested through MCP `execute_mutation` with `operation="trace.ingest"`, gets `metadata["project"]` from the server, not from the agent: `TRELLIS_PROJECT` when set, else the git repository containing the stdio server's working directory (a linked worktree reports its main repository), else `null`. The server's value always owns the key, even when it is `null`. An agent-supplied `project` that disagrees is kept as `metadata["project_unverified"]`. Over the HTTP transport only `TRELLIS_PROJECT` counts, because one server answers every caller. Traces ingested any other way (the CLI or REST) are not stamped and keep whatever `project` they carry. Query it with `json_extract(trace_json, '$.metadata.project')` (SQLite) or `trace_json->'metadata'->>'project'` (Postgres).

---

## Examples

### Example 1: Simple Agent Tool Call (Success)

```json
{
  "source": "agent",
  "intent": "Find and fix the broken import in auth_service.py",
  "steps": [
    {
      "step_type": "tool_call",
      "name": "search_codebase",
      "args": {"query": "from auth_service import", "file_pattern": "*.py"},
      "result": {"matches": 3, "files": ["api/routes.py", "api/middleware.py", "tests/test_auth.py"]},
      "duration_ms": 450
    },
    {
      "step_type": "tool_call",
      "name": "edit_file",
      "args": {"file": "api/routes.py", "old": "from auth_service import verify", "new": "from auth.service import verify"},
      "result": {"status": "applied"},
      "duration_ms": 120
    }
  ],
  "outcome": {
    "status": "success",
    "metrics": {"files_changed": 1},
    "summary": "Fixed broken import in api/routes.py — changed auth_service to auth.service"
  },
  "context": {
    "agent_id": "code-orchestrator",
    "domain": "orders-api",
    "started_at": "2026-03-10T14:30:00Z",
    "ended_at": "2026-03-10T14:30:05Z"
  }
}
```

### Example 2: Multi-Step Workflow (Partial Outcome)

```json
{
  "source": "workflow",
  "intent": "Deploy v2.3.1 to staging and run smoke tests",
  "steps": [
    {
      "step_type": "tool_call",
      "name": "git_tag",
      "args": {"tag": "v2.3.1", "ref": "main"},
      "result": {"sha": "a1b2c3d"},
      "duration_ms": 800
    },
    {
      "step_type": "tool_call",
      "name": "deploy",
      "args": {"environment": "staging", "version": "v2.3.1"},
      "result": {"status": "deployed", "url": "https://staging.example.com"},
      "duration_ms": 45000
    },
    {
      "step_type": "tool_call",
      "name": "run_smoke_tests",
      "args": {"suite": "smoke", "target": "https://staging.example.com"},
      "result": {"passed": 18, "failed": 2},
      "error": "2 smoke tests failed: test_login_redirect, test_payment_flow",
      "duration_ms": 30000
    }
  ],
  "evidence_used": [
    {"evidence_id": "ev_01JRK5N7QF8GHTM2XVZP3CWD9E", "role": "reference"}
  ],
  "artifacts_produced": [
    {"artifact_id": "deploy_staging_v2.3.1", "artifact_type": "deployment"}
  ],
  "outcome": {
    "status": "partial",
    "metrics": {"tests_passed": 18, "tests_failed": 2},
    "summary": "Deployed v2.3.1 to staging successfully but 2 of 20 smoke tests failed"
  },
  "context": {
    "workflow_id": "deploy_staging",
    "domain": "storefront-web",
    "team": "infra",
    "started_at": "2026-03-10T16:00:00Z",
    "ended_at": "2026-03-10T16:01:16Z"
  }
}
```

### Example 3: Human Action with Feedback

```json
{
  "source": "human",
  "intent": "Review and approve PR #847 for the billing refactor",
  "steps": [
    {
      "step_type": "decision",
      "name": "review_pr",
      "args": {"pr_number": 847, "repository": "acme/billing"},
      "result": {"verdict": "approved", "comments_left": 3}
    },
    {
      "step_type": "observation",
      "name": "note_risk",
      "args": {},
      "result": {"note": "Migration script needs manual verification on prod data volume"}
    }
  ],
  "outcome": {
    "status": "success",
    "summary": "PR #847 approved with 3 comments. Flagged migration risk for prod."
  },
  "feedback": [
    {
      "rating": 0.85,
      "label": "good",
      "comment": "Thorough review that caught the migration risk early",
      "given_by": "tech-lead"
    }
  ],
  "context": {
    "agent_id": "nathan",
    "domain": "billing",
    "team": "payments",
    "started_at": "2026-03-10T10:00:00Z",
    "ended_at": "2026-03-10T10:25:00Z"
  }
}
```

---

## Graph Extraction (opt-in)

By default, ingesting a trace stores it in the TraceStore but does **not** populate the knowledge graph. Setting `TRELLIS_ENABLE_TRACE_EXTRACTION=1` turns on a deterministic, post-ingest extraction stage that mines the trace's *structured* fields into graph nodes and edges through the governed mutation pipeline. The flag works identically across the CLI (`trellis ingest trace`), REST (`POST /api/v1/traces`), and MCP (`save_experience`) paths. Extraction runs after the trace is durably stored, reads the trace without mutating it, and never fails the ingest if it errors.

Already-ingested traces can be backfilled with `trellis extract traces --since <days>` (see [operations.md](operations.md#trellis-extract-traces-backfill)).

### What gets extracted

Only structured fields are mined — free-text prose (`intent`, `step.args`/`step.result` payloads, `outcome.summary`) is deliberately left for a future opt-in LLM residue pass. Entity types and edge kinds are canonicalized to the well-known vocabulary (schema.org entity types, PROV-O edge verbs).

| Source field | Entity (id scheme) | Canonical type | Node role |
|--------------|--------------------|----------------|-----------|
| The trace itself | `trace:<trace_id>` | `Activity` | `semantic` |
| `context.agent_id` | `agent:<slug>` | `Agent` | `semantic` |
| `context.team` | `team:<slug>` | `Team` | `semantic` |
| `context.domain` | `domain:<slug>` | `Concept` | `semantic` |
| `tool_call` step `name` | `tool:<slug>` | `SoftwareApplication` | `structural` |
| `evidence_used[].evidence_id` | `evidence:<id>` | `Dataset` | `semantic` |
| `artifacts_produced[].artifact_id` | `artifact:<id>` | `File` (for `file`/`document` types) or `CreativeWork` | `semantic` |

| Edge | PROV-aligned kind |
|------|-------------------|
| Activity → Agent | `wasAttributedTo` |
| Activity → Team | `wasAssociatedWith` |
| Activity → domain Concept | `appliesTo` |
| Activity → tool SoftwareApplication | `used` |
| Activity → evidence Dataset | `used` |
| artifact File/CreativeWork → Activity | `wasGeneratedBy` |
| Activity → parent Activity (`context.parent_trace_id`) | `wasInformedBy` |

Edges are de-duplicated on `(source_id, kind, target_id)` *after* kind canonicalization, so a relationship a trace restates across N steps — 40 `tool_call` steps naming the same tool — yields one edge, not 40. Count expected edges from distinct relationships, not from steps.

Every emitted node and edge stamps property-based provenance: `source_trace_id`, `agent_id`, `extractor_tier` (`"deterministic"`; `trellis admin migrate-provenance` lifts it into the typed column as `"DETERMINISTIC"`), and `extraction_confidence` (the extractor's per-draft confidence — always `1.0` on this path, since every mined value is a structured field read). Edges are emitted with `allow_dangling=True` because trace graphs are inherently cross-batch (e.g. a parent trace's Activity or shared evidence is extracted by a different run).

### Verifiable fields (deterministic evidence)

`tool_call` step payloads are the one exception to "only structured fields are mined": the `Activity` node additionally carries `files_touched`, `files_read` and `commands_run`, parsed straight from the step `args` (`src/trellis/extract/evidence.py`). These are *evidence*, so an extractor's own claim can never displace them — an unattested value is demoted to a `<field>_unverified` companion property, and for `files_touched` the companion is the only place it appears.

Only these shapes are recognised, so a step that names its tool or arg differently contributes nothing (silently — a missing shape is preferable to a guessed one):

| Tool `name` (slugified) | Contributes to |
|--------------------------|----------------|
| `Edit`, `edit_file`, `Write`, `write_file`, `create_file`, `MultiEdit`, `NotebookEdit` | `files_touched` |
| `str_replace_editor` | `files_touched`, or `files_read` when `args.command == "view"` |
| `Read`, `read_file`, `View`, `view_file` | `files_read` |
| `Bash`, `shell`, `run_command`, `execute_command` | `commands_run` |
| any tool with a `patch` / `diff` / `unified_diff` arg, or whose name contains `patch` / `git_apply` | `files_touched`, from `---`/`+++`/`@@` unified-diff header triples |

Path args are read from `file_path`, `notebook_path`, `path`, `file`, `filename`; commands from `command`, `cmd`, `script` (bounded to 500 chars, ellipsis-marked). Files are **not** inferred from shell command text, and exit codes are not parsed — `step.result` has no payload contract to read one from.

For example, ingesting Example 1 above with the flag on produces an `Activity` node (`trace:<id>`), an `Agent` node (`agent:code-orchestrator`), a `Concept` node (`domain:orders-api`), and two `SoftwareApplication` nodes (`tool:search-codebase`, `tool:edit-file`), wired with `wasAttributedTo`, `appliesTo`, and two `used` edges.

### ID normalization

Name-derived ids (`tool:`, `agent:`, `team:`, `domain:`) are **slugified**: NFKC normalize, casefold, then join every run of alphanumeric characters with a single `-`. So `Bash`, `bash`, and `  BASH  ` all mint `tool:bash`, and `mcp__trellis__search` mints `tool:mcp-trellis-search`. Without this, every spelling of a tool name became its own permanent node.

The **display name stays raw** — the node named `tool:mcp-trellis-search` is still called `mcp__trellis__search`, because that is what an operator recognises. When two spellings collapse, the first one seen supplies the name.

Opaque ids are **not** normalized: `trace:`, `evidence:` and `artifact:` ids are caller-supplied identifiers (ULIDs, paths, tags) whose whole job is to join back to the thing they reference.

### Node role and the pack filter

Tool nodes are minted `node_role="structural"` — machine-generated plumbing, regenerated from source on every trace, three words long. That makes them invisible to retrieval by default (`PackBuilder` drops structural items unless `include_structural=True`) while leaving them fully traversable in the graph. Everything else stays `semantic`, including the per-trace `Activity` node (demoting it would hide trace memory from packs entirely) and `evidence:` / `artifact:` nodes (they point at real files and datasets).

**Existing graphs.** `node_role` is immutable across SCD-2 versions, so a `tool:<slug>` node an earlier release already wrote as `semantic` cannot be promoted in place. Extraction detects the collision before submitting and keeps the stored role, logging `extraction_node_role_conflict` with the node id — the batch succeeds and the node is left exactly as it was. Those nodes keep appearing in packs until they are deleted and re-minted; the log line is the list to work from.

### Document links

If the ingest path that produced a trace also rendered it into the DocumentStore, it can name the row in `metadata` — either `"document_ids": ["<doc_id>", ...]` or `"document_id": "<doc_id>"` — and the extractor carries that onto the `Activity` node as its `document_ids` link. Only the Activity gets it: `tool:` / `agent:` / `team:` nodes are shared across traces and a supplied `document_ids` *replaces* rather than merges the link, so fanning out would point every shared node at whichever trace was extracted last.

No in-tree ingest path sets these keys yet, so on a stock deployment trace-minted entities still carry an empty `document_ids`. The convention is here so a producer that *does* write a document alongside the trace has a defined place to name it.

### Confidence gate (opt-in)

`TRELLIS_TRACE_EXTRACTION_MIN_CONFIDENCE=<0.0-1.0>` drops drafts scoring below the floor, plus any edge left pointing at a dropped entity. Unset means **no gate** — turning trace extraction on never also turns a silent drop on. An unparseable or out-of-range value is treated as unset and logs a warning.

---

## Ingestion

### From a File

```bash
trellis ingest trace trace.json
```

### From Stdin

```bash
echo '{"source":"agent","intent":"test","context":{}}' | trellis ingest trace -
```

### With JSON Output

```bash
trellis ingest trace trace.json --format json
```

Output on success:

```json
{"status": "ingested", "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E", "source": "agent", "intent": "test", "already_ingested": false}
```

Output on validation error:

```json
{"status": "error", "message": "1 validation error for Trace\nsource\n  Input should be 'agent', 'human', 'workflow' or 'system' ..."}
```

### Nesting limit

A trace is refused at write time when `steps[].args`, `steps[].result`, `outcome.metrics` or `metadata`
nests more than 100 levels of containers (`MAX_TRACE_PAYLOAD_DEPTH`, in `trellis.stores.base.trace`).
A container is an object, a list, or anything the store would write as one: a pydantic model counts
as an object, and a tuple, set or frozenset counts as a list. A flat payload counts as 1 level. The error code is `trace_too_deep`, the
message names the field and the bound, and every surface reports it as a rejected write: MCP
`save_experience` raises `failed to store trace`, `POST /api/v1/traces` answers 400, and
`trellis ingest trace` exits 2 whether `--format` is `text` or `json`. If you hit it, flatten the
payload or store the nested part as a JSON string. A trace stored before the limit existed still loads.
The SQLite and Postgres trace stores apply the same check in `append`.

---

## Common Mistakes and Validation Errors

| Mistake | Error | Fix |
|---------|-------|-----|
| Missing `source` field | `Field required` | Add `"source": "agent"` (or `human`, `workflow`, `system`) |
| Missing `intent` field | `Field required` | Add `"intent": "description of what happened"` |
| Missing `context` field | `Field required` | Add `"context": {}` at minimum |
| Invalid `source` value | `Input should be 'agent', 'human', 'workflow' or 'system'` | Use one of the four valid enum values |
| Invalid `outcome.status` value | `Input should be 'success', 'failure', 'partial' or 'unknown'` | Use one of the four valid enum values |
| Extra fields not in schema | `Extra inputs are not permitted` | Remove unrecognized fields. The schema uses `extra="forbid"`. |
| `steps` not a list | `Input should be a valid list` | Wrap steps in `[]` |
| `duration_ms` as string | `Input should be a valid integer` | Use integer, not string |
| `rating` outside expected range | No schema error, but meaningless | Use 0.0 to 1.0 by convention |

### Repairs the server applies

Two mistakes are common enough that the write boundary repairs them rather than rejecting the
whole trace. Send the canonical shape anyway: a repaired write is accepted, and the reply says
what was repaired.

| You sent | Stored as |
|----------|-----------|
| `steps[i].result` as a string, e.g. `"ran 12 tests"` | `{"summary": "ran 12 tests"}` |
| `context.repo` | `metadata["repo"]` (top-level `metadata`, not `context`) |

- **Only a string `result` is repaired.** A number, list or `null` still rejects.
- **`context.repo` is not moved over a different value.** If `metadata.repo` already exists
  with another value, or `metadata` is not an object, the trace rejects as it always did.
- **Nothing else is repaired**, and a trace that still has another error is rejected for that
  error alone, with its usual path. `extra="forbid"` is unchanged.
- **It is visible.** MCP `save_experience` and `trellis ingest trace` add one line to the
  success reply (`repaired 2 fields (...); next time ...`); `trellis ingest trace --format json`
  adds a `repairs` list of `{path, rule}` items. Every surface, `POST /api/v1/traces` included,
  emits one `write.coerced` event per repaired write (surface, repair list, trace id, no
  content), and `trellis analyze health` counts them per rule beside rejections.

### Minimum Valid Trace

The absolute minimum valid trace JSON:

```json
{
  "source": "agent",
  "intent": "Describe what happened",
  "context": {}
}
```

All other fields have defaults or are optional.
