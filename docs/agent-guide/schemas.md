# Schema Catalog

Machine-readable reference for all Trellis Pydantic schemas. All models use `extra="forbid"` -- unrecognized fields cause validation errors.

Base schema version: `0.1.0`

> **Before designing an ingestion runner or domain schema, read [modeling-guide.md](modeling-guide.md) first.** This catalog tells you what fields exist; the modeling guide tells you how to decide what should become a node, a property, or a document — and how to avoid the graph-inflation anti-patterns we've seen in the wild. The decisions you make at modeling time are hard to undo later.

---

## Trace

Immutable record of an agent or workflow execution.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `trace_id` | `string` | No | ULID | Unique identifier |
| `source` | `TraceSource` | **Yes** | -- | Producer type |
| `intent` | `string` | **Yes** | -- | What this trace accomplished |
| `steps` | `list[TraceStep]` | No | `[]` | Steps executed |
| `evidence_used` | `list[EvidenceRef]` | No | `[]` | Evidence consumed |
| `artifacts_produced` | `list[ArtifactRef]` | No | `[]` | Artifacts created |
| `outcome` | `Outcome` or `null` | No | `null` | Execution outcome |
| `feedback` | `list[Feedback]` | No | `[]` | Quality feedback |
| `context` | `TraceContext` | **Yes** | -- | Execution context |
| `metadata` | `dict` | No | `{}` | Arbitrary key-value pairs |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

Related: TraceStep, Outcome, Feedback, TraceContext, EvidenceRef, ArtifactRef

```json
{
  "source": "agent",
  "intent": "Fix broken import in auth module",
  "steps": [
    {"step_type": "tool_call", "name": "edit_file", "args": {"file": "auth.py"}, "result": {"status": "applied"}, "duration_ms": 150}
  ],
  "outcome": {"status": "success", "summary": "Import fixed"},
  "context": {"agent_id": "code-orchestrator", "domain": "orders-api"}
}
```

---

## TraceStep

A single step within a trace.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `step_type` | `string` | **Yes** | -- | Step category (e.g., `tool_call`, `llm_call`, `decision`, `observation`) |
| `name` | `string` | **Yes** | -- | Step name |
| `args` | `dict` | No | `{}` | Input arguments |
| `result` | `dict` | No | `{}` | Output result |
| `error` | `string` or `null` | No | `null` | Error message if failed |
| `duration_ms` | `int` or `null` | No | `null` | Duration in milliseconds |
| `started_at` | `datetime` | No | UTC now | When step started |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "step_type": "tool_call",
  "name": "search_codebase",
  "args": {"query": "database pool", "file_pattern": "*.py"},
  "result": {"matches": 5, "files": ["db/pool.py", "db/config.py"]},
  "duration_ms": 320
}
```

---

## Outcome

Outcome of a trace execution.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `status` | `OutcomeStatus` | No | `"unknown"` | Outcome status |
| `metrics` | `dict` | No | `{}` | Quantitative metrics |
| `summary` | `string` or `null` | No | `null` | Brief summary |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "status": "partial",
  "metrics": {"tests_passed": 18, "tests_failed": 2},
  "summary": "Deployed but 2 smoke tests failed"
}
```

---

## Feedback

Quality feedback on a trace or precedent.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `feedback_id` | `string` | No | ULID | Unique identifier |
| `rating` | `float` or `null` | No | `null` | Quality score (0.0 to 1.0 by convention) |
| `label` | `string` or `null` | No | `null` | Categorical label |
| `comment` | `string` or `null` | No | `null` | Free-text comment |
| `given_by` | `string` | No | `"unknown"` | Who provided feedback |
| `given_at` | `datetime` | No | UTC now | When feedback was given |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "rating": 0.85,
  "label": "good",
  "comment": "Clean approach, well-tested",
  "given_by": "tech-lead"
}
```

---

## TraceContext

Context in which a trace was executed.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `agent_id` | `string` or `null` | No | `null` | Agent identifier |
| `team` | `string` or `null` | No | `null` | Team or group |
| `domain` | `string` or `null` | No | `null` | Domain scope |
| `workflow_id` | `string` or `null` | No | `null` | Workflow identifier |
| `parent_trace_id` | `string` or `null` | No | `null` | Parent trace for nesting |
| `started_at` | `datetime` | No | UTC now | Execution start |
| `ended_at` | `datetime` or `null` | No | `null` | Execution end |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "agent_id": "code-orchestrator",
  "domain": "orders-api",
  "team": "platform",
  "started_at": "2026-03-10T14:00:00Z",
  "ended_at": "2026-03-10T14:05:00Z"
}
```

### `metadata["domain_resolution"]` (recording only)

`domain` is free text, so one project can arrive under several spellings. When a trace with a `domain` is ingested through MCP `save_experience`, MCP `execute_mutation(operation="trace.ingest")`, REST `POST /traces` or CLI `trellis ingest trace`, the surface records how that domain resolves in the trace's top-level metadata. `context.domain` is stored exactly as sent.

```json
{"domain_resolution": {"raw": "Payments_Service", "resolved": "payments-service", "how": "normalised"}}
```

`how` is `empty`, `exact` (the value is a known name), `normalised` (stripped, casefolded, and runs of whitespace, `_` and `-` collapsed to one `-`, it matches a known name), `alias` (the value, or its normalised form, is an approved `classify.domain_aliases` entry or applied `domain_alias` overlay rule) or `new` (`resolved` is then the normalised form). Known names are alias targets, the keyword classifier's domains and the distinct `context.domain` values already stored, less stored spellings of alias keys (any name sharing an alias key's normalised form, unless it is itself an alias target; an exact alias hit is checked before a normalised match), read at most once a minute. The resolver never merges on similarity: a near name, including a prefix or suffix such as `ledger` vs `ledger-ai`, is only suggested. On `new` with close names, `save_experience` appends ` | domain "x" is new here; ...` naming up to three, on the same line, so the trace id stays the first token after `Trace saved:`. A prefix or suffix shorter than three characters suggests nothing. A caller-supplied `domain_resolution` key is kept as sent, and a resolver failure skips the record without failing the write. A `trace.ingest` command in the generic REST `POST /commands/batch` route records it too; the `trellis demo` seeder does not yet.

Serving does not read this record: precedents, advisories, graph seeding, domain nodes, per-domain reports and budgets all still read `context.domain`. One decision reads the document and pack records: under `TRELLIS_DEMOTION_CITATION_SCOPE=own_project` (default `all`, #1443) the noise-demotion gate compares a citing pack's record with the cited document's own and discounts an unhelpful citation when the two name different projects ([operations.md](operations.md#trellis-analyze-context-effectiveness)). `trellis worker backfill-project-records` (#1445) reads a capture's existing record to decide whether to write one, and `trellis analyze domains` counts them. The trace record described above is read by none of these, and serving switches to `resolved` only by a later decision.

**On a session capture.** The session-capture sweep records the same resolution on each memory it writes, for the project the session ran in. `domain` and `content_tags` are left exactly as before, so a capture still carries no domain.

```json
{"domain_resolution": {"raw": "widget-app", "resolved": "widget-app", "how": "exact", "project_from": "cwd", "v": 1}}
```

`raw` is the last component of the session's launch directory: the transcript record's `cwd`, or its nearest ancestor, whose Claude Code encoding (every character but an ASCII letter or digit replaced by `-`) equals the transcript's project directory. The directory name alone cannot be decoded (`-srv-widget-app` could be `widget-app` or `app`), and the rest of the path is never stored; the last component is, so a home directory the rule below does not recognise (such as `/data/<user>`) records its name. `project_from` is `cwd`, `worktree` (a `<repo>/.claude/worktrees/<x>` path, or a directory whose `.git` file points into `<repo>/.git/worktrees/`, reads as `<repo>`'s name; a relative `gitdir:` is resolved against the worktree, and the `.git` file is read only when it is a regular file or a symlink to one; rule version 2 added the symlink) or `cwd_absent` (the directory is gone, so a worktree could not be told apart). A `cwd_absent` record is unverified: nothing confirmed the directory was the project, and a removed worktree resolves to its own directory name rather than its repository's, so a reader comparing projects should treat it as unverified. A record written after the fact by `trellis worker backfill-project-records` also carries `"backfilled": true`, and expect `cwd_absent` often there. A session that names no project records `{"raw": null, "resolved": null, "how": <reason>}`, never a guess from the content: `none_no_cwd`, `none_cwd_mismatch` (no ancestor encodes to the directory), `none_home` (`/`, `/root`, the sweep's own home, or any directory whose parent is named `home` or `Users`, case-insensitive and at any depth, such as `/var/home/<user>` or `/mnt/c/Users/<user>`), `none_mount` (`/mnt/<x>`, `/media/<x>`, `/media/<user>/<x>`, `/Volumes/<x>`) or `none_container` (a generic name such as `projects`, `src` or `Desktop`; the list is `CONTAINER_NAMES` in `trellis_workers.session_capture.project`). A memory put again with identical text is the same row and is skipped, so the first record stays; a chunk repair of the same text rewrites the record with the rest of the metadata, without moving `updated_at`. `v` is the rule version (`RULE_VERSION` in `trellis_workers.session_capture.project`), bumped whenever a no-project, worktree or launch-directory rule changes: the first record wins on a re-put, so a report can tell "no project" from "an older rule could not tell". A resolver failure writes the capture without the record, and a failed vocabulary read is cached and logged once per 5-second window (a successful read is reused for 60 seconds).

**On a pack.** `PACK_ASSEMBLED` carries `domain_resolution` beside `domain` on flat and sectioned packs: the same `{raw, resolved, how}` for the request's domain, through the same vocabulary, or `null` when the request named no domain or the resolver failed. `domain` is stored and used exactly as sent. The `get_lessons` pack event does not carry it yet. The record is visible to admin-scope callers of `GET /api/v1/events?event_type=pack.assembled` (the key is listed; the full record with `include_payload`) and `GET /api/v1/packs/{pack_id}` (`pack.payload.domain_resolution`); the `POST /api/v1/packs` response does not carry it.

The key is in the serving boundary's deny-list (`NON_SERVABLE_METADATA_KEYS` in `trellis.retrieve.servable`), so it never reaches a pack item (a caller-written document that already carried a `domain_resolution` metadata key was served with it before this change and has it stripped now), and domain scoping reads `domain` and `content_tags.domain` only. It does ride on an unchunked capture's vector row (the row copies document metadata) and on `GET /api/v1/documents`, which return full metadata. `trellis analyze domains` counts both records ([operations.md](operations.md#trellis-analyze-domains)).

**Who writes it on a document.** Only the session-capture sweep (through corpus sync's `sync_records`) and `trellis worker backfill-project-records` (#1448). Every caller document door refuses the key as it refuses `lifecycle`: MCP `save_memory` and REST `POST /documents` whatever the value, MCP `execute_mutation` and `POST /commands/batch` `evidence.ingest` unless the stored row already holds the same record (a read-back bag sent again), with the same 422 or `INVALID_PARAMS` and nothing written. `POST /evidence` and `save_knowledge` never store caller metadata on a document. A markdown note's frontmatter `domain_resolution` is stored as `frontmatter_domain_resolution`, as the sync layer's own keys are, and so are its frontmatter `lifecycle` and `evidence_ref`. A caller's re-put through `POST /documents` replaces the bag, so it drops a stored record as it drops a stored `lifecycle`. Trace metadata is not covered: a caller-supplied trace record is kept as sent (above). No caller door may create or rewrite a `capture:` row either, the rows `backfill-project-records` selects, and the backfill writes only onto rows carrying the sweep's marks (`not_a_capture` otherwise), so since then a caller cannot steer a record onto its own text. Rows written before #1448 are not covered: see the record audit in [operations.md](operations.md#reserved-capture-ids).

**A key's default domain.** A trace written over MCP (`save_experience`,
`execute_mutation` `trace.ingest`), `POST /traces` or a `trace.ingest` command in
`POST /commands/batch` with an API key that carries a
default domain, and whose own `domain` is missing or blank, is stored with the key's
domain and with `metadata["domain_source"] = "api_key_default"`; a different
`domain_source` the caller sent is kept as `metadata["domain_source_unverified"]`; if
the caller also sent `domain_source_unverified`, that is left alone and the caller's
`domain_source` goes to the first free `domain_source_unverified_2`, `_3`, ..., so no
caller-sent key is overwritten. A domain the trace set is stored as sent. The fill runs before the resolution record above,
so `domain_resolution` describes the filled value. See
[operations.md → Per-key default domain](operations.md#per-key-default-domain).

---

## ApiKeyRecord

One scoped API credential, as the key store holds it. Listings
(`trellis admin api-keys list`, `GET /api-keys`) never show `secret_hash`.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `key_id` | `string` | **Yes** | -- | 12 hex characters, the public half of the token |
| `name` | `string` | **Yes** | -- | 1 to 120 characters, no control character |
| `scopes` | `list[string]` | **Yes** | -- | `read`, `ingest`, `mutate`, `admin`, `external` |
| `secret_hash` | `string` | **Yes** | -- | SHA-256 of the secret half; never listed |
| `created_at` | `datetime` | No | UTC now | Mint time |
| `revoked_at` | `datetime` or `null` | No | `null` | `null` while the key is live |
| `defaults` | `ApiKeyDefaults` or `null` | No | `null` | Values filled into a write that omitted them |

### ApiKeyDefaults

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `domain` | `string` or `null` | No | `null` | Filled into a trace's empty `context.domain` (write side only; reads ignore it) |

Extra fields are forbidden, as everywhere. `{}` and `null` both mean "no defaults".

---

## EvidenceRef

Reference to evidence used or produced by a trace.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `evidence_id` | `string` | **Yes** | -- | Evidence identifier |
| `role` | `string` | No | `"input"` | Role (e.g., `input`, `reference`, `context`) |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"evidence_id": "01JRK6M3QF8GHTM2XVZP3CWD9E", "role": "input"}
```

---

## ArtifactRef

Reference to an artifact produced by a trace.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `artifact_id` | `string` | **Yes** | -- | Artifact identifier |
| `artifact_type` | `string` | **Yes** | -- | Type (e.g., `file`, `pr`, `note`, `entity`, `deployment`) |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"artifact_id": "pr_847", "artifact_type": "pr"}
```

---

## Entity

A named entity in the experience graph.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `entity_id` | `string` | No | ULID | Unique identifier |
| `entity_type` | `string` | **Yes** | -- | Entity type (any string; see [well-known values](#entitytype-well-known-values)) |
| `name` | `string` | **Yes** | -- | Display name |
| `properties` | `dict` | No | `{}` | Arbitrary properties |
| `source` | `EntitySource` or `null` | No | `null` | Origin information |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `node_role` | `NodeRole` | No | `"semantic"` | Role in the graph: `structural`, `semantic`, or `curated` (see [NodeRole](#noderole)) |
| `generation_spec` | `GenerationSpec` or `null` | No | `null` | Provenance record. **Required** when `node_role="curated"`, **must be null** otherwise |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

> **`node_role` is immutable across SCD Type 2 versions.** Once an entity is created with a given role, subsequent `upsert_node` calls must preserve it or the store will reject the mutation. See the [modeling guide](modeling-guide.md) for guidance on choosing the right role.

```json
{
  "entity_type": "SoftwareApplication",
  "name": "auth-service",
  "properties": {"language": "python", "team": "platform", "tier": "critical"},
  "source": {"origin": "manual", "detail": "Registered during onboarding"},
  "node_role": "semantic"
}
```

Structural example (schema-level metadata that should not participate in semantic retrieval):

```json
{
  "entity_type": "uc_column",
  "name": "orders.customer_id",
  "properties": {"table": "orders", "dtype": "bigint"},
  "node_role": "structural"
}
```

Curated example (derived knowledge with full provenance):

```json
{
  "entity_type": "domain",
  "name": "payments",
  "properties": {"summary": "Services and data assets that handle money movement"},
  "node_role": "curated",
  "generation_spec": {
    "generator_name": "community_detection_louvain",
    "generator_version": "1.0.0",
    "source_node_ids": ["ent_svc_auth", "ent_svc_billing", "ent_svc_ledger"],
    "parameters": {"resolution": 1.2}
  }
}
```

---

## EntitySource

Origin information for an entity.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `origin` | `string` | **Yes** | -- | Where this entity came from (e.g., `manual`, `trace`, `ingestion`) |
| `detail` | `string` or `null` | No | `null` | Additional detail |
| `trace_id` | `string` or `null` | No | `null` | Trace that created this entity |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"origin": "trace", "trace_id": "01JRK5N7QF8GHTM2XVZP3CWD9E"}
```

---

## GenerationSpec

Provenance record for curated nodes. A curated node is one that was derived by a named generator (community detection, precedent promotion, clustering, etc.) rather than ingested from an external source. `generation_spec` is **required** on any entity with `node_role="curated"` and **must be null** for `structural` or `semantic` nodes.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `generator_name` | `string` | **Yes** | -- | Identifier of the generator (e.g., `community_detection_louvain`, `precedent_promotion`) |
| `generator_version` | `string` | **Yes** | -- | Version string of the generator run |
| `generated_at` | `datetime` | No | UTC now | When the generator produced this node |
| `source_node_ids` | `list[string]` | No | `[]` | Entities that fed into the generator |
| `source_trace_ids` | `list[string]` | No | `[]` | Traces that fed into the generator |
| `parameters` | `dict` | No | `{}` | Generator parameters used for this run |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "generator_name": "precedent_promotion",
  "generator_version": "1.0.0",
  "source_trace_ids": ["01JRK5N7QF8GHTM2XVZP3CWD9E"],
  "parameters": {"min_confidence": 0.8}
}
```

---

## ContentTags

Classification tags attached to any stored item. Four orthogonal facets for pre-filtered retrieval.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `domain` | `list[string]` | No | `[]` | Multi-label domain tags (extensible, no controlled vocabulary at schema level) |
| `content_type` | `string` or `null` | No | `null` | Single-label: `pattern`, `decision`, `error-resolution`, `discovery`, `procedure`, `constraint`, `configuration`, `code`, `documentation` |
| `scope` | `string` or `null` | No | `null` | Single-label: `universal`, `org`, `project`, `ephemeral` |
| `signal_quality` | `string` | No | `"standard"` | Computed: `high`, `standard`, `low`, `noise` |
| `custom` | `dict[string, list[string]]` | No | `{}` | Extension point for domain-specific facets |
| `classified_by` | `list[string]` | No | `[]` | Audit trail: which classifiers produced these tags |
| `classification_version` | `string` | No | `"1"` | Schema version for re-classification |

```json
{
  "domain": ["data-pipeline", "infrastructure"],
  "content_type": "error-resolution",
  "scope": "project",
  "signal_quality": "high",
  "classified_by": ["structural", "keyword_domain"],
  "classification_version": "1"
}
```

ContentTags are embedded in metadata/properties JSON on documents, entities, traces, and evidence. Use `tag_filters` on `PackBuilder.build()` or `content_tags` key in store `search()` filters.

Each facet under `tag_filters` is a single-key operator dict. Bare lists or scalars raise `ValueError` — the operator must be explicit. Untagged items always pass; the filters narrow tagged items only.

**Empty and absent mean the same thing.** A list facet stored as `[]` carries no value, so it default-passes exactly like a missing key — a tagged document with `domain: []` is *not* excluded by `{"domain": {"in": [...]}}`. Both document stores implement this (SQLite `json_array_length(...) = 0`, Postgres `-> facet = '[]'::jsonb`). Before #282 only a `NULL` facet default-passed, and since classify-on-write deliberately persists `domain: []` (see [operations.md → Document → content tags](operations.md#document--content-tags-opt-in)) every tagged document was hard-excluded from every domain-scoped query while every untagged one passed. If you write tags yourself, `[]` and omission are interchangeable; only a *non-empty* facet narrows.

```python
tag_filters={
    "signal_quality": {"not_in": ["noise"]},        # robust to new values
    "domain":         {"in": ["data-pipeline", "infrastructure"]},
    "content_type":   {"eq": "error-resolution"},   # scalar sugar
    "scope":          {"ne": "private"},            # scalar sugar
}
```

Operators: `in`, `not_in`, `eq`, `ne`. `eq` and `ne` are scalar sugar over single-element `in` / `not_in`. The PackBuilder applies a default `{"signal_quality": {"not_in": ["noise"]}}` when `tag_filters` is provided but `signal_quality` is not specified — pass the empty dict to opt into noise exclusion without other constraints.

### Reserved namespaces

Certain keys in `custom` and values in `domain` are reserved — the schema validator rejects them with an instructive error pointing to the correct destination. See [adr-tag-vocabulary-split.md](../design/adr-tag-vocabulary-split.md) for the full decision record and per-namespace definitions.

| Reserved name | Goes in | Answers |
|---|---|---|
| `sensitivity` | `DataClassification.sensitivity` | Who may see this content |
| `regulatory` | `DataClassification.regulatory_tags` | What compliance frameworks govern it |
| `jurisdiction` | `DataClassification.jurisdiction` | Where it applies / where the viewer must be |
| `lifecycle` | `Lifecycle.state` | Temporal validity state |
| `authority` | (derived from graph position) | Canonical vs. community provenance |
| `retention` | `Policy` with `PolicyType.RETENTION` | How long to keep |
| `redaction` | `Policy` with `PolicyType.REDACTION` | Field-level masking rules |

Both the bare form (`"sensitivity"`) and the namespaced form (`"sensitivity:pii"`) are rejected. Substring matches (`"sensitivity-aware"`) are allowed — reservation applies to `name` and `name:*` only.

`DataClassification` and `Lifecycle` are defined as first-class schemas but are **not required** in the current phase. Consumers can populate them explicitly; no classifier produces them by default and no policy gate enforces them yet. See [adr-tag-vocabulary-split.md](../design/adr-tag-vocabulary-split.md) for the phased rollout.

---

## DataClassification

Access-policy-relevant classification. Separate from `ContentTags` because sensitivity and regulatory tags gate *access* and *compliance*, not retrieval ranking.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `sensitivity` | `string` | No | `"internal"` | One of `public`, `internal`, `confidential`, `restricted` |
| `regulatory_tags` | `list[string]` | No | `[]` | Open list: `pii`, `phi`, `pci`, `gdpr`, `hipaa`, `export-controlled`, custom values |
| `jurisdiction` | `list[string]` | No | `[]` | ISO country/region codes where content applies |
| `classified_by` | `list[string]` | No | `[]` | Audit trail |
| `classification_version` | `string` | No | `"1"` | Schema version |

---

## Lifecycle

Temporal validity state of content. Separate from `ContentTags.signal_quality` because quality captures "retrieve at all" while lifecycle captures "is this current / deprecated / superseded".

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `state` | `string` | No | `"current"` | One of `draft`, `current`, `deprecated`, `superseded`, `archived` |
| `valid_from` | `datetime` or `null` | No | `null` | When content became valid |
| `valid_until` | `datetime` or `null` | No | `null` | When content expires |
| `superseded_by` | `string` or `null` | No | `null` | Replacement node/item ID |
| `deprecation_reason` | `string` or `null` | No | `null` | Free text |
| `classification_version` | `string` | No | `"1"` | Schema version |

---

## DocumentMetadata

The validated core of a stored document's metadata dict. Documents are stored with a free-form metadata dict, but that dict is not free-form in practice — retrieval filters, the tagging pipeline, and the chunker all key off specific names in it. `DocumentMetadata` names those keys and type-checks them; everything else rides in `custom`.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `title` | `string` or `null` | No | `null` | Human-readable title (frontmatter `title`, conversation name) |
| `source_system` | `string` or `null` | No | `null` | Corpus namespace the document was ingested under |
| `source_path` | `string` or `null` | No | `null` | Human-readable source locator (relpath, conversation title). Not always a path: a session-capture memory's is the label `session/<session_id>#<n>` (see `session-auto-capture.md`) |
| `document_form` | `string` or `null` | No | `null` | Provenance / format — `conversation`, `entity_summary`, … Open vocabulary. **Not** the `ContentTags.content_type` facet |
| `content_type` | `string` or `null` | No | `null` | **Deprecated** flat mirror of `ContentTags.content_type`; only in-vocabulary values are accepted |
| `content_tags` | `dict` or `null` | No | `null` | JSON dump of `ContentTags` |
| `auto_importance` | `float` or `null` | No | `null` | Computed importance score |
| `domain` | `list[string]`, `string`, or `null` | No | `null` | Operator-set domain (`--domain` / `--tag`) |
| `summary` | `string` or `null` | No | `null` | Caller-written summary of a `reference` document; embedded and shown in a pack in place of the body (see *Reference documents* in `operations.md`). Other forms may carry the key; it changes nothing for them |
| `uri` | `string` or `null` | No | `null` | Link to the original; a `reference` document's pack line and `get_items` reply show it |
| `parent_doc_id` | `string` or `null` | No | `null` | Chunk's parent document id |
| `chunk_index` / `chunk_count` | `int` or `null` | No | `null` | Chunk bookkeeping |
| `char_span` | `list[int]` or `null` | No | `null` | `[start, end]` offsets of a chunk into its parent |
| `custom` | `dict[string, Any]` | No | `{}` | Everything else, preserved verbatim |

**`custom` is a modelling device, not a storage one.** `to_metadata()` re-flattens it, so a document round-tripped through the model is stored with exactly the keys it arrived with — every store-level metadata filter is a `json_extract` against a *top-level* key, so nesting would break live queries.

```python
from trellis.schemas import DocumentMetadata, document_form_of

meta = DocumentMetadata.from_mapping(stored["metadata"])   # never DocumentMetadata(**dict)
meta.title, meta.document_form, meta.custom
meta.to_metadata()                                          # back to the flat stored dict
```

`from_mapping` is lenient: an unknown key lands in `custom`, and a *known* key whose value doesn't validate is demoted to `custom` too (logged, still round-trips). It never raises for a JSON-shaped mapping — ingest must not fail on a caller's odd frontmatter. Direct construction keeps `extra="forbid"` and raises.

Exactly one value is dropped rather than preserved: a foreign flat `content_type` when the mapping *also* carries an explicit `document_form`. Both keys describe the same dimension, the explicit one is the writer's intent, and parking the loser under a third key would just move the drift. The drop is logged at WARNING (`document_metadata_conflicting_form`). Everything else round-trips, including keys whose stored value is explicitly `null` and keys with incidental whitespace (`str_strip_whitespace` is off on this model — it would rename `custom` keys, and every store filter is a `json_extract` against the exact key).

### `document_form` vs `content_type`

Two vocabularies used to share the `content_type` name: the closed `ContentTags.content_type` facet (*what shape of information is this*), and a flat `metadata["content_type"]` carrying `"conversation"` / `"entity_summary"` (*where the document came from and what form it takes*). The second is now `document_form`.

Read it with `document_form_of(metadata)`, which accepts both the current key and the pre-reconciliation flat key — documents stored under the old shape are **not** migrated, and are normalised only when the ingest seam next rewrites them.

Because the seam rewrites the key, readers of the flat key have to accept the new one or the rename silently changes behaviour. `retrieve/evaluate._item_content_type` (which feeds `BreadthScorer`) falls through to `document_form_of`, so a document contributes the same category before and after it is rewritten.

**Where it is validated:** `trellis.ingest_corpus.sync` — corpus files, conversation exports, and session capture, parents and chunks. Every other document write path (MCP / REST `save_memory`, the enrichment worker) still hands the store a raw dict.

---

## EntityAlias

Cross-system identifier mapped onto a canonical entity.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `alias_id` | `string` | No | ULID | Unique identifier |
| `entity_id` | `string` | **Yes** | -- | Canonical entity identifier |
| `source_system` | `string` | **Yes** | -- | Source namespace such as `unity_catalog`, `dbt`, or `git` |
| `raw_id` | `string` | **Yes** | -- | Native identifier in the source system |
| `raw_name` | `string` or `null` | No | `null` | Human-readable source name |
| `match_confidence` | `float` | No | `1.0` | Confidence in the mapping |
| `is_primary` | `bool` | No | `false` | Whether this alias is the preferred alias for that source |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

```json
{
  "entity_id": "01JRK5N7QF8GHTM2XVZP3CWD9E",
  "source_system": "unity_catalog",
  "raw_id": "main.analytics.orders",
  "raw_name": "orders",
  "match_confidence": 0.97,
  "is_primary": true
}
```

### The reserved `name` namespace

`source_system="name"` is reserved for **display-name bindings** minted by the extraction write paths (`trellis.extract.entity_resolution`, used by MCP `save_memory` and the CLI bulk-ingest hook). `raw_id` is the normalized name — trim, collapse whitespace, case-fold, NFC (`normalize_entity_name` in `schemas/well_known.py`) — and `raw_name` keeps the display spelling. The store's unique-per-current `(source_system, raw_id)` constraint therefore gives exactly one entity per normalized name.

Resolution reads this index first (one indexed row) and only falls back to a bounded graph scan to bootstrap a name it has never seen, minting the binding so the scan does not repeat. Three properties are load-bearing:

- **No fuzzy matching.** Exact equality after normalization. Two different entities sharing a normalized name resolve as *ambiguous*: the mention is left unresolved and **no alias is minted**. A wrong merge is unrecoverable; a skipped mention is not.
- **Only a complete scan mints.** If the bootstrap scan hit its cap, a same-named twin may be in the unseen tail, so the match is used for that call but never cached. Truncation logs `entity_resolution_scan_truncated` rather than reporting a clean miss.
- **A binding is re-validated on every hit** against the node it points at; a deleted or renamed target drops the binding and re-runs the scan. It cannot see a *second* same-named entity created after the binding — the bound node still matches. Accepted, because this binds `mentions` **edges**, not identity: the path never merges or rewrites nodes, so the worst case is a deletable wrong edge.

`get_aliases(entity_id, source_system="name")` is the audit surface for what got bound. There is no revoke command — `delete_node` on the entity is the only unbind today. Alias writes go straight to the graph store (`upsert_alias` is idempotent via SCD-2); the governed pipeline has no alias verb, matching the existing precedent in `trellis_api/routes/ingest.py`.

### External identities on extraction drafts

`EntityDraft.aliases` is a list of `AliasDraft(source_system, raw_id, raw_name=None)`. A draft only
*names* an identity; nothing is stored until `result_to_batch(..., bind_identity=True)` turns it
into a bind-if-absent `alias.upsert` command (the `TRELLIS_KNOWLEDGE_LINK_OR_MINT` knob, off by
default; see [operations.md](operations.md)). `(source_system, raw_id)` is kept verbatim for every
system but Unity Catalog, so a dbt `unique_id`, an OpenLineage `namespace/name` and a three-part
Unity Catalog `catalog.schema.table` all take the same shape. A JSON rule binding under
`unity_catalog` stores the id lower-cased and unquoted (`normalize_alias_raw_id`), because those
identifiers are case-insensitive; `save_knowledge` looks it up with the same function, and
`alias.upsert` applies it to any `unity_catalog` id it is sent. What the stored form keeps and
drops:

| Sent | Stored | Why |
|---|---|---|
| `Main.Sales.Orders` | `main.sales.orders` | every part is case-folded |
| `Main . Sales . Orders` | `main.sales.orders` | space around a dot is not part of a name |
| `My Cat.Sales.Orders` | `my cat.sales.orders` | space inside a part is kept |
| `` ` Main `.Sales.Orders `` | `main.sales.orders` | space just inside a backtick quote is dropped too |
| `` MAIN.`a.b`.C `` | `` main.`a.b`.c `` | a part holding a dot or backtick is quoted again |
| `Main..Orders`, `` `Main.Sales `` | unchanged, case kept | a malformed id (empty part, open quote) is never rewritten |

A malformed id is bound and looked up verbatim, so `Main..Orders` and `main..orders` are two
keys. A draft's
`aliases` are left out of the `unparsed_residue["rejected_by_validators"]` dump, so that record has
the shape it had before aliases existed. A draft without an `entity_id` binds nothing. `EntityRule` (JSON rules) gains
`alias_source_system`: when set, the matched `id_field` value is bound under that system. The wire
`EntityDraft` carries no aliases.

---

## Observation

An empirical, narrative claim about a subject entity — derived from a trace, log, or analysis run. Lives in the graph as a node of canonical type `Observation`. Pairs with [Measurement](#measurement) (the scalar/time-series counterpart) under the same `hasObservation` edge from the subject.

See [`adr-observation-entity-type.md`](../design/adr-observation-entity-type.md) for the design rationale and [`plan-observation-entity-type.md`](../design/plan-observation-entity-type.md) for the implementation phases. The Pydantic model lives in [`src/trellis/schemas/observation.py`](../../src/trellis/schemas/observation.py).

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `observation_id` | `string` | No | ULID | Stable identifier |
| `subject_entity_id` | `string` | **Yes** | -- | The entity the observation is *about* |
| `subject_entity_type` | `string` | **Yes** | -- | Open-string entity type of the subject (canonical recommended) |
| `observer_agent_id` | `string` | **Yes** | -- | Which agent (human or automated) produced this observation |
| `content` | `string` | **Yes** | -- | Observation text / narrative description |
| `confidence` | `float` | **Yes** | -- | Producer confidence in `[0.0, 1.0]` |
| `observed_at` | `datetime` | No | UTC now | When the observation was made |
| `evidence_ref` | `string` or `null` | No | `null` | The id of a stored document the writer may read (#1057). A value naming no readable document is refused (`node_evidence_ref_unreadable`), and an observation id that already holds one keeps it. See [operations.md](operations.md#sensitivity-clearance) |
| `metadata` | `dict` or `null` | No | `null` | Open bag for `kind` / `value` / `window_*` / `sample_size` / `method` etc. |

```json
{
  "subject_entity_id": "dataset:warehouse/public/users",
  "subject_entity_type": "Dataset",
  "observer_agent_id": "trellis_workers.query_pattern_observer",
  "content": "users table observed in 47 query log rows last hour",
  "confidence": 0.97,
  "metadata": {"kind": "query_pattern", "sample_size": 47}
}
```

---

## Measurement

A scalar / numeric / boolean measurement attached to an entity. Machine-comparable counterpart to [Observation](#observation); use this when the signal reduces to a single number you would graph over time. **Append-only by convention** — emit a new node per measurement window rather than mutating an existing one (avoids unbounded SCD-2 cost on high-frequency metric streams; see [`adr-observation-entity-type.md`](../design/adr-observation-entity-type.md) §5.6).

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `measurement_id` | `string` | No | ULID | Stable identifier |
| `subject_entity_id` | `string` | **Yes** | -- | The entity the measurement is *about* |
| `subject_entity_type` | `string` | **Yes** | -- | Open-string entity type of the subject |
| `metric_name` | `string` | **Yes** | -- | Semantic name (`"null_rate"`, `"query_count"`, `"p99_latency_ms"`) |
| `metric_value` | `float` | **Yes** | -- | The measured scalar value |
| `unit` | `string` or `null` | No | `null` | Optional unit (`"percent"`, `"count"`, `"ms"`) |
| `measured_at` | `datetime` | No | UTC now | When the measurement was taken |
| `observer_agent_id` | `string` | **Yes** | -- | Which agent recorded the measurement |
| `metadata` | `dict` or `null` | No | `null` | Open bag for `window_start` / `window_end` / `sample_size` / `method` |

```json
{
  "subject_entity_id": "dataset:warehouse/public/users",
  "subject_entity_type": "Dataset",
  "metric_name": "query_count",
  "metric_value": 47,
  "unit": "count",
  "observer_agent_id": "trellis_workers.query_pattern_observer",
  "metadata": {"window_start": "2026-05-12T11:00:00Z", "window_end": "2026-05-12T12:00:00Z"}
}
```

### Retrieving observations and measurements

`ObservationSearch` (in [`src/trellis/retrieve/observation_strategy.py`](../../src/trellis/retrieve/observation_strategy.py)) is the retrieval strategy that surfaces these nodes in `PackBuilder` output. It is **opt-in** — the default strategy set does not include it; callers add it explicitly:

```python
from trellis.retrieve import ObservationSearch, PackBuilder
from trellis.retrieve.strategies import build_strategies

strategies = build_strategies(registry).strategies
strategies.append(ObservationSearch(registry.knowledge.graph_store))
pack = PackBuilder(strategies=strategies).build(
    intent="why is this column flagged?",
    filters={
        "subject_entity_id": "dataset:warehouse/public/users",
        "confidence_threshold": 0.5,        # drop weak claims
        "observed_after": cutoff_datetime,  # freshness watermark
        "include_measurements": True,       # default — emit both kinds
    },
)
```

Scoring applies the same exponential half-life decay used by the recency curve in [`adr-importance-score-freshness.md`](../design/adr-importance-score-freshness.md): newer observations rank above older ones with identical `confidence`. Subject filtering is mandatory — calling the strategy without `subject_entity_id` or `seed_ids` returns an empty pack (no silent "give me everything" fallback).

`Observation` items land in the `operational` retrieval tier by default (same bucket as traces and error resolutions); applications wanting a dedicated metrics tier pass a custom heuristics dict to [`TierMapper`](../../src/trellis/retrieve/tier_mapping.py).

---

## Evidence

A piece of evidence supporting traces, precedents, or entities. The `content_hash` is auto-computed from `content` if not provided.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `evidence_id` | `string` | No | ULID | Unique identifier |
| `evidence_type` | `EvidenceType` | **Yes** | -- | Type of evidence |
| `content` | `string` or `null` | No | `null` | Text content |
| `uri` | `string` or `null` | No | `null` | URI or file path |
| `content_hash` | `string` | No | `""` (auto-computed) | SHA-256 hash prefix of content |
| `source_origin` | `string` | **Yes** | -- | Where this evidence came from (`trace`, `manual`, `ingestion`) |
| `source_trace_id` | `string` or `null` | No | `null` | Trace that produced this evidence |
| `attached_to` | `list[AttachmentRef]` | No | `[]` | What this evidence is attached to |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

Related: AttachmentRef

```json
{
  "evidence_type": "snippet",
  "content": "Max connection pool size should be 20 per process with 30s idle timeout",
  "source_origin": "manual",
  "uri": "https://wiki.internal/db-guidelines#connection-pooling"
}
```

---

## AttachmentRef

Reference linking evidence to a target object.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `target_id` | `string` | **Yes** | -- | Target object ID |
| `target_type` | `string` | **Yes** | -- | Target type (`trace`, `entity`, `precedent`) |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"target_id": "01JRK5N7QF8GHTM2XVZP3CWD9E", "target_type": "trace"}
```

---

## PrecedentRecord

A structured candidate lesson: situation, action, because, evidence. It exists
only as the payload of a `PRECEDENT_CANDIDATE_MINED` event recorded by the
governed `precedent.candidate` operation and is never served. All text fields are
length-bounded; unknown fields are rejected.

| Field | Type | Description |
|-------|------|-------------|
| `candidate_id` | `string` | A hash of the record's evidence and content (rule, situation, action, because, confidence, tier, version), evidence lists sorted first; must equal what the record's content derives |
| `rule` | `string` | The distiller rule that produced it (`failed_step_avoid`, `failed_step_do`, `failed_outcome`) |
| `situation` | object | `intent_family`, `domain`, `entity_ids`, `trigger` (the error or situation that makes the lesson apply) |
| `action` | object | `kind` (`do` or `avoid`) and `text` |
| `because` | `string` | Why, from the trace |
| `evidence` | object | `trace_ids`, `step_indexes`, `feedback_ids`, `pack_ids` (the last two stay empty from the deterministic tier), `merged_from` (the candidate ids a merged record was built from; empty otherwise, and an empty list is left out of the id hash so existing ids are unchanged) |
| `confidence` | `float` | 0.0 to 1.0 |
| `provenance_tier` | `string` | `deterministic` (default), `local_model` or `human`; `local_model` is recorded only by `trellis worker distill-precedents-local`, `human` is not recorded yet |
| `distiller_version` | `string` | Version of the rules that produced it |
| `lifecycle` | `string` | Always `candidate`; not a `LifecycleState` value |

## Precedent

Reusable institutional knowledge distilled from one or more traces.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `precedent_id` | `string` | No | ULID | Unique identifier |
| `source_trace_ids` | `list[string]` | No | `[]` | Traces this was derived from |
| `title` | `string` | **Yes** | -- | Precedent title |
| `description` | `string` | **Yes** | -- | Detailed description of the pattern |
| `pattern` | `string` or `null` | No | `null` | Formal pattern description |
| `applicability` | `list[string]` | No | `[]` | Where this precedent applies |
| `confidence` | `float` | No | `0.0` | Confidence score (0.0 to 1.0) |
| `promoted_by` | `string` | **Yes** | -- | Who promoted this precedent |
| `evidence_refs` | `list[string]` | No | `[]` | Supporting evidence IDs |
| `feedback` | `list[Feedback]` | No | `[]` | Quality feedback |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

```json
{
  "title": "Zero-downtime column addition pattern",
  "description": "Add nullable column with DEFAULT NULL, deploy code handling both states, backfill in batches",
  "source_trace_ids": ["01JRK5N7QF8GHTM2XVZP3CWD9E"],
  "applicability": ["database", "migration", "production"],
  "confidence": 0.9,
  "promoted_by": "code-orchestrator"
}
```

---

## Pack

A context pack assembled for an agent or workflow.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `pack_id` | `string` | No | ULID | Unique identifier |
| `intent` | `string` | **Yes** | -- | Intent for pack assembly |
| `items` | `list[PackItem]` | No | `[]` | Included items |
| `retrieval_report` | `RetrievalReport` | No | Default report | How items were retrieved |
| `policies_applied` | `list[string]` | No | `[]` | Policies that were applied |
| `budget` | `PackBudget` | No | Default budget | Budget constraints |
| `domain` | `string` or `null` | No | `null` | Domain scope |
| `agent_id` | `string` or `null` | No | `null` | Agent scope |
| `run_id` | `string` or `null` | No | `null` | Unit of work this pack was served to; carried into `PACK_ASSEMBLED` so the learning loop can credit supporting runs |
| `intent_family` | `string` or `null` | No | derived | Canonical intent bucket; PackBuilder derives it from `intent` when the caller doesn't supply one |
| `skill_id` | `string` or `null` | No | `null` | Skill or capability requesting the pack |
| `target_entity_ids` | `list[string]` | No | `[]` | Canonical entities the pack is centered on |
| `assembled_at` | `datetime` | No | UTC now | When pack was assembled |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

Related: PackItem, PackBudget, RetrievalReport

```json
{
  "intent": "Deploy checklist for staging",
  "domain": "storefront-web",
  "agent_id": "deploy-agent",
  "skill_id": "release-playbook",
  "target_entity_ids": ["ent_service_api"],
  "budget": {"max_items": 20, "max_tokens": 8000},
  "items": [
    {
      "item_id": "01JRK5N7QF",
      "item_type": "precedent",
      "excerpt": "Always run smoke tests after deploy",
      "relevance_score": 0.95,
      "included": true,
      "rank": 1,
      "selection_reason": "selected_by_relevance",
      "score_breakdown": {"relevance_score": 0.95},
      "estimated_tokens": 10
    }
  ],
  "retrieval_report": {"queries_run": 2, "candidates_found": 15, "items_selected": 8, "strategies_used": ["keyword", "semantic"]}
}
```

---

## PackItem

A single item in a context pack.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `item_id` | `string` | **Yes** | -- | Item identifier |
| `item_type` | `string` | **Yes** | -- | Type (`trace`, `evidence`, `precedent`, `entity`, `document`, `vector`) |
| `excerpt` | `string` | No | `""` | Text excerpt |
| `relevance_score` | `float` | No | `0.0` | Relevance score |
| `included` | `bool` | No | `true` | Whether the item was included in the final pack |
| `rank` | `int` or `null` | No | `null` | Final rank inside the assembled pack |
| `selection_reason` | `string` or `null` | No | `null` | Deterministic explanation for inclusion |
| `score_breakdown` | `dict[string, float]` | No | `{}` | Named scores contributing to selection |
| `estimated_tokens` | `int` or `null` | No | `null` | Estimated token cost of the item excerpt |
| `metadata` | `dict` | No | `{}` | Additional metadata |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "item_id": "01JRK5N7QF",
  "item_type": "trace",
  "excerpt": "Fixed auth import issue",
  "relevance_score": 0.87,
  "included": true,
  "rank": 2,
  "selection_reason": "selected_by_relevance",
  "score_breakdown": {"relevance_score": 0.87},
  "estimated_tokens": 6
}
```

---

## PackBudget

Budget constraints for a context pack.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `max_items` | `int` | No | `50` | Maximum items |
| `max_tokens` | `int` | No | `8000` | Maximum estimated tokens |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"max_items": 20, "max_tokens": 4000}
```

---

## RetrievalReport

Report on how pack items were retrieved.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `queries_run` | `int` | No | `0` | Number of queries executed |
| `candidates_found` | `int` | No | `0` | Total candidates before filtering |
| `items_selected` | `int` | No | `0` | Items that made it into the pack |
| `duration_ms` | `int` | No | `0` | Total retrieval time |
| `strategies_used` | `list[string]` | No | `[]` | Strategy names used (e.g., `keyword`, `semantic`, `graph`) |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"queries_run": 3, "candidates_found": 42, "items_selected": 12, "duration_ms": 150, "strategies_used": ["keyword", "semantic", "graph"]}
```

---

## Edge

A directed edge in the experience graph.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `edge_id` | `string` | No | ULID | Unique identifier |
| `source_id` | `string` | **Yes** | -- | Source node ID |
| `target_id` | `string` | **Yes** | -- | Target node ID |
| `edge_kind` | `string` | **Yes** | -- | Relationship type (any string; see [well-known values](#edgekind-well-known-values)) |
| `properties` | `dict` | No | `{}` | Arbitrary properties |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

```json
{
  "source_id": "01JRK5N7QF",
  "target_id": "01JRK6M3QF",
  "edge_kind": "dependsOn",
  "properties": {"strength": "hard"}
}
```

---

## Policy

Governance policy controlling operations in the experience graph.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `policy_id` | `string` | No | ULID | Unique identifier |
| `policy_type` | `PolicyType` | **Yes** | -- | Policy type |
| `scope` | `PolicyScope` | **Yes** | -- | Where the policy applies |
| `rules` | `list[PolicyRule]` | No | `[]` | Policy rules |
| `enforcement` | `Enforcement` | No | `"enforce"` | Enforcement level |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |
| `created_at` | `datetime` | No | UTC now | Creation timestamp |
| `updated_at` | `datetime` | No | UTC now | Update timestamp |

Related: PolicyScope, PolicyRule

```json
{
  "policy_type": "mutation",
  "scope": {"level": "domain", "value": "production"},
  "rules": [
    {"operation": "entity.create", "condition": "always", "action": "require_approval"}
  ],
  "enforcement": "enforce"
}
```

---

## PolicyScope

Scope at which a policy applies.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `level` | `string` | **Yes** | -- | Scope level (`global`, `domain`, `team`, `entity_type`) |
| `value` | `string` or `null` | No | `null` | Scope value (e.g., domain name) |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"level": "domain", "value": "payments"}
```

---

## PolicyRule

A single rule within a policy.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `operation` | `string` | **Yes** | -- | Operation to match (e.g., `precedent.promote`, `*`) |
| `condition` | `string` | No | `"always"` | When the rule applies |
| `action` | `string` | No | `"allow"` | What to do (`allow`, `deny`, `require_approval`, `warn`) |
| `params` | `dict` | No | `{}` | Additional parameters |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{"operation": "entity.create", "condition": "always", "action": "require_approval"}
```

---

## Command

A mutation command submitted to the governed write pipeline.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `command_id` | `string` | No | ULID | Unique identifier |
| `operation` | `Operation` | **Yes** | -- | Mutation operation |
| `target_id` | `string` or `null` | No | `null` | Target object ID |
| `target_type` | `string` or `null` | No | `null` | Target object type |
| `args` | `dict` | No | `{}` | Operation arguments |
| `requested_by` | `string` | No | `"unknown"` | Who requested the mutation |
| `idempotency_key` | `string` or `null` | No | `null` | Key for deduplication |
| `metadata` | `dict` | No | `{}` | Arbitrary metadata |
| `created_at` | `datetime` | No | UTC now | When command was created |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "operation": "entity.create",
  "args": {"entity_type": "SoftwareApplication", "name": "auth-service"},
  "requested_by": "code-orchestrator",
  "idempotency_key": "create_auth_20260310"
}
```

---

## CommandResult

Result of executing a command through the mutation pipeline.

| Field | Type | Required | Default | Description |
|-------|------|----------|---------|-------------|
| `command_id` | `string` | **Yes** | -- | Command that was executed |
| `status` | `CommandStatus` | **Yes** | -- | Outcome status |
| `operation` | `Operation` | **Yes** | -- | Operation that was executed |
| `target_id` | `string` or `null` | No | `null` | Target object ID |
| `created_id` | `string` or `null` | No | `null` | Newly created object ID |
| `message` | `string` | No | `""` | Result message |
| `warnings` | `list[string]` | No | `[]` | Policy warnings |
| `metadata` | `dict` | No | `{}` | Additional metadata |
| `executed_at` | `datetime` | No | UTC now | When command was executed |
| `schema_version` | `string` | No | `"0.1.0"` | Schema version |

```json
{
  "command_id": "01JRK7A3QF8GHTM2XVZP3CWD9E",
  "status": "success",
  "operation": "entity.create",
  "created_id": "01JRK7A4QF8GHTM2XVZP3CWD9E",
  "message": "Entity created"
}
```

---

## Enums

### TraceSource

| Value | Description |
|-------|-------------|
| `agent` | AI agent execution |
| `human` | Human action |
| `workflow` | Automated workflow |
| `system` | System-level operation |

### OutcomeStatus

| Value | Description |
|-------|-------------|
| `success` | All goals achieved |
| `failure` | Goals not achieved |
| `partial` | Some goals achieved |
| `unknown` | Outcome not determined |

### EntityType (well-known values)

The graph store accepts **any string** for entity types. The values below are well-known types used by the core agent tools. Domain-specific integrations (data platforms, infrastructure, etc.) should define their own types in their own package — they do not need to be added here.

> **New code: prefer the canonical name.** As of 2026-04, well-known defaults align with [schema.org](https://schema.org/) and [PROV-O](https://www.w3.org/TR/prov-o/). The lowercase legacy values keep working forever as aliases — see [`adr-graph-ontology.md`](../design/adr-graph-ontology.md) for the decision and [`src/trellis/schemas/well_known.py`](../../src/trellis/schemas/well_known.py) for the constants and `canonicalize_entity_type()` helper.

| Canonical | Legacy alias(es) | Source | Description |
|-----------|------------------|--------|-------------|
| `Person` | `person` | schema.org | Human individual |
| `Organization` | — | schema.org | Company, vendor, regulator (no legacy equivalent) |
| `Team` | `team` | schema.org (subset of Organization) | Internal team or group |
| `SoftwareApplication` | `system`, `service`, `tool` | schema.org | Service, system, application, or tool |
| `Dataset` | — | schema.org | Tables, views, files-as-data, embeddings, model artifacts |
| `CreativeWork` | `document` | schema.org | Document, article, ADR, runbook, knowledge-base entry |
| `Product` | — | schema.org | Sellable / catalog product |
| `Event` | — | schema.org | Incident, deployment, meeting, business event |
| `Place` | — | schema.org | Physical or virtual location |
| `File` | `file` | schema.org `MediaObject` | Generic file where `Dataset` / `CreativeWork` doesn't fit |
| `Project` | `project` | (Trellis-specific) | Project or initiative |
| `Concept` | `concept` | (Trellis-specific) | Abstract concept |
| `Agent` | — | PROV-O | Anything that *acts* (human user, automated agent, system actor) |
| `Activity` | — | PROV-O | Unit of work — a trace, task, or workflow run as a graph node |
| `Observation` | — | schema.org `Observation` | Empirical narrative claim about a subject entity (see [Observation](#observation)) |
| `Measurement` | — | schema.org `PropertyValue` | Scalar / numeric measurement attached to a subject entity (see [Measurement](#measurement)) |
| — | `domain` | (dropped from defaults) | Removed because it collides with `ContentTags.domain`. Existing data using `entity_type="domain"` keeps working as an open string. |

Use `canonicalize_entity_type("person") -> "Person"` to normalize legacy values when bucketing across the alias boundary.

Each canonical type also carries a one-sentence description in `ENTITY_TYPE_DESCRIPTIONS` (read it with `describe_entity_type()`, which resolves aliases first). The MCP `save_knowledge` tool renders its `entity_type` parameter description from that table, and its reply adds a `Note:` line naming the well-known types (or the nearest one) when given a type that is neither canonical nor an alias. The type is still stored exactly as given.

Examples of domain-specific types (not exhaustive): `uc_table`, `uc_schema`, `uc_column`, `dbt_model`, `dbt_source`, `pipeline`, `job`, `notebook`. These pass through `canonicalize_entity_type` unchanged.

### NodeRole

Role an entity plays in the graph. Used by retrieval to decide which nodes participate in semantic search and which live purely as schema/context.

| Value | Description |
|-------|-------------|
| `structural` | Machine-generated plumbing that is not standalone memory. Two shapes: rows *regenerated from source* (columns, enum values, nested field paths, `tool:<slug>` nodes) and rows that *restate an Operational-Plane fact* — the per-invocation `Activity` the meta-recorder writes (#375/#436), which the event log and trace store already hold. A **trace-extraction** `Activity` is deliberately `semantic`: the Activity *is* the trace. Excluded from `PackBuilder` and `GraphSearch` results by default — pass `include_structural=True` to opt in. Must have `generation_spec=None`. |
| `semantic` | The default. Entities that represent real-world things (services, people, tables, domains) ingested from external sources. Participate in retrieval. Must have `generation_spec=None`. |
| `curated` | Derived nodes produced by a named generator (community detection, precedent promotion, etc.). Carry a full [`GenerationSpec`](#generationspec) provenance record and receive a 1.3x relevance boost in graph retrieval. |

`node_role` is **immutable** across SCD Type 2 versions — once set on an entity, subsequent upserts must preserve it. See [modeling-guide.md](modeling-guide.md) for guidance on choosing roles.

### EvidenceType

| Value | Description |
|-------|-------------|
| `document` | Full document |
| `snippet` | Text excerpt |
| `link` | URL reference |
| `config` | Configuration data |
| `image` | Image file |
| `file_pointer` | File path reference |

### PolicyType

| Value | Description |
|-------|-------------|
| `mutation` | Controls write operations |
| `access` | Controls read access |
| `retention` | Controls data lifecycle |
| `redaction` | Controls content redaction |

### Enforcement

| Value | Description |
|-------|-------------|
| `enforce` | Block violations |
| `warn` | Allow but emit warning |
| `audit_only` | Log only, no enforcement |

### EdgeKind (well-known values)

The graph store accepts **any string** for edge types. The values below are well-known types used by the core agent tools. Domain-specific integrations should define their own edge types as needed.

> **New code: prefer the canonical name.** Well-known defaults align with [PROV-O](https://www.w3.org/TR/prov-o/) verbs. Legacy snake_case values stay as permanent aliases — see [`adr-graph-ontology.md`](../design/adr-graph-ontology.md) and `canonicalize_edge_kind()` in [`src/trellis/schemas/well_known.py`](../../src/trellis/schemas/well_known.py).

| Canonical | Legacy alias(es) | Source | Description |
|-----------|------------------|--------|-------------|
| `used` | `trace_used_evidence` | PROV-O `prov:used` | Activity (trace) consumed an Entity (evidence) as input |
| `wasGeneratedBy` | `trace_produced_artifact` | PROV-O `prov:wasGeneratedBy` | Entity was created by an Activity |
| `wasInformedBy` | `trace_touched_entity` | PROV-O `prov:wasInformedBy` | Activity's outcome was influenced by another entity / trace |
| `wasDerivedFrom` | `trace_promoted_to_precedent`, `precedent_derived_from` | PROV-O `prov:wasDerivedFrom` | Entity is derived from another (precedents, summaries, generated nodes) |
| `wasAttributedTo` | — | PROV-O `prov:wasAttributedTo` | Entity is attributable to a responsible Agent (author, owner) |
| `wasAssociatedWith` | — | PROV-O `prov:wasAssociatedWith` | Activity was associated with an Agent (the agent that ran the trace) |
| `partOf` | `entity_part_of` | schema.org / SKOS | Compositional containment |
| `dependsOn` | `entity_depends_on` | (universal) | Functional dependency |
| `relatedTo` | `entity_related_to` | SKOS / schema.org | Catch-all symmetric relationship |
| `attachedTo` | `evidence_attached_to` | (Trellis-specific) | Evidence row bound to an entity row |
| `supports` | `evidence_supports` | (Trellis-specific) | Evidence backs a claim epistemically |
| `appliesTo` | `precedent_applies_to` | (Trellis-specific) | Precedent applies to a class of situations |
| `hasObservation` | — | (Trellis-specific) | Subject entity has an attached [Observation](#observation) or [Measurement](#measurement) |

Each canonical edge kind carries a one-sentence description in `EDGE_KIND_DESCRIPTIONS` (`describe_edge_kind()`).

Examples of domain-specific edge types: `reads_from`, `writes_to`, `materializes_to`, `defined_in`, `owned_by`. These pass through `canonicalize_edge_kind` unchanged.

### Operation

| Value | Category | Description |
|-------|----------|-------------|
| `trace.ingest` | Ingest | Ingest a full trace |
| `trace.append_step` | Ingest | Append a step to a trace |
| `trace.record_outcome` | Ingest | Record a trace outcome |
| `evidence.ingest` | Ingest | Ingest evidence |
| `evidence.attach` | Ingest | Attach evidence to a target |
| `precedent.promote` | Curate | Promote trace to precedent |
| `entity.create` | Curate | Create an entity |
| `entity.update` | Curate | Update an entity |
| `entity.merge` | Curate | Merge two entities |
| `link.create` | Curate | Create a graph edge |
| `link.remove` | Curate | Remove a graph edge |
| `label.add` | Curate | Add a label |
| `label.remove` | Curate | Remove a label |
| `feedback.record` | Curate | Record feedback |
| `redaction.apply` | Maintain | Hard-purge a graph entity (all versions, edges, aliases, vector entry) |
| `retention.prune` | Maintain | Archive low-value derived items (governed; dry-run by default) |
| `retention.restore` | Maintain | Un-archive items by explicit id (governed inverse of `retention.prune`) |

### CommandStatus

| Value | Description |
|-------|-------------|
| `success` | Command executed successfully |
| `rejected` | Refused. `metadata["rejection_reason"]` names the cause: `immutable_core` (an unattended writer asked for an operation outside its allow-list), `validate` (the command named an unknown operation, lacked a required arg, or gave `feedback.record` a `rating` that is not a number from 0.0 to 1.0), `policy_violation` (the policy gate or a handler's `PolicyViolationError`), or the `code` of a handler's `ValidationError` (`handler_validate` if it set none) |
| `failed` | No handler is registered for the operation, or the handler raised any other `TrellisError` (store errors included; `IdempotencyError` answers `duplicate`) or one of the exceptions in `trellis.mutate.executor._handler_panic_classes()` (Python built-ins, `sqlite3.Error`, plus `psycopg.Error` and the Bolt driver's `DriverError`/`Neo4jError` when those optional extras are installed). Also when the event log raises a `TrellisError` or one of those exceptions while checking the command's idempotency key: the handler does not run, and the `mutation.rejected` event carries `reason: idempotency_check_failed` |
| `duplicate` | A command with this idempotency key already succeeded |

### BatchStrategy

| Value | Description |
|-------|-------------|
| `sequential` | Execute all commands in order |
| `stop_on_error` | Stop on first failure or rejection |
| `continue_on_error` | Execute all, collect all results |

---

## Meta-Activities (`Activity` nodes under the `trellis_meta_` namespace)

Trellis-internal analyzers (the context-effectiveness loop, the
schema-evolution promoter, the CLI `analyze` / `admin` commands, etc.)
record their runs as graph `Activity` nodes via
`trellis.meta.record_meta_analysis`. These look like any other graph
node but carry a reserved provenance shape:

- `node_type == "Activity"`.
- `properties.agent_id` starts with `trellis_meta_` (the
  `META_AGENT_PREFIX` constant in `trellis.meta.agents`).
- `properties.analyzer_name` is a stable string identifying the
  analyzer (e.g., `cli.analyze.context-effectiveness`).
- A `wasAssociatedWith` edge points from the Activity to a synthetic
  `Agent` node whose `node_id` equals the `agent_id` above.

PackBuilder filters these out by default. `PackBuilder.build()` and
`PackBuilder.build_sectioned()` both accept `include_meta: bool = False`
— the default drops Activities matching the namespace, so agent-facing
packs are not polluted with Trellis's own analysis traces.

**Since #375/#436, `include_meta=True` is not sufficient on its own.**
The recorder mints its Activity `node_role="structural"`, and
`GraphSearch` drops structural rows *inside the strategy*, before the
candidate slice and long before the meta filter is reached. An operator
debugging the self-improvement loop needs **both**
`include_meta=True` and `include_structural=True`. Rows written before
#436 are still `semantic`, so `include_meta=True` alone reaches those —
which is why the escape hatch appears to work on an older corpus and
stops working as it ages over.

**`meta_filtered_count` counts the meta filter, and the meta filter is
no longer where these rows die.** The field is still emitted on both
pack kinds, but on a post-#436 corpus it reads `0` while every
meta-Activity is being suppressed one axis earlier. Read it as *"rows
that reached `PackBuilder` and were dropped there"* — legacy `semantic`
rows, and any meta-Activity reached by a non-graph axis — never as
"meta-Activities suppressed". The same caveat applies to
`rejected_items[].reason == "meta_activity_filter"` and to the
`withholding` summary, which are computed from the same gate. The
strategy-level drop has no observable at all; see
`trellis.retrieve.withholding` for what that report can and cannot see.

**Reserved namespace.** The `trellis_meta_` prefix is reserved by the
schema-evolution analyzer and the PackBuilder filter — do **not** emit
user-data Activity nodes whose `agent_id` matches this prefix. They
would be invisible to most pack assemblies. Pick a `meta_` -free
`agent_id` for human-authored Activities.

CLI commands that record meta-Activities accept `--no-meta-trace` to
skip recording for a single invocation. The `TRELLIS_META_TRACES`
env var (values: `"on"` / `"off"`) governs the global default. See
`docs/design/adr-dogfooding-meta-traces.md` and
`docs/design/plan-self-improvement-program.md` §6 for the design.
